"""Durable runtime state for jobs, limits, quotas, concurrency, and health.

The backend must not depend on process-local memory for operator-visible job
status or client-scoped enforcement. This module keeps the state surface small
and metadata-only: no raw uploads, OCR text, prompts, or full upstream payloads
are stored here.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config.runtime import (
    AUTH_RATE_LIMIT_WINDOW_SECONDS,
    IS_PRODUCTION_DEFAULT,
    JOB_CLAIM_TTL_SECONDS,
    JOB_RETENTION_COMPLETED_SECONDS,
    JOB_RETENTION_FAILED_SECONDS,
    JOB_RETENTION_TIMED_OUT_SECONDS,
)

try:
    import redis as redis_lib
    from redis.exceptions import RedisError, WatchError
except Exception:  # pragma: no cover - optional dependency in local/dev
    redis_lib = None
    RedisError = Exception
    WatchError = Exception


RUNTIME_STATE_BACKEND = os.getenv("RUNTIME_STATE_BACKEND", "auto").strip().lower() or "auto"
RUNTIME_STATE_NAMESPACE = os.getenv("RUNTIME_STATE_NAMESPACE", f"kyclarity:{os.getenv('ENV', 'local').strip().lower() or 'local'}")
RUNTIME_STATE_SQLITE_PATH = os.getenv("RUNTIME_STATE_SQLITE_PATH", str(Path.cwd() / ".runtime_state.sqlite3")).strip()
RUNTIME_STATE_REDIS_URL = os.getenv("RUNTIME_STATE_REDIS_URL", os.getenv("REDIS_URL", "")).strip()
RUNTIME_STATE_CONCURRENCY_TTL_SECONDS = float(os.getenv("RUNTIME_STATE_CONCURRENCY_TTL_SECONDS", "900"))


class RuntimeStateUnavailableError(RuntimeError):
    """Raised when the configured durable state backend is unavailable."""


@dataclass
class RateLimitDecision:
    allowed: bool
    current_count: int
    retry_after_seconds: float
    tokens_remaining: float


@dataclass
class QuotaDecision:
    allowed: bool
    current_count: int
    limit: int
    retry_after_seconds: float


@dataclass
class UpstreamHealthRecord:
    reachable: bool = True
    consecutive_failures: int = 0
    last_error_type: str | None = None
    last_error_message: str | None = None
    last_status_code: int | None = None
    last_failure_at: float | None = None


def _is_production_like_runtime() -> bool:
    env_name = (os.getenv("ENV") or "").strip().lower()
    return os.getenv("RENDER", "").strip().lower() == "true" or env_name in {"production", "prod", "staging"} or IS_PRODUCTION_DEFAULT


def _retention_seconds_for_status(status: str) -> float:
    main_module = sys.modules.get("main")
    completed_ttl = getattr(main_module, "JOB_RETENTION_COMPLETED_SECONDS", JOB_RETENTION_COMPLETED_SECONDS)
    failed_ttl = getattr(main_module, "JOB_RETENTION_FAILED_SECONDS", JOB_RETENTION_FAILED_SECONDS)
    timed_out_ttl = getattr(main_module, "JOB_RETENTION_TIMED_OUT_SECONDS", JOB_RETENTION_TIMED_OUT_SECONDS)
    if status == "completed":
        return completed_ttl
    if status == "timed_out":
        return timed_out_ttl
    return failed_ttl


def _seconds_until_next_utc_day(now: float | None = None) -> float:
    reference = datetime.fromtimestamp(now or time.time(), tz=timezone.utc)
    next_midnight = (reference + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, (next_midnight - reference).total_seconds())


def _terminal_timestamp_from_job_payload(job_payload: dict[str, Any]) -> float:
    status = str(job_payload.get("status") or "")
    timestamp_value = None
    if status == "completed":
        timestamp_value = job_payload.get("completed_at") or job_payload.get("updated_at")
    elif status in {"failed", "timed_out"}:
        timestamp_value = job_payload.get("failed_at") or job_payload.get("updated_at")
    if not timestamp_value:
        return time.time()
    try:
        return datetime.fromisoformat(str(timestamp_value)).timestamp()
    except ValueError:
        return time.time()


class RuntimeStateStore(ABC):
    """Minimal durable state contract used by jobs, auth, and upstream health."""

    @abstractmethod
    def backend_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def ping(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def purge_expired(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def clear_all(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def job_create(self, job_payload: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def job_update(self, job_payload: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def job_get(self, job_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    @abstractmethod
    def job_get_by_request_id(self, client_id: str, request_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    @abstractmethod
    def job_list_by_client(self, client_id: str, *, statuses: set[str] | None = None) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def job_delete(self, job_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def claim_next_job(self, *, worker_id: str, claim_ttl_seconds: float) -> dict[str, Any] | None:
        raise NotImplementedError

    @abstractmethod
    def extend_job_claim(self, *, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
        raise NotImplementedError

    @abstractmethod
    def release_job_claim(self, *, job_id: str, worker_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_request_job_index(self, client_id: str, request_id: str, job_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_request_job_index(self, client_id: str, request_id: str) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def delete_request_job_index(self, client_id: str, request_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def check_rate_limit(
        self,
        *,
        client_id: str,
        route: str,
        rate_limit_per_minute: int,
        burst_limit: int,
        window_seconds: float = AUTH_RATE_LIMIT_WINDOW_SECONDS,
    ) -> RateLimitDecision:
        raise NotImplementedError

    @abstractmethod
    def increment_daily_quota(self, *, client_id: str, daily_quota: int) -> QuotaDecision:
        raise NotImplementedError

    @abstractmethod
    def acquire_concurrency_slot(self, *, client_id: str, max_concurrent_jobs: int, ttl_seconds: float) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def release_concurrency_slot(self, *, client_id: str, token: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_concurrency_tokens(self, client_id: str) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def set_with_ttl(self, key: str, value: Any, ttl_seconds: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def get(self, key: str) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    def delete(self, key: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_upstream_health(self, upstream_service: str) -> UpstreamHealthRecord:
        raise NotImplementedError

    @abstractmethod
    def set_upstream_health(self, upstream_service: str, record: UpstreamHealthRecord, *, ttl_seconds: float | None = None) -> None:
        raise NotImplementedError


class SQLiteRuntimeStateStore(RuntimeStateStore):
    """Simple durable local/dev backend.

    SQLite keeps restart safety for one node and local development. It is not a
    substitute for Redis in multi-instance production environments.
    """

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(database_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._ensure_schema()

    def backend_name(self) -> str:
        return "sqlite"

    def ping(self) -> None:
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()

    def purge_expired(self) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.execute("DELETE FROM kv WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.execute("DELETE FROM concurrency_slots WHERE expires_at <= ?", (now,))
            self._conn.commit()

    def clear_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs")
            self._conn.execute("DELETE FROM kv")
            self._conn.execute("DELETE FROM concurrency_slots")
            self._conn.commit()

    def job_create(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_update(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_get(self, job_id: str) -> dict[str, Any] | None:
        self.purge_expired()
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def job_get_by_request_id(self, client_id: str, request_id: str) -> dict[str, Any] | None:
        self.purge_expired()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE client_id = ? AND request_id = ?",
                (client_id, request_id),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def job_list_by_client(self, client_id: str, *, statuses: set[str] | None = None) -> list[dict[str, Any]]:
        self.purge_expired()
        query = "SELECT payload_json FROM jobs WHERE client_id = ?"
        params: list[Any] = [client_id]
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            query += f" AND status IN ({placeholders})"
            params.extend(sorted(statuses))
        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def job_delete(self, job_id: str) -> None:
        with self._lock:
            row = self._conn.execute("SELECT client_id, request_id FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            if row:
                self._conn.execute(
                    "DELETE FROM kv WHERE key = ?",
                    (self._request_index_key(row["client_id"], row["request_id"]),),
                )
            self._conn.commit()

    def claim_next_job(self, *, worker_id: str, claim_ttl_seconds: float) -> dict[str, Any] | None:
        self.purge_expired()
        now = time.time()
        claim_expires_at = datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc).replace(microsecond=0).isoformat()
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE status IN ('queued', 'processing')"
            ).fetchall()
            payloads = sorted((json.loads(row["payload_json"]) for row in rows), key=lambda payload: str(payload.get("created_at") or ""))
            for payload in payloads:
                status = str(payload.get("status") or "")
                current_claim_expiry = payload.get("claim_expires_at")
                if status == "processing" and current_claim_expiry:
                    try:
                        if datetime.fromisoformat(str(current_claim_expiry)).timestamp() > now:
                            continue
                    except ValueError:
                        pass
                payload["status"] = "processing"
                payload["claimed_by"] = worker_id
                payload["claim_expires_at"] = claim_expires_at
                if not payload.get("started_at"):
                    payload["started_at"] = datetime.fromtimestamp(now, tz=timezone.utc).replace(microsecond=0).isoformat()
                payload["updated_at"] = datetime.fromtimestamp(now, tz=timezone.utc).replace(microsecond=0).isoformat()
                self._write_job(payload)
                return payload
        return None

    def extend_job_claim(self, *, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
        self.purge_expired()
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return False
            payload = json.loads(row["payload_json"])
            if payload.get("claimed_by") != worker_id or payload.get("status") != "processing":
                return False
            payload["claim_expires_at"] = datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc).replace(microsecond=0).isoformat()
            payload["updated_at"] = datetime.fromtimestamp(now, tz=timezone.utc).replace(microsecond=0).isoformat()
            self._write_job(payload)
            return True

    def release_job_claim(self, *, job_id: str, worker_id: str) -> None:
        self.purge_expired()
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return
            payload = json.loads(row["payload_json"])
            if payload.get("claimed_by") != worker_id:
                return
            payload["claimed_by"] = None
            payload["claim_expires_at"] = None
            self._write_job(payload)

    def set_request_job_index(self, client_id: str, request_id: str, job_id: str) -> None:
        # The jobs table is the source of truth; the kv entry keeps compatibility
        # with explicit request-id lookups and can be TTL-bound with the job.
        self.set_with_ttl(self._request_index_key(client_id, request_id), job_id, JOB_RETENTION_COMPLETED_SECONDS)

    def get_request_job_index(self, client_id: str, request_id: str) -> str | None:
        value = self.get(self._request_index_key(client_id, request_id))
        job_id = str(value) if value else None
        if not job_id:
            return None
        if self.job_get(job_id) is None:
            self.delete_request_job_index(client_id, request_id)
            return None
        return job_id

    def delete_request_job_index(self, client_id: str, request_id: str) -> None:
        self.delete(self._request_index_key(client_id, request_id))

    def check_rate_limit(
        self,
        *,
        client_id: str,
        route: str,
        rate_limit_per_minute: int,
        burst_limit: int,
        window_seconds: float = AUTH_RATE_LIMIT_WINDOW_SECONDS,
    ) -> RateLimitDecision:
        key = self._rate_limit_key(client_id, route)
        now = time.time()
        with self._lock:
            payload = self._get_kv_locked(key)
            tokens = float(burst_limit)
            last_refill_at = now
            if payload:
                tokens = float(payload.get("tokens", tokens))
                last_refill_at = float(payload.get("last_refill_at", now))
            refill_rate = rate_limit_per_minute / max(window_seconds, 1.0)
            elapsed = max(0.0, now - last_refill_at)
            tokens = min(float(burst_limit), tokens + (elapsed * refill_rate))
            retry_after = 0.0
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            else:
                retry_after = max(0.0, (1.0 - tokens) / max(refill_rate, 1e-6))
            current_count = max(0, int(round(burst_limit - tokens)))
            self._set_kv_locked(
                key,
                {"tokens": tokens, "last_refill_at": now},
                max(window_seconds * 2, 120.0),
            )
            self._conn.commit()
        return RateLimitDecision(
            allowed=allowed,
            current_count=current_count,
            retry_after_seconds=retry_after,
            tokens_remaining=max(0.0, tokens),
        )

    def increment_daily_quota(self, *, client_id: str, daily_quota: int) -> QuotaDecision:
        if daily_quota <= 0:
            return QuotaDecision(allowed=True, current_count=0, limit=0, retry_after_seconds=0.0)
        key = self._quota_key(client_id)
        now = time.time()
        with self._lock:
            payload = self._get_kv_locked(key) or {"count": 0}
            current = int(payload.get("count", 0))
            allowed = current < daily_quota
            if allowed:
                current += 1
                seconds_until_reset = self._seconds_until_next_utc_day(now)
                self._set_kv_locked(key, {"count": current}, seconds_until_reset)
                self._conn.commit()
            else:
                seconds_until_reset = self._seconds_until_next_utc_day(now)
        return QuotaDecision(
            allowed=allowed,
            current_count=current,
            limit=daily_quota,
            retry_after_seconds=seconds_until_reset,
        )

    def acquire_concurrency_slot(self, *, client_id: str, max_concurrent_jobs: int, ttl_seconds: float) -> str | None:
        now = time.time()
        token = str(uuid.uuid4())
        with self._lock:
            self._conn.execute("DELETE FROM concurrency_slots WHERE client_id = ? AND expires_at <= ?", (client_id, now))
            row = self._conn.execute(
                "SELECT COUNT(*) AS active_count FROM concurrency_slots WHERE client_id = ?",
                (client_id,),
            ).fetchone()
            active_count = int(row["active_count"] or 0)
            if active_count >= max_concurrent_jobs:
                return None
            self._conn.execute(
                "INSERT INTO concurrency_slots (client_id, token, expires_at) VALUES (?, ?, ?)",
                (client_id, token, now + ttl_seconds),
            )
            self._conn.commit()
        return token

    def release_concurrency_slot(self, *, client_id: str, token: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM concurrency_slots WHERE client_id = ? AND token = ?",
                (client_id, token),
            )
            self._conn.commit()

    def list_concurrency_tokens(self, client_id: str) -> list[str]:
        self.purge_expired()
        with self._lock:
            rows = self._conn.execute(
                "SELECT token FROM concurrency_slots WHERE client_id = ?",
                (client_id,),
            ).fetchall()
        return [str(row["token"]) for row in rows]

    def set_with_ttl(self, key: str, value: Any, ttl_seconds: float) -> None:
        with self._lock:
            self._set_kv_locked(key, value, ttl_seconds)
            self._conn.commit()

    def get(self, key: str) -> Any | None:
        self.purge_expired()
        with self._lock:
            payload = self._get_kv_locked(key)
        return None if payload is None else payload

    def delete(self, key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM kv WHERE key = ?", (self._ns(key),))
            self._conn.commit()

    def get_upstream_health(self, upstream_service: str) -> UpstreamHealthRecord:
        payload = self.get(self._upstream_health_key(upstream_service))
        if not payload:
            return UpstreamHealthRecord()
        return UpstreamHealthRecord(**payload)

    def set_upstream_health(self, upstream_service: str, record: UpstreamHealthRecord, *, ttl_seconds: float | None = None) -> None:
        self.set_with_ttl(
            self._upstream_health_key(upstream_service),
            asdict(record),
            ttl_seconds or max(UPSTREAM_HEALTH_TTL_SECONDS, 1.0),
        )

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                expires_at REAL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_client_request ON jobs(client_id, request_id);
            CREATE TABLE IF NOT EXISTS kv (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                expires_at REAL
            );
            CREATE TABLE IF NOT EXISTS concurrency_slots (
                client_id TEXT NOT NULL,
                token TEXT PRIMARY KEY,
                expires_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_concurrency_client ON concurrency_slots(client_id);
            """
        )
        self._conn.commit()

    def _write_job(self, job_payload: dict[str, Any]) -> None:
        expires_at = None
        if job_payload.get("status") in {"completed", "failed", "timed_out", "interrupted"}:
            expires_at = _terminal_timestamp_from_job_payload(job_payload) + _retention_seconds_for_status(str(job_payload.get("status")))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, client_id, request_id, status, payload_json, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    client_id=excluded.client_id,
                    request_id=excluded.request_id,
                    status=excluded.status,
                    payload_json=excluded.payload_json,
                    expires_at=excluded.expires_at
                """,
                (
                    job_payload["job_id"],
                    job_payload["client_id"],
                    job_payload["request_id"],
                    job_payload["status"],
                    json.dumps(job_payload, ensure_ascii=True),
                    expires_at,
                ),
            )
            self._set_kv_locked(
                self._request_index_key(job_payload["client_id"], job_payload["request_id"]),
                job_payload["job_id"],
                max(1.0, expires_at - time.time()) if expires_at else 86400.0,
            )
            self._conn.commit()

    def _ns(self, key: str) -> str:
        return f"{RUNTIME_STATE_NAMESPACE}:{key}"

    def _request_index_key(self, client_id: str, request_id: str) -> str:
        return f"job_request:{client_id}:{request_id}"

    def _rate_limit_key(self, client_id: str, route: str) -> str:
        return f"rate_limit:{client_id}:{route}"

    def _quota_key(self, client_id: str) -> str:
        return f"daily_quota:{client_id}:{time.strftime('%Y-%m-%d', time.gmtime())}"

    def _upstream_health_key(self, upstream_service: str) -> str:
        return f"upstream_health:{upstream_service}"

    def _set_kv_locked(self, key: str, value: Any, ttl_seconds: float) -> None:
        self._conn.execute(
            """
            INSERT INTO kv (key, value_json, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, expires_at=excluded.expires_at
            """,
            (self._ns(key), json.dumps(value, ensure_ascii=True), time.time() + ttl_seconds),
        )

    def _get_kv_locked(self, key: str) -> Any | None:
        row = self._conn.execute(
            "SELECT value_json, expires_at FROM kv WHERE key = ?",
            (self._ns(key),),
        ).fetchone()
        if not row:
            return None
        expires_at = row["expires_at"]
        if expires_at is not None and expires_at <= time.time():
            self._conn.execute("DELETE FROM kv WHERE key = ?", (self._ns(key),))
            return None
        return json.loads(row["value_json"])

    def _seconds_until_next_utc_day(self, now: float) -> float:
        return _seconds_until_next_utc_day(now)


UPSTREAM_HEALTH_TTL_SECONDS = float(os.getenv("UPSTREAM_HEALTH_TTL_SECONDS", "3600"))


class RedisRuntimeStateStore(RuntimeStateStore):
    """Redis-backed runtime state for production multi-instance enforcement."""

    def __init__(self, redis_url: str) -> None:
        if redis_lib is None:
            raise RuntimeStateUnavailableError("Redis backend requested but redis package is not installed.")
        self.redis = redis_lib.from_url(redis_url, decode_responses=True)

    def backend_name(self) -> str:
        return "redis"

    def ping(self) -> None:
        try:
            self.redis.ping()
        except RedisError as exc:  # pragma: no cover - requires live redis
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def purge_expired(self) -> None:
        # Redis handles expirations natively.
        return None

    def clear_all(self) -> None:
        try:
            keys = list(self.redis.scan_iter(match=f"{RUNTIME_STATE_NAMESPACE}:*"))
            if keys:
                self.redis.delete(*keys)
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def job_create(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_update(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_get(self, job_id: str) -> dict[str, Any] | None:
        raw = self.get(self._job_key(job_id))
        return raw if isinstance(raw, dict) else None

    def job_get_by_request_id(self, client_id: str, request_id: str) -> dict[str, Any] | None:
        job_id = self.get_request_job_index(client_id, request_id)
        return self.job_get(job_id) if job_id else None

    def job_list_by_client(self, client_id: str, *, statuses: set[str] | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for key in self.redis.scan_iter(match=f"{self._ns('job')}:*"):
            raw = self.redis.get(key)
            if not raw:
                continue
            payload = json.loads(raw)
            if payload.get("client_id") != client_id:
                continue
            if statuses and payload.get("status") not in statuses:
                continue
            results.append(payload)
        return results

    def job_delete(self, job_id: str) -> None:
        payload = self.job_get(job_id)
        if payload:
            self.delete_request_job_index(payload["client_id"], payload["request_id"])
        self.delete(self._job_key(job_id))

    def claim_next_job(self, *, worker_id: str, claim_ttl_seconds: float) -> dict[str, Any] | None:
        now = time.time()
        claim_expires_at = datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc).replace(microsecond=0).isoformat()
        try:
            candidates: list[tuple[str, dict[str, Any]]] = []
            for key in self.redis.scan_iter(match=f"{self._ns('job')}:*"):
                raw = self.redis.get(key)
                if not raw:
                    continue
                payload = json.loads(raw)
                if payload.get("status") not in {"queued", "processing"}:
                    continue
                candidates.append((key, payload))
            candidates.sort(key=lambda item: item[1].get("created_at") or "")
            for key, payload in candidates:
                current_status = payload.get("status")
                current_claim_expiry = payload.get("claim_expires_at")
                if current_status == "processing" and current_claim_expiry:
                    try:
                        if datetime.fromisoformat(str(current_claim_expiry)).timestamp() > now:
                            continue
                    except ValueError:
                        pass
                with self.redis.pipeline() as pipe:
                    pipe.watch(key)
                    latest_raw = pipe.get(key)
                    if not latest_raw:
                        pipe.reset()
                        continue
                    latest = json.loads(latest_raw)
                    latest_status = latest.get("status")
                    latest_claim_expiry = latest.get("claim_expires_at")
                    if latest_status == "processing" and latest_claim_expiry:
                        try:
                            if datetime.fromisoformat(str(latest_claim_expiry)).timestamp() > now:
                                pipe.reset()
                                continue
                        except ValueError:
                            pass
                    latest["status"] = "processing"
                    latest["claimed_by"] = worker_id
                    latest["claim_expires_at"] = claim_expires_at
                    latest["updated_at"] = datetime.fromtimestamp(now, tz=timezone.utc).replace(microsecond=0).isoformat()
                    if not latest.get("started_at"):
                        latest["started_at"] = latest["updated_at"]
                    pipe.multi()
                    ttl = int(self.redis.ttl(key))
                    pipe.set(key, json.dumps(latest, ensure_ascii=True))
                    if ttl > 0:
                        pipe.expire(key, ttl)
                    pipe.execute()
                    return latest
        except (RedisError, WatchError) as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc
        return None

    def extend_job_claim(self, *, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
        key = self._ns(self._job_key(job_id))
        now = time.time()
        try:
            with self.redis.pipeline() as pipe:
                pipe.watch(key)
                raw = pipe.get(key)
                if not raw:
                    pipe.reset()
                    return False
                payload = json.loads(raw)
                if payload.get("claimed_by") != worker_id or payload.get("status") != "processing":
                    pipe.reset()
                    return False
                payload["claim_expires_at"] = datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc).replace(microsecond=0).isoformat()
                payload["updated_at"] = datetime.fromtimestamp(now, tz=timezone.utc).replace(microsecond=0).isoformat()
                ttl = int(self.redis.ttl(key))
                pipe.multi()
                pipe.set(key, json.dumps(payload, ensure_ascii=True))
                if ttl > 0:
                    pipe.expire(key, ttl)
                pipe.execute()
                return True
        except (RedisError, WatchError) as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def release_job_claim(self, *, job_id: str, worker_id: str) -> None:
        key = self._ns(self._job_key(job_id))
        try:
            with self.redis.pipeline() as pipe:
                pipe.watch(key)
                raw = pipe.get(key)
                if not raw:
                    pipe.reset()
                    return
                payload = json.loads(raw)
                if payload.get("claimed_by") != worker_id:
                    pipe.reset()
                    return
                payload["claimed_by"] = None
                payload["claim_expires_at"] = None
                ttl = int(self.redis.ttl(key))
                pipe.multi()
                pipe.set(key, json.dumps(payload, ensure_ascii=True))
                if ttl > 0:
                    pipe.expire(key, ttl)
                pipe.execute()
        except (RedisError, WatchError) as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def set_request_job_index(self, client_id: str, request_id: str, job_id: str) -> None:
        self.set_with_ttl(self._request_index_key(client_id, request_id), job_id, 86400.0)

    def get_request_job_index(self, client_id: str, request_id: str) -> str | None:
        value = self.get(self._request_index_key(client_id, request_id))
        job_id = str(value) if value else None
        if not job_id:
            return None
        if self.job_get(job_id) is None:
            self.delete_request_job_index(client_id, request_id)
            return None
        return job_id

    def delete_request_job_index(self, client_id: str, request_id: str) -> None:
        self.delete(self._request_index_key(client_id, request_id))

    def check_rate_limit(
        self,
        *,
        client_id: str,
        route: str,
        rate_limit_per_minute: int,
        burst_limit: int,
        window_seconds: float = AUTH_RATE_LIMIT_WINDOW_SECONDS,
    ) -> RateLimitDecision:
        key = self._rate_limit_key(client_id, route)
        now = time.time()
        deadline = now + 2.0
        while time.time() < deadline:
            try:
                with self.redis.pipeline() as pipe:
                    pipe.watch(self._ns(key))
                    raw = pipe.get(self._ns(key))
                    payload = json.loads(raw) if raw else {}
                    tokens = float(payload.get("tokens", burst_limit))
                    last_refill_at = float(payload.get("last_refill_at", now))
                    refill_rate = rate_limit_per_minute / max(window_seconds, 1.0)
                    elapsed = max(0.0, now - last_refill_at)
                    tokens = min(float(burst_limit), tokens + (elapsed * refill_rate))
                    retry_after = 0.0
                    allowed = tokens >= 1.0
                    if allowed:
                        tokens -= 1.0
                    else:
                        retry_after = max(0.0, (1.0 - tokens) / max(refill_rate, 1e-6))
                    current_count = max(0, int(round(burst_limit - tokens)))
                    pipe.multi()
                    pipe.set(self._ns(key), json.dumps({"tokens": tokens, "last_refill_at": now}, ensure_ascii=True))
                    pipe.expire(self._ns(key), int(max(window_seconds * 2, 120.0)))
                    pipe.execute()
                    return RateLimitDecision(allowed=allowed, current_count=current_count, retry_after_seconds=retry_after, tokens_remaining=max(0.0, tokens))
            except WatchError:  # pragma: no cover
                continue
            except RedisError as exc:  # pragma: no cover
                raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc
        raise RuntimeStateUnavailableError("Redis runtime state backend contention prevented rate-limit enforcement.")

    def increment_daily_quota(self, *, client_id: str, daily_quota: int) -> QuotaDecision:
        if daily_quota <= 0:
            return QuotaDecision(allowed=True, current_count=0, limit=0, retry_after_seconds=0.0)
        key = self._quota_key(client_id)
        try:
            current = int(self.redis.incr(self._ns(key)))
            if current == 1:
                self.redis.expire(self._ns(key), int(self._seconds_until_next_utc_day(time.time())))
            allowed = current <= daily_quota
            return QuotaDecision(
                allowed=allowed,
                current_count=current,
                limit=daily_quota,
                retry_after_seconds=self.redis.ttl(self._ns(key)) if not allowed else 0.0,
            )
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def acquire_concurrency_slot(self, *, client_id: str, max_concurrent_jobs: int, ttl_seconds: float) -> str | None:
        key = self._ns(self._concurrency_key(client_id))
        token = str(uuid.uuid4())
        now = time.time()
        deadline = now + 2.0
        while time.time() < deadline:
            try:
                with self.redis.pipeline() as pipe:
                    pipe.watch(key)
                    pipe.zremrangebyscore(key, "-inf", now)
                    active_count = pipe.zcard(key)
                    if int(active_count) >= max_concurrent_jobs:
                        pipe.reset()
                        return None
                    pipe.multi()
                    pipe.zadd(key, {token: now + ttl_seconds})
                    pipe.expire(key, int(max(ttl_seconds, 1)))
                    pipe.execute()
                    return token
            except WatchError:  # pragma: no cover
                continue
            except RedisError as exc:  # pragma: no cover
                raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc
        raise RuntimeStateUnavailableError("Redis runtime state backend contention prevented concurrency enforcement.")

    def release_concurrency_slot(self, *, client_id: str, token: str) -> None:
        try:
            self.redis.zrem(self._ns(self._concurrency_key(client_id)), token)
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def list_concurrency_tokens(self, client_id: str) -> list[str]:
        key = self._ns(self._concurrency_key(client_id))
        now = time.time()
        try:
            self.redis.zremrangebyscore(key, "-inf", now)
            return [str(token) for token in self.redis.zrange(key, 0, -1)]
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def set_with_ttl(self, key: str, value: Any, ttl_seconds: float) -> None:
        try:
            self.redis.setex(self._ns(key), int(max(ttl_seconds, 1)), json.dumps(value, ensure_ascii=True))
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def get(self, key: str) -> Any | None:
        try:
            raw = self.redis.get(self._ns(key))
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc
        return json.loads(raw) if raw else None

    def delete(self, key: str) -> None:
        try:
            self.redis.delete(self._ns(key))
        except RedisError as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def get_upstream_health(self, upstream_service: str) -> UpstreamHealthRecord:
        payload = self.get(self._upstream_health_key(upstream_service))
        return UpstreamHealthRecord(**payload) if payload else UpstreamHealthRecord()

    def set_upstream_health(self, upstream_service: str, record: UpstreamHealthRecord, *, ttl_seconds: float | None = None) -> None:
        self.set_with_ttl(
            self._upstream_health_key(upstream_service),
            asdict(record),
            ttl_seconds or max(UPSTREAM_HEALTH_TTL_SECONDS, 1.0),
        )

    def _write_job(self, job_payload: dict[str, Any]) -> None:
        ttl = 86400.0
        if job_payload.get("status") in {"completed", "failed", "timed_out", "interrupted"}:
            terminal_at = _terminal_timestamp_from_job_payload(job_payload)
            ttl = max(1.0, (terminal_at + _retention_seconds_for_status(str(job_payload.get("status")))) - time.time())
        self.set_with_ttl(self._job_key(job_payload["job_id"]), job_payload, ttl)
        self.set_with_ttl(self._request_index_key(job_payload["client_id"], job_payload["request_id"]), job_payload["job_id"], ttl)

    def _ns(self, key: str) -> str:
        return f"{RUNTIME_STATE_NAMESPACE}:{key}"

    def _job_key(self, job_id: str) -> str:
        return f"job:{job_id}"

    def _request_index_key(self, client_id: str, request_id: str) -> str:
        return f"job_request:{client_id}:{request_id}"

    def _rate_limit_key(self, client_id: str, route: str) -> str:
        return f"rate_limit:{client_id}:{route}"

    def _quota_key(self, client_id: str) -> str:
        return f"daily_quota:{client_id}:{time.strftime('%Y-%m-%d', time.gmtime())}"

    def _concurrency_key(self, client_id: str) -> str:
        return f"concurrency:{client_id}"

    def _upstream_health_key(self, upstream_service: str) -> str:
        return f"upstream_health:{upstream_service}"

    def _seconds_until_next_utc_day(self, now: float) -> float:
        return _seconds_until_next_utc_day(now)


_runtime_state_store: RuntimeStateStore | None = None


def _build_runtime_state_store() -> RuntimeStateStore:
    backend = RUNTIME_STATE_BACKEND
    if backend not in {"auto", "redis", "sqlite"}:
        raise RuntimeStateUnavailableError("RUNTIME_STATE_BACKEND must be one of auto, redis, or sqlite.")

    if backend in {"auto", "redis"} and RUNTIME_STATE_REDIS_URL:
        try:
            store = RedisRuntimeStateStore(RUNTIME_STATE_REDIS_URL)
            store.ping()
            return store
        except RuntimeStateUnavailableError:
            if backend == "redis" or _is_production_like_runtime():
                raise

    if backend == "redis":
        raise RuntimeStateUnavailableError("Redis runtime state backend requested but no RUNTIME_STATE_REDIS_URL/REDIS_URL configured.")

    store = SQLiteRuntimeStateStore(RUNTIME_STATE_SQLITE_PATH)
    store.ping()
    return store


def get_runtime_state_store() -> RuntimeStateStore:
    global _runtime_state_store
    if _runtime_state_store is None:
        _runtime_state_store = _build_runtime_state_store()
    return _runtime_state_store


def reset_runtime_state_store() -> None:
    global _runtime_state_store
    if _runtime_state_store is not None and isinstance(_runtime_state_store, SQLiteRuntimeStateStore):
        with _runtime_state_store._lock:
            _runtime_state_store._conn.close()
    _runtime_state_store = None
