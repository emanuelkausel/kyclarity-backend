"""Durable runtime state for jobs, limits, quotas, concurrency, and health.

The backend must not depend on process-local memory for operator-visible job
status or client-scoped enforcement. This module keeps the state surface small
and metadata-only: no raw uploads, OCR text, prompts, or full upstream payloads
are stored here.
"""

from __future__ import annotations

import json
import math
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
    JOB_PROTOCOL_VERSION,
    JOB_RETENTION_COMPLETED_SECONDS,
    JOB_RETENTION_FAILED_SECONDS,
    JOB_RETENTION_TIMED_OUT_SECONDS,
    JOB_TOMBSTONE_TTL_SECONDS,
    JOB_V2_RETENTION_COMPLETED_SECONDS,
    JOB_V2_RETENTION_FAILED_SECONDS,
    JOB_V2_RETENTION_TIMED_OUT_SECONDS,
    REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
    REDIS_SOCKET_TIMEOUT_SECONDS,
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

_TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "timed_out", "interrupted"})
_REDIS_JOB_CAS_MAX_ATTEMPTS = 32
_REDIS_JOB_CAS_TIMEOUT_SECONDS = 2.0


class RuntimeStateUnavailableError(RuntimeError):
    """Raised when the configured durable state backend is unavailable."""


class JobProtocolConflictError(RuntimeStateUnavailableError):
    """Raised when a legacy mutation targets a versioned job identity."""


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
class JobReservationDecision:
    """Atomic outcome for one caller-owned idempotency identity."""

    outcome: str
    job_payload: dict[str, Any] | None = None
    tombstone: dict[str, Any] | None = None
    reservation_token: str | None = None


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


def _job_uses_protocol_v2(job_payload: dict[str, Any]) -> bool:
    return job_payload.get("protocol_version") == JOB_PROTOCOL_VERSION


def _retention_seconds_for_job(job_payload: dict[str, Any]) -> float:
    """Select fixed v2 lifetimes without changing the legacy retention API."""

    status = str(job_payload.get("status") or "")
    if not _job_uses_protocol_v2(job_payload):
        return _retention_seconds_for_status(status)
    if status == "completed":
        return JOB_V2_RETENTION_COMPLETED_SECONDS
    if status == "timed_out":
        return JOB_V2_RETENTION_TIMED_OUT_SECONDS
    return JOB_V2_RETENTION_FAILED_SECONDS


def _utc_iso_from_timestamp(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
    )


def _timestamp_from_utc_iso(value: Any) -> float:
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("Lifecycle timestamp must be UTC.")
    return parsed.timestamp()


def _seconds_until_next_utc_day(now: float | None = None) -> float:
    reference = datetime.fromtimestamp(now or time.time(), tz=timezone.utc)
    next_midnight = (reference + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, (next_midnight - reference).total_seconds())


def _terminal_timestamp_from_job_payload(job_payload: dict[str, Any]) -> float:
    status = str(job_payload.get("status") or "")
    timestamp_value = None
    if status == "completed":
        timestamp_value = job_payload.get("completed_at") or job_payload.get("updated_at")
    elif status in {"failed", "timed_out", "interrupted"}:
        timestamp_value = job_payload.get("failed_at") or job_payload.get("updated_at")
    if not timestamp_value:
        return time.time()
    try:
        return datetime.fromisoformat(str(timestamp_value)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return time.time()


def _job_is_claimable(job_payload: dict[str, Any], *, now: float) -> bool:
    """Return whether a queued/stale-processing job may receive a new owner."""

    status = job_payload.get("status")
    if status == "queued":
        return True
    if status != "processing":
        return False
    claim_expires_at = job_payload.get("claim_expires_at")
    if not claim_expires_at:
        return True
    try:
        return datetime.fromisoformat(str(claim_expires_at)).timestamp() <= now
    except (TypeError, ValueError):
        # A malformed lease cannot remain authoritative forever. The WATCH/CAS
        # below still ensures only one worker can repair and claim the record.
        return True


def _same_job_identity(stored: dict[str, Any], incoming: dict[str, Any]) -> bool:
    """Compare only non-sensitive identity fields used by idempotency."""

    return (
        stored.get("job_id") == incoming.get("job_id")
        and stored.get("client_id") == incoming.get("client_id")
        and stored.get("intent_digest") == incoming.get("intent_digest")
        and stored.get("protocol_version") == incoming.get("protocol_version")
    )


def _same_bound_job_identity(stored: dict[str, Any], incoming: dict[str, Any]) -> bool:
    """Compare every immutable field after the original request ID is bound."""

    return (
        _same_job_identity(stored, incoming)
        and stored.get("request_id") == incoming.get("request_id")
    )


def _decode_indexed_job_id(raw: str | None) -> str | None:
    """Decode one Redis request index without accepting structured values."""

    if not raw:
        return None
    decoded = json.loads(raw)
    if not isinstance(decoded, str) or not decoded:
        raise RuntimeStateUnavailableError("Runtime job request index is invalid.")
    return decoded


def _build_job_request_binding(
    job_payload: dict[str, Any],
    *,
    expires_at: float,
) -> dict[str, str]:
    """Return the non-sensitive immutable identity guarded independently of its index."""

    return {
        "job_id": str(job_payload["job_id"]),
        "client_id": str(job_payload["client_id"]),
        "request_id": str(job_payload["request_id"]),
        "intent_digest": str(job_payload["intent_digest"]),
        "protocol_version": str(job_payload["protocol_version"]),
        "expires_at": _utc_iso_from_timestamp(expires_at),
    }


def _decode_job_request_binding(raw: str | None) -> dict[str, str] | None:
    """Decode the canonical Redis identity guard and fail closed on corruption."""

    if not raw:
        return None
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeStateUnavailableError(
            "Runtime job request binding is invalid."
        ) from exc
    required_fields = (
        "job_id",
        "client_id",
        "request_id",
        "intent_digest",
        "protocol_version",
        "expires_at",
    )
    if not isinstance(decoded, dict) or any(
        not isinstance(decoded.get(field), str) or not decoded[field]
        for field in required_fields
    ):
        raise RuntimeStateUnavailableError("Runtime job request binding is invalid.")
    try:
        _timestamp_from_utc_iso(decoded["expires_at"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeStateUnavailableError(
            "Runtime job request binding is invalid."
        ) from exc
    return {field: decoded[field] for field in required_fields}


def _redis_job_cas_attempts():
    """Bound retries by both monotonic time and a fixed attempt ceiling."""

    deadline = time.monotonic() + _REDIS_JOB_CAS_TIMEOUT_SECONDS
    for _attempt in range(_REDIS_JOB_CAS_MAX_ATTEMPTS):
        if time.monotonic() >= deadline:
            break
        yield


def _build_job_reservation(
    job_payload: dict[str, Any],
    *,
    reservation_token: str,
    reservation_expires_at: float,
) -> dict[str, Any]:
    """Allowlist the pre-acceptance record so upload metadata cannot enter it."""

    return {
        "job_id": str(job_payload["job_id"]),
        "client_id": str(job_payload["client_id"]),
        "request_id": str(job_payload["request_id"]),
        "status": "reserving",
        "created_at": str(job_payload["created_at"]),
        "updated_at": str(job_payload["updated_at"]),
        "files": [],
        "retry_count": 0,
        "intent_digest": str(job_payload["intent_digest"]),
        "protocol_version": JOB_PROTOCOL_VERSION,
        "reservation_token": reservation_token,
        "reservation_expires_at": reservation_expires_at,
    }


def _build_job_tombstone(job_payload: dict[str, Any]) -> dict[str, Any]:
    """Build the deliberately minimal terminal identity retained after data expiry."""

    if not _job_uses_protocol_v2(job_payload):
        raise ValueError("Only protocol v2 jobs have terminal tombstones.")
    terminal_at = _terminal_timestamp_from_job_payload(job_payload)
    result_expires_at = terminal_at + _retention_seconds_for_job(job_payload)
    tombstone_expires_at = terminal_at + JOB_TOMBSTONE_TTL_SECONDS
    return {
        "job_id": str(job_payload["job_id"]),
        "client_id": str(job_payload["client_id"]),
        "request_id": str(job_payload["request_id"]),
        "intent_digest": str(job_payload.get("intent_digest") or ""),
        "status": str(job_payload["status"]),
        "created_at": str(job_payload.get("created_at") or ""),
        "terminal_at": _utc_iso_from_timestamp(terminal_at),
        "result_expires_at": _utc_iso_from_timestamp(result_expires_at),
        "tombstone_expires_at": _utc_iso_from_timestamp(tombstone_expires_at),
        "protocol_version": JOB_PROTOCOL_VERSION,
    }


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
    def reserve_job(self, job_payload: dict[str, Any], *, lease_seconds: float) -> JobReservationDecision:
        raise NotImplementedError

    @abstractmethod
    def activate_job_reservation(self, job_payload: dict[str, Any], *, reservation_token: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def release_job_reservation(self, *, job_id: str, reservation_token: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def job_update(self, job_payload: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def job_update_terminal_if_claim_owner(
        self,
        job_payload: dict[str, Any],
        *,
        worker_id: str,
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    def job_get(self, job_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    @abstractmethod
    def job_get_tombstone(self, job_id: str) -> dict[str, Any] | None:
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
        self._conn = sqlite3.connect(
            database_path,
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            initialization_deadline = time.monotonic() + 5.0
            while True:
                try:
                    self._conn.execute("PRAGMA busy_timeout=10000")
                    self._conn.execute("PRAGMA journal_mode=WAL")
                    self._conn.execute("PRAGMA synchronous=NORMAL")
                    self._ensure_schema()
                    break
                except sqlite3.OperationalError as exc:
                    self._conn.rollback()
                    if (
                        "locked" not in str(exc).lower()
                        or time.monotonic() >= initialization_deadline
                    ):
                        self._conn.close()
                        raise
                    time.sleep(0.01)

    def backend_name(self) -> str:
        return "sqlite"

    def ping(self) -> None:
        with self._lock:
            self._conn.execute("SELECT 1").fetchone()

    def purge_expired(self) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.execute("DELETE FROM job_tombstones WHERE expires_at <= ?", (now,))
            self._conn.execute("DELETE FROM kv WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.execute("DELETE FROM concurrency_slots WHERE expires_at <= ?", (now,))
            self._conn.commit()

    def clear_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs")
            self._conn.execute("DELETE FROM job_tombstones")
            self._conn.execute("DELETE FROM kv")
            self._conn.execute("DELETE FROM concurrency_slots")
            self._conn.commit()

    def job_create(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def reserve_job(self, job_payload: dict[str, Any], *, lease_seconds: float) -> JobReservationDecision:
        """Atomically bind a job UUID to one client and one intent digest."""

        if not _job_uses_protocol_v2(job_payload):
            raise ValueError("Caller-owned reservations require protocol v2.")
        if lease_seconds <= 0:
            raise ValueError("Job reservation lease must be positive.")
        now = time.time()
        reservation_token = str(uuid.uuid4())
        with self._lock:
            try:
                # BEGIN IMMEDIATE serializes the identity decision across other
                # processes, not merely threads sharing this Python instance.
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute("DELETE FROM jobs WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
                self._conn.execute("DELETE FROM job_tombstones WHERE expires_at <= ?", (now,))
                self._conn.execute("DELETE FROM kv WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
                row = self._conn.execute(
                    "SELECT payload_json, expires_at FROM jobs WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                request_job_row = self._conn.execute(
                    "SELECT job_id FROM jobs WHERE client_id = ? AND request_id = ?",
                    (job_payload["client_id"], job_payload["request_id"]),
                ).fetchone()
                request_tombstone_row = self._conn.execute(
                    "SELECT job_id, expires_at FROM job_tombstones WHERE client_id = ? AND request_id = ?",
                    (job_payload["client_id"], job_payload["request_id"]),
                ).fetchone()
                if any(
                    indexed_row and indexed_row["job_id"] != job_payload["job_id"]
                    for indexed_row in (request_job_row, request_tombstone_row)
                ):
                    self._conn.commit()
                    return JobReservationDecision("conflict")
                incoming_indexed_job_id = self._get_kv_locked(
                    self._request_index_key(
                        str(job_payload["client_id"]),
                        str(job_payload["request_id"]),
                    )
                )
                if (
                    incoming_indexed_job_id is not None
                    and str(incoming_indexed_job_id) != job_payload["job_id"]
                ):
                    self._conn.commit()
                    return JobReservationDecision("conflict")
                if row:
                    stored = json.loads(row["payload_json"])
                    if not _same_job_identity(stored, job_payload):
                        self._conn.commit()
                        return JobReservationDecision("conflict")
                    stored_indexed_job_id = self._get_kv_locked(
                        self._request_index_key(
                            str(stored["client_id"]),
                            str(stored["request_id"]),
                        )
                    )
                    if stored_indexed_job_id not in {None, stored["job_id"]}:
                        self._conn.commit()
                        return JobReservationDecision("conflict")
                    if stored_indexed_job_id is None:
                        request_index_expires_at = (
                            float(request_tombstone_row["expires_at"])
                            if request_tombstone_row is not None
                            else (
                                float(row["expires_at"])
                                if row["expires_at"] is not None
                                else now + 86400.0
                            )
                        )
                        self._set_kv_until_locked(
                            self._request_index_key(
                                str(stored["client_id"]),
                                str(stored["request_id"]),
                            ),
                            stored["job_id"],
                            request_index_expires_at,
                        )
                    if stored.get("status") != "reserving":
                        self._conn.commit()
                        return JobReservationDecision("replay", job_payload=stored)
                    if float(stored.get("reservation_expires_at") or 0.0) > now:
                        self._conn.commit()
                        return JobReservationDecision("pending", job_payload=stored)
                    stored["updated_at"] = job_payload["updated_at"]
                    stored = _build_job_reservation(
                        stored,
                        reservation_token=reservation_token,
                        reservation_expires_at=now + lease_seconds,
                    )
                    self._conn.execute(
                        "UPDATE jobs SET payload_json = ?, status = ?, expires_at = ? WHERE job_id = ?",
                        (
                            json.dumps(stored, ensure_ascii=True),
                            "reserving",
                            now + JOB_TOMBSTONE_TTL_SECONDS,
                            stored["job_id"],
                        ),
                    )
                    self._set_kv_locked(
                        self._request_index_key(
                            str(stored["client_id"]),
                            str(stored["request_id"]),
                        ),
                        stored["job_id"],
                        JOB_TOMBSTONE_TTL_SECONDS,
                    )
                    self._conn.commit()
                    return JobReservationDecision(
                        "owned",
                        job_payload=stored,
                        reservation_token=reservation_token,
                    )

                tombstone_row = self._conn.execute(
                    "SELECT payload_json, expires_at FROM job_tombstones WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                if tombstone_row:
                    tombstone = json.loads(tombstone_row["payload_json"])
                    tombstone_indexed_job_id = self._get_kv_locked(
                        self._request_index_key(
                            str(tombstone["client_id"]),
                            str(tombstone["request_id"]),
                        )
                    )
                    identity_matches = _same_job_identity(tombstone, job_payload)
                    if identity_matches and tombstone_indexed_job_id is None:
                        self._set_kv_until_locked(
                            self._request_index_key(
                                str(tombstone["client_id"]),
                                str(tombstone["request_id"]),
                            ),
                            tombstone["job_id"],
                            float(tombstone_row["expires_at"]),
                        )
                    self._conn.commit()
                    if identity_matches and tombstone_indexed_job_id in {
                        None,
                        tombstone["job_id"],
                    }:
                        return JobReservationDecision("expired", tombstone=tombstone)
                    return JobReservationDecision("conflict")

                # A still-live index without its authoritative job/tombstone is
                # an ambiguous partial-expiry state. Wait for its TTL instead
                # of recreating an identity that may still be observed elsewhere.
                if str(incoming_indexed_job_id or "") == job_payload["job_id"]:
                    self._conn.commit()
                    return JobReservationDecision("pending")

                reserved = _build_job_reservation(
                    job_payload,
                    reservation_token=reservation_token,
                    reservation_expires_at=now + lease_seconds,
                )
                self._conn.execute(
                    """
                    INSERT INTO jobs (job_id, client_id, request_id, status, payload_json, expires_at)
                    VALUES (?, ?, ?, 'reserving', ?, ?)
                    """,
                    (
                        reserved["job_id"],
                        reserved["client_id"],
                        reserved["request_id"],
                        json.dumps(reserved, ensure_ascii=True),
                        now + JOB_TOMBSTONE_TTL_SECONDS,
                    ),
                )
                self._set_kv_locked(
                    self._request_index_key(reserved["client_id"], reserved["request_id"]),
                    reserved["job_id"],
                    JOB_TOMBSTONE_TTL_SECONDS,
                )
                self._conn.commit()
                return JobReservationDecision(
                    "owned",
                    job_payload=reserved,
                    reservation_token=reservation_token,
                )
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job reservation failed.") from exc

    def activate_job_reservation(self, job_payload: dict[str, Any], *, reservation_token: str) -> bool:
        if not _job_uses_protocol_v2(job_payload):
            return False
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                if not row:
                    self._conn.rollback()
                    return False
                stored = json.loads(row["payload_json"])
                indexed_job_id = self._get_kv_locked(
                    self._request_index_key(
                        str(stored.get("client_id") or ""),
                        str(stored.get("request_id") or ""),
                    )
                )
                tombstone_row = self._conn.execute(
                    "SELECT 1 FROM job_tombstones WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                if (
                    stored.get("status") != "reserving"
                    or stored.get("reservation_token") != reservation_token
                    or not _same_bound_job_identity(stored, job_payload)
                    or not _job_uses_protocol_v2(stored)
                    or indexed_job_id not in {None, stored.get("job_id")}
                    or tombstone_row is not None
                ):
                    self._conn.rollback()
                    return False
                activated = dict(job_payload)
                activated["status"] = "queued"
                activated["reservation_token"] = None
                activated["reservation_expires_at"] = None
                self._conn.execute(
                    "UPDATE jobs SET status = 'queued', payload_json = ?, expires_at = NULL WHERE job_id = ?",
                    (json.dumps(activated, ensure_ascii=True), activated["job_id"]),
                )
                self._set_kv_locked(
                    self._request_index_key(activated["client_id"], activated["request_id"]),
                    activated["job_id"],
                    86400.0,
                )
                self._conn.commit()
                return True
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job activation failed.") from exc

    def release_job_reservation(self, *, job_id: str, reservation_token: str) -> None:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if not row:
                    self._conn.rollback()
                    return
                stored = json.loads(row["payload_json"])
                if stored.get("status") != "reserving" or stored.get("reservation_token") != reservation_token:
                    self._conn.rollback()
                    return
                stored["reservation_token"] = None
                stored["reservation_expires_at"] = 0.0
                self._conn.execute(
                    "UPDATE jobs SET payload_json = ? WHERE job_id = ?",
                    (json.dumps(stored, ensure_ascii=True), job_id),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job reservation release failed.") from exc

    def job_update(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_update_terminal_if_claim_owner(
        self,
        job_payload: dict[str, Any],
        *,
        worker_id: str,
    ) -> bool:
        if job_payload.get("status") not in {"completed", "failed", "timed_out", "interrupted"}:
            raise ValueError("Claim-owner persistence requires a terminal job status.")
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                if not row:
                    self._conn.rollback()
                    return False
                stored = json.loads(row["payload_json"])
                indexed_job_id = self._get_kv_locked(
                    self._request_index_key(
                        str(stored.get("client_id") or ""),
                        str(stored.get("request_id") or ""),
                    )
                )
                tombstone_row = self._conn.execute(
                    "SELECT 1 FROM job_tombstones WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                if (
                    stored.get("status") != "processing"
                    or stored.get("claimed_by") != worker_id
                    or not _same_bound_job_identity(stored, job_payload)
                    or indexed_job_id not in {None, stored.get("job_id")}
                    or tombstone_row is not None
                ):
                    self._conn.rollback()
                    return False
                # _write_job joins this open transaction, so the owner check,
                # terminal result and payload-free tombstone commit atomically.
                self._write_job(job_payload)
                return True
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError(
                    "SQLite claim-owner terminal persistence failed."
                ) from exc

    def job_get(self, job_id: str) -> dict[str, Any] | None:
        self.purge_expired()
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def job_get_tombstone(self, job_id: str) -> dict[str, Any] | None:
        self.purge_expired()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM job_tombstones WHERE job_id = ?",
                (job_id,),
            ).fetchone()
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
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT client_id, request_id, payload_json FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                tombstone_row = self._conn.execute(
                    "SELECT 1 FROM job_tombstones WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if tombstone_row is not None or (
                    row is not None
                    and json.loads(row["payload_json"]).get("protocol_version")
                    is not None
                ):
                    # Explicit deletion belongs only to the legacy refresh
                    # contract. A v2 row/tombstone is an immutable identity.
                    raise JobProtocolConflictError(
                        "Versioned job identities cannot be explicitly deleted."
                    )
                self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
                if row:
                    index_key = self._request_index_key(
                        str(row["client_id"]),
                        str(row["request_id"]),
                    )
                    indexed_job_id = self._get_kv_locked(index_key)
                    if str(indexed_job_id or "") == job_id:
                        self._conn.execute(
                            "DELETE FROM kv WHERE key = ?",
                            (self._ns(index_key),),
                        )
                self._conn.commit()
            except JobProtocolConflictError:
                self._conn.rollback()
                raise
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job deletion failed.") from exc
            except Exception:
                self._conn.rollback()
                raise

    def claim_next_job(self, *, worker_id: str, claim_ttl_seconds: float) -> dict[str, Any] | None:
        self.purge_expired()
        with self._lock:
            try:
                # The claim decision must serialize across independent SQLite
                # connections/processes, not only callers sharing this RLock.
                self._conn.execute("BEGIN IMMEDIATE")
                now = time.time()
                claim_expires_at = (
                    datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc)
                    .replace(microsecond=0)
                    .isoformat()
                )
                rows = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE status IN ('queued', 'processing')"
                ).fetchall()
                payloads = sorted(
                    (json.loads(row["payload_json"]) for row in rows),
                    key=lambda payload: str(payload.get("created_at") or ""),
                )
                for payload in payloads:
                    if not _job_is_claimable(payload, now=now):
                        continue
                    payload["status"] = "processing"
                    payload["claimed_by"] = worker_id
                    payload["claim_expires_at"] = claim_expires_at
                    if not payload.get("started_at"):
                        payload["started_at"] = (
                            datetime.fromtimestamp(now, tz=timezone.utc)
                            .replace(microsecond=0)
                            .isoformat()
                        )
                    payload["updated_at"] = (
                        datetime.fromtimestamp(now, tz=timezone.utc)
                        .replace(microsecond=0)
                        .isoformat()
                    )
                    self._write_job(payload)
                    return payload
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job claim failed.") from exc
        return None

    def extend_job_claim(self, *, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
        self.purge_expired()
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                now = time.time()
                row = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if not row:
                    self._conn.rollback()
                    return False
                payload = json.loads(row["payload_json"])
                if payload.get("claimed_by") != worker_id or payload.get("status") != "processing":
                    self._conn.rollback()
                    return False
                payload["claim_expires_at"] = (
                    datetime.fromtimestamp(now + claim_ttl_seconds, tz=timezone.utc)
                    .replace(microsecond=0)
                    .isoformat()
                )
                payload["updated_at"] = (
                    datetime.fromtimestamp(now, tz=timezone.utc)
                    .replace(microsecond=0)
                    .isoformat()
                )
                self._write_job(payload)
                return True
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job claim extension failed.") from exc

    def release_job_claim(self, *, job_id: str, worker_id: str) -> None:
        self.purge_expired()
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if not row:
                    self._conn.rollback()
                    return
                payload = json.loads(row["payload_json"])
                if payload.get("claimed_by") != worker_id:
                    self._conn.rollback()
                    return
                payload["claimed_by"] = None
                payload["claim_expires_at"] = None
                self._write_job(payload)
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job claim release failed.") from exc

    def set_request_job_index(self, client_id: str, request_id: str, job_id: str) -> None:
        # The jobs table is the source of truth; the kv entry keeps compatibility
        # with explicit request-id lookups and can be TTL-bound with the job.
        self.set_with_ttl(self._request_index_key(client_id, request_id), job_id, JOB_RETENTION_COMPLETED_SECONDS)

    def get_request_job_index(self, client_id: str, request_id: str) -> str | None:
        value = self.get(self._request_index_key(client_id, request_id))
        job_id = str(value) if value else None
        if not job_id:
            return None
        if self.job_get(job_id) is None and self.job_get_tombstone(job_id) is None:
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
            CREATE TABLE IF NOT EXISTS job_tombstones (
                job_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                expires_at REAL NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_job_tombstones_client_request
                ON job_tombstones(client_id, request_id);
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
        # Only explicit v2 rows participate in the new tombstone protocol.
        # Legacy rows keep their historical result-expiry/404 semantics.
        terminal_rows = self._conn.execute(
            "SELECT payload_json FROM jobs WHERE status IN ('completed', 'failed', 'timed_out', 'interrupted')"
        ).fetchall()
        for row in terminal_rows:
            payload = json.loads(row["payload_json"])
            if not _job_uses_protocol_v2(payload):
                continue
            tombstone = _build_job_tombstone(payload)
            tombstone_expires_at = _timestamp_from_utc_iso(
                tombstone["tombstone_expires_at"]
            )
            if tombstone_expires_at <= time.time():
                continue
            indexed_job_id = self._get_kv_locked(
                self._request_index_key(
                    str(tombstone["client_id"]),
                    str(tombstone["request_id"]),
                )
            )
            if indexed_job_id is not None and str(indexed_job_id) != tombstone["job_id"]:
                raise RuntimeStateUnavailableError(
                    "SQLite v2 tombstone backfill found a request-index conflict."
                )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO job_tombstones
                    (job_id, client_id, request_id, payload_json, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    tombstone["job_id"],
                    tombstone["client_id"],
                    tombstone["request_id"],
                    json.dumps(tombstone, ensure_ascii=True),
                    tombstone_expires_at,
                ),
            )
            self._set_kv_until_locked(
                self._request_index_key(
                    str(tombstone["client_id"]),
                    str(tombstone["request_id"]),
                ),
                tombstone["job_id"],
                tombstone_expires_at,
            )
        self._conn.commit()

    def _write_job(self, job_payload: dict[str, Any]) -> None:
        protocol_version = job_payload.get("protocol_version")
        if protocol_version not in {None, JOB_PROTOCOL_VERSION}:
            raise ValueError("Unsupported async job protocol version.")
        status = str(job_payload.get("status") or "")
        terminal = status in _TERMINAL_JOB_STATUSES
        now = time.time()
        with self._lock:
            try:
                if not self._conn.in_transaction:
                    self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    "DELETE FROM jobs WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                )
                self._conn.execute(
                    "DELETE FROM job_tombstones WHERE expires_at <= ?",
                    (now,),
                )
                self._conn.execute(
                    "DELETE FROM kv WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                )

                existing_row = self._conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                existing_payload = (
                    json.loads(existing_row["payload_json"])
                    if existing_row is not None
                    else None
                )
                if existing_payload is not None and not _same_bound_job_identity(
                    existing_payload,
                    job_payload,
                ):
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence rejected an identity change."
                    )

                conflicting_job = self._conn.execute(
                    "SELECT job_id FROM jobs WHERE client_id = ? AND request_id = ?",
                    (job_payload["client_id"], job_payload["request_id"]),
                ).fetchone()
                conflicting_tombstone = self._conn.execute(
                    "SELECT job_id FROM job_tombstones WHERE client_id = ? AND request_id = ?",
                    (job_payload["client_id"], job_payload["request_id"]),
                ).fetchone()
                if any(
                    row is not None and row["job_id"] != job_payload["job_id"]
                    for row in (conflicting_job, conflicting_tombstone)
                ):
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence rejected a request-index conflict."
                    )

                request_index_key = self._request_index_key(
                    str(job_payload["client_id"]),
                    str(job_payload["request_id"]),
                )
                indexed_job_id = self._get_kv_locked(request_index_key)
                if indexed_job_id is not None and str(indexed_job_id) != job_payload["job_id"]:
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence rejected a request-index conflict."
                    )
                if existing_payload is None and str(indexed_job_id or "") == job_payload["job_id"]:
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence found an ambiguous request index."
                    )
                existing_tombstone_row = self._conn.execute(
                    "SELECT payload_json FROM job_tombstones WHERE job_id = ?",
                    (job_payload["job_id"],),
                ).fetchone()
                existing_tombstone = (
                    json.loads(existing_tombstone_row["payload_json"])
                    if existing_tombstone_row is not None
                    else None
                )
                if existing_payload is None and existing_tombstone is not None:
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence cannot resurrect a terminal identity."
                    )
                tombstone: dict[str, Any] | None = None
                expires_at: float | None = None
                request_index_expires_at = now + 86400.0
                if terminal:
                    if _job_uses_protocol_v2(job_payload):
                        proposed_tombstone = _build_job_tombstone(job_payload)
                        if existing_tombstone is not None:
                            immutable_lifecycle_fields = (
                                "status",
                                "terminal_at",
                                "result_expires_at",
                                "tombstone_expires_at",
                            )
                            if (
                                not _same_bound_job_identity(existing_tombstone, proposed_tombstone)
                                or any(
                                    existing_tombstone.get(field)
                                    != proposed_tombstone.get(field)
                                    for field in immutable_lifecycle_fields
                                )
                            ):
                                raise RuntimeStateUnavailableError(
                                    "SQLite job persistence rejected a tombstone rewrite."
                                )
                            tombstone = existing_tombstone
                        else:
                            tombstone = proposed_tombstone
                        expires_at = _timestamp_from_utc_iso(
                            tombstone["result_expires_at"]
                        )
                        request_index_expires_at = _timestamp_from_utc_iso(
                            tombstone["tombstone_expires_at"]
                        )
                    else:
                        if existing_tombstone is not None:
                            raise RuntimeStateUnavailableError(
                                "Legacy job persistence cannot reuse a v2 tombstone."
                            )
                        expires_at = (
                            _terminal_timestamp_from_job_payload(job_payload)
                            + _retention_seconds_for_job(job_payload)
                        )
                        request_index_expires_at = expires_at
                elif existing_tombstone is not None:
                    raise RuntimeStateUnavailableError(
                        "SQLite job persistence cannot resurrect a terminal identity."
                    )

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
                self._set_kv_until_locked(
                    request_index_key,
                    job_payload["job_id"],
                    request_index_expires_at,
                )
                if tombstone is not None:
                    tombstone_expires_at = _timestamp_from_utc_iso(
                        tombstone["tombstone_expires_at"]
                    )
                    self._conn.execute(
                        """
                        INSERT INTO job_tombstones
                            (job_id, client_id, request_id, payload_json, expires_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(job_id) DO UPDATE SET
                            client_id=excluded.client_id,
                            request_id=excluded.request_id,
                            payload_json=excluded.payload_json,
                            expires_at=excluded.expires_at
                        """,
                        (
                            tombstone["job_id"],
                            tombstone["client_id"],
                            tombstone["request_id"],
                            json.dumps(tombstone, ensure_ascii=True),
                            tombstone_expires_at,
                        ),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise RuntimeStateUnavailableError("SQLite job persistence failed.") from exc
            except Exception:
                self._conn.rollback()
                raise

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

    def _set_kv_until_locked(self, key: str, value: Any, expires_at: float) -> None:
        """Write an absolute expiry so retries cannot extend protocol deadlines."""

        self._conn.execute(
            """
            INSERT INTO kv (key, value_json, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, expires_at=excluded.expires_at
            """,
            (self._ns(key), json.dumps(value, ensure_ascii=True), expires_at),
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
        self.redis = redis_lib.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
            socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS,
            retry_on_timeout=False,
        )
        self._tombstones_backfilled = False

    def backend_name(self) -> str:
        return "redis"

    def ping(self) -> None:
        try:
            self.redis.ping()
            if not self._tombstones_backfilled:
                self._backfill_live_job_request_bindings()
                self._backfill_terminal_tombstones()
                self._tombstones_backfilled = True
        except RedisError as exc:  # pragma: no cover - requires live redis
            raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

    def _backfill_terminal_tombstones(self) -> None:
        """Add payload-free successors for terminal keys created by older code."""

        for key in self.redis.scan_iter(match=f"{self._ns('job')}:*"):
            raw = self.redis.get(key)
            if not raw:
                continue
            payload = json.loads(raw)
            if (
                payload.get("status") not in _TERMINAL_JOB_STATUSES
                or not _job_uses_protocol_v2(payload)
            ):
                continue
            tombstone_key = self._ns(
                self._job_tombstone_key(str(payload["job_id"]))
            )
            request_key = self._ns(
                self._request_index_key(
                    str(payload["client_id"]),
                    str(payload["request_id"]),
                )
            )
            binding_key = self._ns(
                self._request_binding_key(
                    str(payload["client_id"]),
                    str(payload["request_id"]),
                )
            )
            persisted = False
            for _ in _redis_job_cas_attempts():
                try:
                    with self.redis.pipeline() as pipe:
                        pipe.watch(key, request_key, binding_key, tombstone_key)
                        current_raw = pipe.get(key)
                        indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                        request_binding = _decode_job_request_binding(
                            pipe.get(binding_key)
                        )
                        existing_tombstone_raw = pipe.get(tombstone_key)
                        if not current_raw:
                            pipe.reset()
                            persisted = True
                            break
                        current = json.loads(current_raw)
                        if not _same_bound_job_identity(current, payload):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 tombstone backfill observed an identity change."
                            )
                        if (
                            current.get("status") not in _TERMINAL_JOB_STATUSES
                            or not _job_uses_protocol_v2(current)
                        ):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 tombstone backfill observed a lifecycle regression."
                            )
                        if indexed_job_id not in {None, str(current["job_id"])}:
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 tombstone backfill found a request-index conflict."
                            )
                        if request_binding is not None and not _same_bound_job_identity(
                            request_binding,
                            current,
                        ):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 tombstone backfill found a request-binding conflict."
                            )
                        # Derive the lifecycle only from the value read after
                        # WATCH. A terminal transition between SCAN and WATCH
                        # must never pair a newer result with an older 410.
                        tombstone = _build_job_tombstone(current)
                        if existing_tombstone_raw:
                            existing_tombstone = json.loads(existing_tombstone_raw)
                            immutable_lifecycle_fields = (
                                "status",
                                "terminal_at",
                                "result_expires_at",
                                "tombstone_expires_at",
                            )
                            if (
                                not _same_bound_job_identity(
                                    existing_tombstone,
                                    tombstone,
                                )
                                or any(
                                    existing_tombstone.get(field)
                                    != tombstone.get(field)
                                    for field in immutable_lifecycle_fields
                                )
                            ):
                                pipe.reset()
                                raise RuntimeStateUnavailableError(
                                    "Redis v2 tombstone backfill found a lifecycle conflict."
                                )
                            tombstone = existing_tombstone
                        now = time.time()
                        result_ttl = max(
                            1,
                            math.ceil(
                                _timestamp_from_utc_iso(
                                    tombstone["result_expires_at"]
                                )
                                - now
                            ),
                        )
                        tombstone_ttl = max(
                            1,
                            math.ceil(
                                _timestamp_from_utc_iso(
                                    tombstone["tombstone_expires_at"]
                                )
                                - now
                            ),
                        )
                        pipe.multi()
                        pipe.set(
                            tombstone_key,
                            json.dumps(tombstone, ensure_ascii=True),
                            ex=tombstone_ttl,
                        )
                        pipe.set(
                            request_key,
                            json.dumps(str(current["job_id"]), ensure_ascii=True),
                            ex=tombstone_ttl,
                        )
                        pipe.set(
                            binding_key,
                            json.dumps(
                                _build_job_request_binding(
                                    current,
                                    expires_at=_timestamp_from_utc_iso(
                                        tombstone["tombstone_expires_at"]
                                    ),
                                ),
                                ensure_ascii=True,
                            ),
                            ex=tombstone_ttl,
                        )
                        # Normalize old result TTLs to the same absolute
                        # terminal-at deadline as native v2 writes.
                        pipe.expire(key, result_ttl)
                        pipe.execute()
                        persisted = True
                        break
                except WatchError:
                    continue
            if not persisted:
                raise RuntimeStateUnavailableError(
                    "Redis v2 tombstone backfill contention exceeded its retry bound."
                )

    def _backfill_live_job_request_bindings(self) -> None:
        """Backfill pre-guard live v2 jobs before the API can accept requests."""

        for key in self.redis.scan_iter(match=f"{self._ns('job')}:*"):
            raw = self.redis.get(key)
            if not raw:
                continue
            payload = json.loads(raw)
            if (
                payload.get("status") in _TERMINAL_JOB_STATUSES
                or not _job_uses_protocol_v2(payload)
            ):
                continue
            request_key = self._ns(
                self._request_index_key(
                    str(payload["client_id"]),
                    str(payload["request_id"]),
                )
            )
            binding_key = self._ns(
                self._request_binding_key(
                    str(payload["client_id"]),
                    str(payload["request_id"]),
                )
            )
            tombstone_key = self._ns(
                self._job_tombstone_key(str(payload["job_id"]))
            )
            persisted = False
            for _ in _redis_job_cas_attempts():
                try:
                    with self.redis.pipeline() as pipe:
                        pipe.watch(key, request_key, binding_key, tombstone_key)
                        current_raw = pipe.get(key)
                        indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                        request_binding = _decode_job_request_binding(
                            pipe.get(binding_key)
                        )
                        tombstone_raw = pipe.get(tombstone_key)
                        if not current_raw:
                            pipe.reset()
                            persisted = True
                            break
                        current = json.loads(current_raw)
                        if current.get("status") in _TERMINAL_JOB_STATUSES:
                            # The terminal pass runs after this live pass and
                            # derives all deadlines from the watched result.
                            pipe.reset()
                            persisted = True
                            break
                        if (
                            not _job_uses_protocol_v2(current)
                            or not _same_bound_job_identity(current, payload)
                            or tombstone_raw is not None
                        ):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 request-binding backfill observed an identity change."
                            )
                        if indexed_job_id not in {None, str(current["job_id"])}:
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 request-binding backfill found an index conflict."
                            )
                        if request_binding is not None and not _same_bound_job_identity(
                            request_binding,
                            current,
                        ):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis v2 request-binding backfill found a guard conflict."
                            )
                        if indexed_job_id is not None and request_binding is not None:
                            pipe.reset()
                            persisted = True
                            break

                        now = time.time()
                        if request_binding is not None:
                            expires_at = _timestamp_from_utc_iso(
                                request_binding["expires_at"]
                            )
                            binding_key_ttl = int(pipe.ttl(binding_key))
                            if binding_key_ttl <= 0:
                                pipe.reset()
                                raise RuntimeStateUnavailableError(
                                    "Redis v2 request binding has no bounded retention."
                                )
                            ttl = min(
                                binding_key_ttl,
                                max(1, math.ceil(expires_at - now)),
                            )
                        else:
                            ttl_source_key = request_key if indexed_job_id else key
                            ttl = int(pipe.ttl(ttl_source_key))
                            if ttl <= 0:
                                pipe.reset()
                                raise RuntimeStateUnavailableError(
                                    "Redis v2 request-binding backfill requires bounded retention."
                                )
                            expires_at = now + ttl

                        pipe.multi()
                        if indexed_job_id is None:
                            pipe.set(
                                request_key,
                                json.dumps(str(current["job_id"]), ensure_ascii=True),
                                ex=ttl,
                            )
                        if request_binding is None:
                            pipe.set(
                                binding_key,
                                json.dumps(
                                    _build_job_request_binding(
                                        current,
                                        expires_at=expires_at,
                                    ),
                                    ensure_ascii=True,
                                ),
                                ex=ttl,
                            )
                        pipe.execute()
                        persisted = True
                        break
                except WatchError:
                    continue
            if not persisted:
                raise RuntimeStateUnavailableError(
                    "Redis v2 request-binding backfill contention exceeded its retry bound."
                )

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

    def reserve_job(self, job_payload: dict[str, Any], *, lease_seconds: float) -> JobReservationDecision:
        if not _job_uses_protocol_v2(job_payload):
            raise ValueError("Caller-owned reservations require protocol v2.")
        if lease_seconds <= 0:
            raise ValueError("Job reservation lease must be positive.")
        job_key = self._ns(self._job_key(job_payload["job_id"]))
        tombstone_key = self._ns(self._job_tombstone_key(job_payload["job_id"]))
        request_key = self._ns(
            self._request_index_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        binding_key = self._ns(
            self._request_binding_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        bound_request_key: str | None = None
        bound_binding_key: str | None = None

        def repair_request_pair(
            pipe: Any,
            *,
            pair_request_key: str,
            pair_binding_key: str,
            indexed_job_id: str | None,
            request_binding: dict[str, str] | None,
            authoritative_payload: dict[str, Any],
            now: float,
        ) -> bool:
            """Repair one missing redundant key inside the caller's watched CAS."""

            if indexed_job_id is None and request_binding is None:
                return False
            if indexed_job_id is not None and request_binding is not None:
                return True
            request_ttl: int | None = None
            binding_deadline: float | None = None
            if indexed_job_id is None:
                binding_deadline = _timestamp_from_utc_iso(
                    request_binding["expires_at"] if request_binding else None
                )
                binding_key_ttl = int(pipe.ttl(pair_binding_key))
                if binding_key_ttl <= 0:
                    raise RuntimeStateUnavailableError(
                        "Redis job request binding has no bounded retention."
                    )
                request_ttl = min(
                    binding_key_ttl,
                    max(1, math.ceil(binding_deadline - now)),
                )
            if request_binding is None:
                request_ttl = int(pipe.ttl(pair_request_key))
                if request_ttl <= 0:
                    raise RuntimeStateUnavailableError(
                        "Redis job request index has no bounded retention."
                    )
                binding_deadline = now + request_ttl

            pipe.multi()
            if indexed_job_id is None:
                pipe.set(
                    pair_request_key,
                    json.dumps(str(authoritative_payload["job_id"])),
                    ex=request_ttl,
                )
            if request_binding is None:
                pipe.set(
                    pair_binding_key,
                    json.dumps(
                        _build_job_request_binding(
                            authoritative_payload,
                            expires_at=float(binding_deadline),
                        ),
                        ensure_ascii=True,
                    ),
                    ex=request_ttl,
                )
            pipe.execute()
            return True

        for _ in _redis_job_cas_attempts():
            now = time.time()
            reservation_token = str(uuid.uuid4())
            try:
                with self.redis.pipeline() as pipe:
                    watched_keys = [job_key, request_key, binding_key, tombstone_key]
                    if bound_request_key and bound_request_key not in watched_keys:
                        watched_keys.append(bound_request_key)
                    if bound_binding_key and bound_binding_key not in watched_keys:
                        watched_keys.append(bound_binding_key)
                    pipe.watch(*watched_keys)
                    raw = pipe.get(job_key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    request_binding = _decode_job_request_binding(pipe.get(binding_key))
                    raw_tombstone = pipe.get(tombstone_key)
                    if indexed_job_id not in {None, str(job_payload["job_id"])}:
                        pipe.reset()
                        return JobReservationDecision("conflict")
                    if request_binding is not None and not _same_bound_job_identity(
                        request_binding,
                        job_payload,
                    ):
                        pipe.reset()
                        return JobReservationDecision("conflict")
                    if raw:
                        stored = json.loads(raw)
                        if not _same_job_identity(stored, job_payload):
                            pipe.reset()
                            return JobReservationDecision("conflict")
                        stored_request_key = self._ns(
                            self._request_index_key(
                                str(stored["client_id"]),
                                str(stored["request_id"]),
                            )
                        )
                        stored_binding_key = self._ns(
                            self._request_binding_key(
                                str(stored["client_id"]),
                                str(stored["request_id"]),
                            )
                        )
                        if (
                            stored_request_key not in watched_keys
                            or stored_binding_key not in watched_keys
                        ):
                            pipe.reset()
                            bound_request_key = stored_request_key
                            bound_binding_key = stored_binding_key
                            continue
                        stored_indexed_job_id = (
                            indexed_job_id
                            if stored_request_key == request_key
                            else _decode_indexed_job_id(pipe.get(stored_request_key))
                        )
                        stored_binding = (
                            request_binding
                            if stored_binding_key == binding_key
                            else _decode_job_request_binding(pipe.get(stored_binding_key))
                        )
                        if stored_indexed_job_id not in {None, stored["job_id"]}:
                            pipe.reset()
                            return JobReservationDecision("conflict")
                        if stored_binding is not None and not _same_bound_job_identity(
                            stored_binding,
                            stored,
                        ):
                            pipe.reset()
                            return JobReservationDecision("conflict")
                        if stored.get("status") != "reserving":
                            if not repair_request_pair(
                                pipe,
                                pair_request_key=stored_request_key,
                                pair_binding_key=stored_binding_key,
                                indexed_job_id=stored_indexed_job_id,
                                request_binding=stored_binding,
                                authoritative_payload=stored,
                                now=now,
                            ):
                                pipe.reset()
                                return JobReservationDecision("conflict")
                            return JobReservationDecision("replay", job_payload=stored)
                        if float(stored.get("reservation_expires_at") or 0.0) > now:
                            if not repair_request_pair(
                                pipe,
                                pair_request_key=stored_request_key,
                                pair_binding_key=stored_binding_key,
                                indexed_job_id=stored_indexed_job_id,
                                request_binding=stored_binding,
                                authoritative_payload=stored,
                                now=now,
                            ):
                                pipe.reset()
                                return JobReservationDecision("conflict")
                            return JobReservationDecision("pending", job_payload=stored)
                        stored["updated_at"] = job_payload["updated_at"]
                        stored = _build_job_reservation(
                            stored,
                            reservation_token=reservation_token,
                            reservation_expires_at=now + lease_seconds,
                        )
                        binding_expires_at = now + JOB_TOMBSTONE_TTL_SECONDS
                        binding_ttl = max(
                            1,
                            math.ceil(binding_expires_at - now),
                        )
                        pipe.multi()
                        pipe.set(
                            job_key,
                            json.dumps(stored, ensure_ascii=True),
                            ex=binding_ttl,
                        )
                        pipe.set(
                            stored_request_key,
                            json.dumps(stored["job_id"]),
                            ex=binding_ttl,
                        )
                        pipe.set(
                            stored_binding_key,
                            json.dumps(
                                _build_job_request_binding(
                                    stored,
                                    expires_at=binding_expires_at,
                                ),
                                ensure_ascii=True,
                            ),
                            ex=binding_ttl,
                        )
                        pipe.execute()
                        return JobReservationDecision(
                            "owned", job_payload=stored, reservation_token=reservation_token
                        )

                    if raw_tombstone:
                        tombstone = json.loads(raw_tombstone)
                        tombstone_request_key = self._ns(
                            self._request_index_key(
                                str(tombstone["client_id"]),
                                str(tombstone["request_id"]),
                            )
                        )
                        tombstone_binding_key = self._ns(
                            self._request_binding_key(
                                str(tombstone["client_id"]),
                                str(tombstone["request_id"]),
                            )
                        )
                        if (
                            tombstone_request_key not in watched_keys
                            or tombstone_binding_key not in watched_keys
                        ):
                            pipe.reset()
                            bound_request_key = tombstone_request_key
                            bound_binding_key = tombstone_binding_key
                            continue
                        tombstone_indexed_job_id = (
                            indexed_job_id
                            if tombstone_request_key == request_key
                            else _decode_indexed_job_id(pipe.get(tombstone_request_key))
                        )
                        tombstone_binding = (
                            request_binding
                            if tombstone_binding_key == binding_key
                            else _decode_job_request_binding(pipe.get(tombstone_binding_key))
                        )
                        identity_matches = (
                            _same_job_identity(tombstone, job_payload)
                            and tombstone_indexed_job_id
                            in {None, tombstone["job_id"]}
                            and (
                                tombstone_binding is None
                                or _same_bound_job_identity(
                                    tombstone_binding,
                                    tombstone,
                                )
                            )
                        )
                        if not identity_matches or not repair_request_pair(
                            pipe,
                            pair_request_key=tombstone_request_key,
                            pair_binding_key=tombstone_binding_key,
                            indexed_job_id=tombstone_indexed_job_id,
                            request_binding=tombstone_binding,
                            authoritative_payload=tombstone,
                            now=now,
                        ):
                            pipe.reset()
                            identity_matches = False
                        return JobReservationDecision(
                            "expired" if identity_matches else "conflict",
                            tombstone=tombstone if identity_matches else None,
                        )

                    if indexed_job_id == job_payload["job_id"]:
                        pipe.reset()
                        return JobReservationDecision("pending")
                    if request_binding is not None:
                        if repair_request_pair(
                            pipe,
                            pair_request_key=request_key,
                            pair_binding_key=binding_key,
                            indexed_job_id=indexed_job_id,
                            request_binding=request_binding,
                            authoritative_payload=job_payload,
                            now=now,
                        ):
                            return JobReservationDecision("pending")
                        pipe.reset()
                        return JobReservationDecision("conflict")

                    reserved = _build_job_reservation(
                        job_payload,
                        reservation_token=reservation_token,
                        reservation_expires_at=now + lease_seconds,
                    )
                    binding_expires_at = now + JOB_TOMBSTONE_TTL_SECONDS
                    binding_ttl = max(
                        1,
                        math.ceil(binding_expires_at - now),
                    )
                    pipe.multi()
                    pipe.set(
                        job_key,
                        json.dumps(reserved, ensure_ascii=True),
                        ex=binding_ttl,
                    )
                    pipe.set(
                        request_key,
                        json.dumps(reserved["job_id"]),
                        ex=binding_ttl,
                    )
                    pipe.set(
                        binding_key,
                        json.dumps(
                            _build_job_request_binding(
                                reserved,
                                expires_at=binding_expires_at,
                            ),
                            ensure_ascii=True,
                        ),
                        ex=binding_ttl,
                    )
                    pipe.execute()
                    return JobReservationDecision(
                        "owned", job_payload=reserved, reservation_token=reservation_token
                    )
            except WatchError:  # pragma: no cover - requires concurrent Redis
                continue
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError("Redis job reservation failed.") from exc
        raise RuntimeStateUnavailableError(
            "Redis job reservation contention exceeded its retry bound."
        )

    def activate_job_reservation(self, job_payload: dict[str, Any], *, reservation_token: str) -> bool:
        if not _job_uses_protocol_v2(job_payload):
            return False
        job_key = self._ns(self._job_key(job_payload["job_id"]))
        request_key = self._ns(
            self._request_index_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        binding_key = self._ns(
            self._request_binding_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        tombstone_key = self._ns(self._job_tombstone_key(job_payload["job_id"]))
        for _ in _redis_job_cas_attempts():
            try:
                with self.redis.pipeline() as pipe:
                    pipe.watch(job_key, request_key, binding_key, tombstone_key)
                    raw = pipe.get(job_key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    request_binding = _decode_job_request_binding(pipe.get(binding_key))
                    raw_tombstone = pipe.get(tombstone_key)
                    if not raw:
                        pipe.reset()
                        return False
                    stored = json.loads(raw)
                    if (
                        stored.get("status") != "reserving"
                        or stored.get("reservation_token") != reservation_token
                        or not _same_bound_job_identity(stored, job_payload)
                        or indexed_job_id not in {None, stored.get("job_id")}
                        or (
                            request_binding is not None
                            and not _same_bound_job_identity(request_binding, stored)
                        )
                        or (indexed_job_id is None and request_binding is None)
                        or raw_tombstone is not None
                    ):
                        pipe.reset()
                        return False
                    activated = dict(job_payload)
                    activated["status"] = "queued"
                    activated["reservation_token"] = None
                    activated["reservation_expires_at"] = None
                    now = time.time()
                    binding_expires_at = now + 86400.0
                    binding_ttl = max(1, math.ceil(binding_expires_at - now))
                    pipe.multi()
                    pipe.set(
                        job_key,
                        json.dumps(activated, ensure_ascii=True),
                        ex=binding_ttl,
                    )
                    pipe.set(
                        request_key,
                        json.dumps(activated["job_id"], ensure_ascii=True),
                        ex=binding_ttl,
                    )
                    pipe.set(
                        binding_key,
                        json.dumps(
                            _build_job_request_binding(
                                activated,
                                expires_at=binding_expires_at,
                            ),
                            ensure_ascii=True,
                        ),
                        ex=binding_ttl,
                    )
                    pipe.execute()
                    return True
            except WatchError:  # pragma: no cover - requires concurrent Redis
                continue
            except RedisError as exc:  # pragma: no cover
                raise RuntimeStateUnavailableError("Redis job activation failed.") from exc
        raise RuntimeStateUnavailableError(
            "Redis job activation contention exceeded its retry bound."
        )

    def release_job_reservation(self, *, job_id: str, reservation_token: str) -> None:
        key = self._ns(self._job_key(job_id))
        try:
            with self.redis.pipeline() as pipe:
                pipe.watch(key)
                raw = pipe.get(key)
                if not raw:
                    pipe.reset()
                    return
                stored = json.loads(raw)
                if stored.get("status") != "reserving" or stored.get("reservation_token") != reservation_token:
                    pipe.reset()
                    return
                stored["reservation_token"] = None
                stored["reservation_expires_at"] = 0.0
                ttl = max(1, int(pipe.ttl(key)))
                pipe.multi()
                pipe.set(key, json.dumps(stored, ensure_ascii=True), ex=ttl)
                pipe.execute()
        except (RedisError, WatchError) as exc:  # pragma: no cover
            raise RuntimeStateUnavailableError("Redis job reservation release failed.") from exc

    def job_update(self, job_payload: dict[str, Any]) -> None:
        self._write_job(job_payload)

    def job_update_terminal_if_claim_owner(
        self,
        job_payload: dict[str, Any],
        *,
        worker_id: str,
    ) -> bool:
        if job_payload.get("status") not in _TERMINAL_JOB_STATUSES:
            raise ValueError("Claim-owner persistence requires a terminal job status.")
        if job_payload.get("protocol_version") not in {None, JOB_PROTOCOL_VERSION}:
            raise ValueError("Unsupported async job protocol version.")
        job_key = self._ns(self._job_key(job_payload["job_id"]))
        request_key = self._ns(
            self._request_index_key(job_payload["client_id"], job_payload["request_id"])
        )
        binding_key = self._ns(
            self._request_binding_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        tombstone_key = self._ns(self._job_tombstone_key(job_payload["job_id"]))
        terminal_at = _terminal_timestamp_from_job_payload(job_payload)
        tombstone = (
            _build_job_tombstone(job_payload)
            if _job_uses_protocol_v2(job_payload)
            else None
        )
        uses_protocol_v2 = _job_uses_protocol_v2(job_payload)
        for _ in _redis_job_cas_attempts():
            try:
                with self.redis.pipeline() as pipe:
                    pipe.watch(job_key, request_key, binding_key, tombstone_key)
                    raw = pipe.get(job_key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    request_binding = _decode_job_request_binding(pipe.get(binding_key))
                    raw_tombstone = pipe.get(tombstone_key)
                    if not raw:
                        pipe.reset()
                        return False
                    stored = json.loads(raw)
                    if (
                        stored.get("status") != "processing"
                        or stored.get("claimed_by") != worker_id
                        or not _same_bound_job_identity(stored, job_payload)
                        or indexed_job_id not in {None, stored.get("job_id")}
                        or (
                            request_binding is not None
                            and not _same_bound_job_identity(request_binding, stored)
                        )
                        or (
                            uses_protocol_v2
                            and indexed_job_id is None
                            and request_binding is None
                        )
                        or raw_tombstone is not None
                    ):
                        pipe.reset()
                        return False
                    now = time.time()
                    result_expires_at = (
                        _timestamp_from_utc_iso(tombstone["result_expires_at"])
                        if tombstone is not None
                        else terminal_at + _retention_seconds_for_job(job_payload)
                    )
                    request_index_expires_at = (
                        _timestamp_from_utc_iso(tombstone["tombstone_expires_at"])
                        if tombstone is not None
                        else result_expires_at
                    )
                    result_ttl = max(
                        1,
                        math.ceil(result_expires_at - now),
                    )
                    request_index_ttl = max(
                        1,
                        math.ceil(request_index_expires_at - now),
                    )
                    pipe.multi()
                    pipe.set(
                        job_key,
                        json.dumps(job_payload, ensure_ascii=True),
                        ex=result_ttl,
                    )
                    pipe.set(
                        request_key,
                        json.dumps(job_payload["job_id"], ensure_ascii=True),
                        ex=request_index_ttl,
                    )
                    if uses_protocol_v2:
                        pipe.set(
                            binding_key,
                            json.dumps(
                                _build_job_request_binding(
                                    job_payload,
                                    expires_at=request_index_expires_at,
                                ),
                                ensure_ascii=True,
                            ),
                            ex=request_index_ttl,
                        )
                    if tombstone is not None:
                        pipe.set(
                            tombstone_key,
                            json.dumps(tombstone, ensure_ascii=True),
                            ex=request_index_ttl,
                        )
                    pipe.execute()
                    return True
            except WatchError:
                continue
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError(
                    "Redis claim-owner terminal persistence failed."
                ) from exc
        raise RuntimeStateUnavailableError(
            "Redis claim-owner terminal persistence contention exceeded its retry bound."
        )

    def job_get(self, job_id: str) -> dict[str, Any] | None:
        raw = self.get(self._job_key(job_id))
        return raw if isinstance(raw, dict) else None

    def job_get_tombstone(self, job_id: str) -> dict[str, Any] | None:
        raw = self.get(self._job_tombstone_key(job_id))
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
        job_key = self._ns(self._job_key(job_id))
        tombstone_key = self._ns(self._job_tombstone_key(job_id))
        for _ in _redis_job_cas_attempts():
            try:
                # This read discovers the request-scoped keys only. Every
                # delete decision is revalidated after WATCH below.
                hinted_raw = self.redis.get(job_key)
                if not hinted_raw:
                    with self.redis.pipeline() as pipe:
                        pipe.watch(job_key, tombstone_key)
                        latest_raw = pipe.get(job_key)
                        tombstone_raw = pipe.get(tombstone_key)
                        if latest_raw:
                            pipe.reset()
                            continue
                        if tombstone_raw:
                            raise JobProtocolConflictError(
                                "Versioned job identities cannot be explicitly deleted."
                            )
                        pipe.reset()
                        return

                hinted = json.loads(hinted_raw)
                request_key = self._ns(
                    self._request_index_key(
                        str(hinted.get("client_id") or ""),
                        str(hinted.get("request_id") or ""),
                    )
                )
                binding_key = self._ns(
                    self._request_binding_key(
                        str(hinted.get("client_id") or ""),
                        str(hinted.get("request_id") or ""),
                    )
                )
                with self.redis.pipeline() as pipe:
                    pipe.watch(job_key, request_key, binding_key, tombstone_key)
                    latest_raw = pipe.get(job_key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    binding_raw = pipe.get(binding_key)
                    tombstone_raw = pipe.get(tombstone_key)
                    if not latest_raw:
                        if binding_raw or tombstone_raw:
                            raise JobProtocolConflictError(
                                "Versioned job identities cannot be explicitly deleted."
                            )
                        pipe.reset()
                        return
                    latest = json.loads(latest_raw)
                    if latest.get("protocol_version") is not None or binding_raw or tombstone_raw:
                        raise JobProtocolConflictError(
                            "Versioned job identities cannot be explicitly deleted."
                        )
                    if not _same_bound_job_identity(latest, hinted):
                        pipe.reset()
                        continue
                    pipe.multi()
                    pipe.delete(job_key)
                    if indexed_job_id == job_id:
                        pipe.delete(request_key)
                    pipe.execute()
                    return
            except WatchError:
                continue
            except JobProtocolConflictError:
                raise
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError("Redis job deletion failed.") from exc
        raise RuntimeStateUnavailableError(
            "Redis job deletion contention exceeded its retry bound."
        )

    def claim_next_job(self, *, worker_id: str, claim_ttl_seconds: float) -> dict[str, Any] | None:
        for _ in _redis_job_cas_attempts():
            try:
                candidates: list[tuple[str, dict[str, Any]]] = []
                for key in self.redis.scan_iter(match=f"{self._ns('job')}:*"):
                    raw = self.redis.get(key)
                    if not raw:
                        continue
                    payload = json.loads(raw)
                    if _job_is_claimable(payload, now=time.time()):
                        candidates.append((key, payload))
                candidates.sort(key=lambda item: item[1].get("created_at") or "")
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc

            rescan_after_contention = False
            for key, scanned_payload in candidates:
                try:
                    with self.redis.pipeline() as pipe:
                        request_key = self._ns(
                            self._request_index_key(
                                str(scanned_payload["client_id"]),
                                str(scanned_payload["request_id"]),
                            )
                        )
                        tombstone_key = self._ns(
                            self._job_tombstone_key(str(scanned_payload["job_id"]))
                        )
                        pipe.watch(key, request_key, tombstone_key)
                        latest_raw = pipe.get(key)
                        indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                        raw_tombstone = pipe.get(tombstone_key)
                        if not latest_raw:
                            pipe.reset()
                            continue
                        latest = json.loads(latest_raw)
                        claim_now = time.time()
                        # The scan is only a hint. Revalidate both lifecycle and
                        # lease after WATCH so a terminal transition or another
                        # worker's renewed lease can never be overwritten.
                        if (
                            not _job_is_claimable(latest, now=claim_now)
                            or not _same_bound_job_identity(latest, scanned_payload)
                            or indexed_job_id != latest.get("job_id")
                            or raw_tombstone is not None
                        ):
                            pipe.reset()
                            continue
                        latest["status"] = "processing"
                        latest["claimed_by"] = worker_id
                        latest["claim_expires_at"] = (
                            datetime.fromtimestamp(
                                claim_now + claim_ttl_seconds,
                                tz=timezone.utc,
                            )
                            .replace(microsecond=0)
                            .isoformat()
                        )
                        latest["updated_at"] = (
                            datetime.fromtimestamp(claim_now, tz=timezone.utc)
                            .replace(microsecond=0)
                            .isoformat()
                        )
                        if not latest.get("started_at"):
                            latest["started_at"] = latest["updated_at"]
                        ttl = int(self.redis.ttl(key))
                        pipe.multi()
                        pipe.set(key, json.dumps(latest, ensure_ascii=True))
                        if ttl > 0:
                            pipe.expire(key, ttl)
                        pipe.execute()
                        return latest
                except WatchError:
                    # Another writer won after WATCH. Rescan instead of
                    # reporting a backend outage or acting on a stale list.
                    rescan_after_contention = True
                    break
                except RedisError as exc:  # pragma: no cover - requires live Redis
                    raise RuntimeStateUnavailableError("Redis runtime state backend unavailable.") from exc
            if rescan_after_contention:
                continue
            return None
        raise RuntimeStateUnavailableError(
            "Redis job-claim contention exceeded its retry bound."
        )

    def extend_job_claim(self, *, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
        key = self._ns(self._job_key(job_id))
        for _ in _redis_job_cas_attempts():
            try:
                # This first read is only a key-discovery hint. The complete
                # identity is re-read after all three related keys are watched.
                hinted_raw = self.redis.get(key)
                if not hinted_raw:
                    return False
                hinted = json.loads(hinted_raw)
                request_key = self._ns(
                    self._request_index_key(
                        str(hinted["client_id"]),
                        str(hinted["request_id"]),
                    )
                )
                tombstone_key = self._ns(self._job_tombstone_key(job_id))
                with self.redis.pipeline() as pipe:
                    pipe.watch(key, request_key, tombstone_key)
                    raw = pipe.get(key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    tombstone_raw = pipe.get(tombstone_key)
                    if not raw:
                        pipe.reset()
                        return False
                    payload = json.loads(raw)
                    if (
                        not _same_bound_job_identity(payload, hinted)
                        or payload.get("claimed_by") != worker_id
                        or payload.get("status") != "processing"
                        or indexed_job_id != job_id
                        or tombstone_raw is not None
                    ):
                        pipe.reset()
                        return False
                    now = time.time()
                    payload["claim_expires_at"] = (
                        datetime.fromtimestamp(
                            now + claim_ttl_seconds,
                            tz=timezone.utc,
                        )
                        .replace(microsecond=0)
                        .isoformat()
                    )
                    payload["updated_at"] = (
                        datetime.fromtimestamp(now, tz=timezone.utc)
                        .replace(microsecond=0)
                        .isoformat()
                    )
                    ttl = int(pipe.ttl(key))
                    pipe.multi()
                    pipe.set(key, json.dumps(payload, ensure_ascii=True))
                    if ttl > 0:
                        pipe.expire(key, ttl)
                    pipe.execute()
                    return True
            except WatchError:
                continue
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError(
                    "Redis runtime state backend unavailable."
                ) from exc
        raise RuntimeStateUnavailableError(
            "Redis job-claim extension contention exceeded its retry bound."
        )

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
            if self.job_get_tombstone(job_id) is None:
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
        protocol_version = job_payload.get("protocol_version")
        if protocol_version not in {None, JOB_PROTOCOL_VERSION}:
            raise ValueError("Unsupported async job protocol version.")
        terminal = job_payload.get("status") in _TERMINAL_JOB_STATUSES
        job_key = self._ns(self._job_key(job_payload["job_id"]))
        request_key = self._ns(
            self._request_index_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        binding_key = self._ns(
            self._request_binding_key(
                str(job_payload["client_id"]),
                str(job_payload["request_id"]),
            )
        )
        tombstone_key = self._ns(self._job_tombstone_key(job_payload["job_id"]))
        uses_protocol_v2 = _job_uses_protocol_v2(job_payload)
        proposed_tombstone = (
            _build_job_tombstone(job_payload)
            if terminal and _job_uses_protocol_v2(job_payload)
            else None
        )
        for _ in _redis_job_cas_attempts():
            try:
                with self.redis.pipeline() as pipe:
                    pipe.watch(job_key, request_key, binding_key, tombstone_key)
                    existing_raw = pipe.get(job_key)
                    indexed_job_id = _decode_indexed_job_id(pipe.get(request_key))
                    existing_binding = _decode_job_request_binding(
                        pipe.get(binding_key)
                    )
                    existing_tombstone_raw = pipe.get(tombstone_key)
                    existing_payload = json.loads(existing_raw) if existing_raw else None
                    existing_tombstone = (
                        json.loads(existing_tombstone_raw)
                        if existing_tombstone_raw
                        else None
                    )
                    if existing_payload is not None and not _same_bound_job_identity(
                        existing_payload,
                        job_payload,
                    ):
                        pipe.reset()
                        raise RuntimeStateUnavailableError(
                            "Redis job persistence rejected an identity change."
                        )
                    if indexed_job_id not in {None, str(job_payload["job_id"])}:
                        pipe.reset()
                        raise RuntimeStateUnavailableError(
                            "Redis job persistence rejected a request-index conflict."
                        )
                    if existing_binding is not None and not _same_bound_job_identity(
                        existing_binding,
                        job_payload,
                    ):
                        pipe.reset()
                        raise RuntimeStateUnavailableError(
                            "Redis job persistence rejected a request-binding conflict."
                        )
                    if (
                        existing_payload is not None
                        and indexed_job_id is None
                        and (not uses_protocol_v2 or existing_binding is None)
                    ):
                        pipe.reset()
                        raise RuntimeStateUnavailableError(
                            "Redis job persistence requires a committed identity binding."
                        )
                    if existing_payload is None and (
                        indexed_job_id == job_payload["job_id"]
                        or existing_binding is not None
                    ):
                        pipe.reset()
                        raise RuntimeStateUnavailableError(
                            "Redis job persistence found an ambiguous request index."
                        )

                    tombstone = proposed_tombstone
                    if existing_tombstone is not None:
                        if proposed_tombstone is None:
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis job persistence cannot resurrect a terminal identity."
                            )
                        immutable_lifecycle_fields = (
                            "status",
                            "terminal_at",
                            "result_expires_at",
                            "tombstone_expires_at",
                        )
                        if (
                            not _same_bound_job_identity(
                                existing_tombstone,
                                proposed_tombstone,
                            )
                            or any(
                                existing_tombstone.get(field)
                                != proposed_tombstone.get(field)
                                for field in immutable_lifecycle_fields
                            )
                        ):
                            pipe.reset()
                            raise RuntimeStateUnavailableError(
                                "Redis job persistence rejected a tombstone rewrite."
                            )
                        tombstone = existing_tombstone

                    now = time.time()
                    result_expires_at: float | None = None
                    request_index_expires_at = now + 86400.0
                    if terminal:
                        if tombstone is not None:
                            result_expires_at = _timestamp_from_utc_iso(
                                tombstone["result_expires_at"]
                            )
                            request_index_expires_at = _timestamp_from_utc_iso(
                                tombstone["tombstone_expires_at"]
                            )
                        else:
                            result_expires_at = (
                                _terminal_timestamp_from_job_payload(job_payload)
                                + _retention_seconds_for_job(job_payload)
                            )
                            request_index_expires_at = result_expires_at
                    job_ttl = max(
                        1,
                        math.ceil(
                            (result_expires_at or request_index_expires_at) - now
                        ),
                    )
                    request_index_ttl = max(
                        1,
                        math.ceil(request_index_expires_at - now),
                    )

                    # Result, canonical binding, request index, and optional
                    # payload-free v2 tombstone share one watched CAS.
                    pipe.multi()
                    pipe.set(
                        job_key,
                        json.dumps(job_payload, ensure_ascii=True),
                        ex=job_ttl,
                    )
                    pipe.set(
                        request_key,
                        json.dumps(job_payload["job_id"], ensure_ascii=True),
                        ex=request_index_ttl,
                    )
                    if uses_protocol_v2:
                        pipe.set(
                            binding_key,
                            json.dumps(
                                _build_job_request_binding(
                                    job_payload,
                                    expires_at=request_index_expires_at,
                                ),
                                ensure_ascii=True,
                            ),
                            ex=request_index_ttl,
                        )
                    if tombstone is not None:
                        pipe.set(
                            tombstone_key,
                            json.dumps(tombstone, ensure_ascii=True),
                            ex=request_index_ttl,
                        )
                    pipe.execute()
                    return
            except WatchError:
                continue
            except RedisError as exc:  # pragma: no cover - requires live Redis
                raise RuntimeStateUnavailableError("Redis job persistence failed.") from exc
        raise RuntimeStateUnavailableError(
            "Redis job persistence contention exceeded its retry bound."
        )

    def _ns(self, key: str) -> str:
        return f"{RUNTIME_STATE_NAMESPACE}:{key}"

    def _job_key(self, job_id: str) -> str:
        return f"job:{job_id}"

    def _job_tombstone_key(self, job_id: str) -> str:
        return f"job_tombstone:{job_id}"

    def _request_index_key(self, client_id: str, request_id: str) -> str:
        return f"job_request:{client_id}:{request_id}"

    def _request_binding_key(self, client_id: str, request_id: str) -> str:
        return f"job_request_binding:{client_id}:{request_id}"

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
