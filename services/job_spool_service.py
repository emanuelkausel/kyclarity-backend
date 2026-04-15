"""Short-lived job input spool with pluggable backends.

Queued jobs need temporary access to raw uploads after the request returns, but
those bytes must not be persisted in the durable job metadata store. This
module keeps that boundary explicit:

- API requests write short-lived raw inputs into a spool backend
- durable job metadata only stores an opaque spool reference
- workers load and purge the spool on claim/terminal completion

`redis` is the production-ready backend for separated API/worker deployments.
`filesystem` remains the simple local default. `sqlite` is available as a
restart-safe local fallback when a shared filesystem is not desired.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from config.runtime import UploadedFilePayload

try:
    import redis as redis_lib
    from redis.exceptions import RedisError
except Exception:  # pragma: no cover - optional dependency
    redis_lib = None
    RedisError = Exception


class JobSpoolUnavailableError(RuntimeError):
    """Raised when the configured short-lived spool backend is unavailable."""


def _build_payload_document(file_payloads: list[UploadedFilePayload]) -> dict[str, Any]:
    now = time.time()
    return {
        "created_at": now,
        "expires_at": now + _job_spool_ttl_seconds(),
        "files": [
            {
                "filename": payload.filename,
                "content_type": payload.content_type,
                "raw_b64": base64.b64encode(payload.raw).decode("ascii"),
            }
            for payload in file_payloads
        ],
    }


def _decode_payload_document(document: dict[str, Any]) -> list[UploadedFilePayload]:
    payloads: list[UploadedFilePayload] = []
    expires_at = float(document.get("expires_at") or 0.0)
    if expires_at and expires_at < time.time():
        return []
    for item in document.get("files") or []:
        raw_b64 = str(item.get("raw_b64") or "")
        if not raw_b64:
            continue
        payloads.append(
            UploadedFilePayload(
                filename=str(item.get("filename") or ""),
                content_type=str(item.get("content_type") or ""),
                raw=base64.b64decode(raw_b64.encode("ascii")),
            )
        )
    return payloads


class JobSpoolStore(ABC):
    @abstractmethod
    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        raise NotImplementedError

    @abstractmethod
    def load(self, spool_ref: str | None) -> list[UploadedFilePayload]:
        raise NotImplementedError

    @abstractmethod
    def purge(self, spool_ref: str | None) -> None:
        raise NotImplementedError

    @abstractmethod
    def exists(self, spool_ref: str | None) -> bool:
        raise NotImplementedError


class FilesystemJobSpoolStore(JobSpoolStore):
    def __init__(self, root_dir: str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _job_dir(self, key: str) -> Path:
        return self.root_dir / key

    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        key = job_id
        spool_dir = self._job_dir(key)
        spool_dir.mkdir(parents=True, exist_ok=True)
        document = _build_payload_document(file_payloads)
        manifest: list[dict[str, str | float]] = []
        for index, item in enumerate(document["files"]):
            file_name = f"{index:02d}.bin"
            (spool_dir / file_name).write_bytes(base64.b64decode(str(item["raw_b64"]).encode("ascii")))
            manifest.append(
                {
                    "filename": str(item["filename"]),
                    "content_type": str(item["content_type"]),
                    "blob": file_name,
                }
            )
        payload = {
            "created_at": document["created_at"],
            "expires_at": document["expires_at"],
            "files": manifest,
        }
        (spool_dir / "manifest.json").write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
        return f"fs:{key}"

    def load(self, spool_ref: str | None) -> list[UploadedFilePayload]:
        if not spool_ref:
            return []
        if not spool_ref.startswith("fs:"):
            return _load_legacy_filesystem_spool(spool_ref)
        key = spool_ref.split(":", 1)[1]
        spool_dir = self._job_dir(key)
        manifest_path = spool_dir / "manifest.json"
        if not manifest_path.exists():
            return []
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        expires_at = float(document.get("expires_at") or 0.0)
        if expires_at and expires_at < time.time():
            self.purge(spool_ref)
            return []
        payloads: list[UploadedFilePayload] = []
        for item in document.get("files") or []:
            blob_path = spool_dir / str(item.get("blob") or "")
            if not blob_path.exists():
                continue
            payloads.append(
                UploadedFilePayload(
                    filename=str(item.get("filename") or ""),
                    content_type=str(item.get("content_type") or ""),
                    raw=blob_path.read_bytes(),
                )
            )
        return payloads

    def purge(self, spool_ref: str | None) -> None:
        if not spool_ref:
            return
        if not spool_ref.startswith("fs:"):
            _purge_legacy_filesystem_spool(spool_ref)
            return
        key = spool_ref.split(":", 1)[1]
        shutil.rmtree(self._job_dir(key), ignore_errors=True)

    def exists(self, spool_ref: str | None) -> bool:
        if not spool_ref:
            return False
        if not spool_ref.startswith("fs:"):
            return _legacy_filesystem_spool_exists(spool_ref)
        key = spool_ref.split(":", 1)[1]
        spool_dir = self._job_dir(key)
        manifest_path = spool_dir / "manifest.json"
        if not manifest_path.exists():
            return False
        try:
            document = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        expires_at = float(document.get("expires_at") or 0.0)
        if expires_at and expires_at < time.time():
            self.purge(spool_ref)
            return False
        return True


class SQLiteJobSpoolStore(JobSpoolStore):
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(database_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS job_spool (
                spool_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def _purge_expired(self) -> None:
        self._conn.execute("DELETE FROM job_spool WHERE expires_at <= ?", (time.time(),))
        self._conn.commit()

    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        self._purge_expired()
        key = job_id
        document = _build_payload_document(file_payloads)
        self._conn.execute(
            "REPLACE INTO job_spool (spool_key, payload_json, expires_at) VALUES (?, ?, ?)",
            (key, json.dumps(document, ensure_ascii=True), float(document["expires_at"])),
        )
        self._conn.commit()
        return f"sqlite:{key}"

    def load(self, spool_ref: str | None) -> list[UploadedFilePayload]:
        if not spool_ref or not spool_ref.startswith("sqlite:"):
            return []
        self._purge_expired()
        key = spool_ref.split(":", 1)[1]
        row = self._conn.execute("SELECT payload_json FROM job_spool WHERE spool_key = ?", (key,)).fetchone()
        if row is None:
            return []
        return _decode_payload_document(json.loads(str(row["payload_json"])))

    def purge(self, spool_ref: str | None) -> None:
        if not spool_ref or not spool_ref.startswith("sqlite:"):
            return
        key = spool_ref.split(":", 1)[1]
        self._conn.execute("DELETE FROM job_spool WHERE spool_key = ?", (key,))
        self._conn.commit()

    def exists(self, spool_ref: str | None) -> bool:
        if not spool_ref or not spool_ref.startswith("sqlite:"):
            return False
        self._purge_expired()
        key = spool_ref.split(":", 1)[1]
        row = self._conn.execute("SELECT 1 FROM job_spool WHERE spool_key = ?", (key,)).fetchone()
        return row is not None


class RedisJobSpoolStore(JobSpoolStore):
    def __init__(self, redis_url: str, namespace: str) -> None:
        if redis_lib is None:
            raise JobSpoolUnavailableError("Redis dependency is not installed.")
        try:
            self._client = redis_lib.Redis.from_url(redis_url, decode_responses=False)
            self._client.ping()
        except RedisError as exc:  # pragma: no cover - depends on live redis
            raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc
        self._namespace = namespace.rstrip(":")

    def _key(self, spool_key: str) -> str:
        return f"{self._namespace}:{spool_key}"

    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        key = job_id
        document = _build_payload_document(file_payloads)
        try:
            self._client.setex(
                self._key(key),
                int(max(1.0, _job_spool_ttl_seconds())),
                json.dumps(document, ensure_ascii=True).encode("utf-8"),
            )
        except RedisError as exc:  # pragma: no cover
            raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc
        return f"redis:{key}"

    def load(self, spool_ref: str | None) -> list[UploadedFilePayload]:
        if not spool_ref or not spool_ref.startswith("redis:"):
            return []
        key = spool_ref.split(":", 1)[1]
        try:
            payload = self._client.get(self._key(key))
        except RedisError as exc:  # pragma: no cover
            raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc
        if payload is None:
            return []
        return _decode_payload_document(json.loads(payload.decode("utf-8")))

    def purge(self, spool_ref: str | None) -> None:
        if not spool_ref or not spool_ref.startswith("redis:"):
            return
        key = spool_ref.split(":", 1)[1]
        try:
            self._client.delete(self._key(key))
        except RedisError as exc:  # pragma: no cover
            raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc

    def exists(self, spool_ref: str | None) -> bool:
        if not spool_ref or not spool_ref.startswith("redis:"):
            return False
        key = spool_ref.split(":", 1)[1]
        try:
            return bool(self._client.exists(self._key(key)))
        except RedisError as exc:  # pragma: no cover
            raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc


def _load_legacy_filesystem_spool(spool_path: str) -> list[UploadedFilePayload]:
    spool_dir = Path(spool_path)
    manifest_path = spool_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    payloads: list[UploadedFilePayload] = []
    if isinstance(document, list):
        for item in document:
            blob_path = spool_dir / str(item.get("blob") or "")
            if not blob_path.exists():
                continue
            payloads.append(
                UploadedFilePayload(
                    filename=str(item.get("filename") or ""),
                    content_type=str(item.get("content_type") or ""),
                    raw=blob_path.read_bytes(),
                )
            )
        return payloads
    expires_at = float(document.get("expires_at") or 0.0)
    if expires_at and expires_at < time.time():
        _purge_legacy_filesystem_spool(spool_path)
        return []
    for item in document.get("files") or []:
        blob_path = spool_dir / str(item.get("blob") or "")
        if not blob_path.exists():
            continue
        payloads.append(
            UploadedFilePayload(
                filename=str(item.get("filename") or ""),
                content_type=str(item.get("content_type") or ""),
                raw=blob_path.read_bytes(),
            )
        )
    return payloads


def _purge_legacy_filesystem_spool(spool_path: str) -> None:
    spool_dir = Path(spool_path)
    if spool_dir.exists():
        shutil.rmtree(spool_dir, ignore_errors=True)


def _legacy_filesystem_spool_exists(spool_path: str) -> bool:
    spool_dir = Path(spool_path)
    return spool_dir.exists() and (spool_dir / "manifest.json").exists()


_spool_store: JobSpoolStore | None = None


def _build_spool_store() -> JobSpoolStore:
    backend = _job_spool_backend()
    if backend == "auto":
        backend = "redis" if _job_spool_redis_url() else "filesystem"
    if backend == "filesystem":
        return FilesystemJobSpoolStore(_job_spool_dir())
    if backend == "sqlite":
        return SQLiteJobSpoolStore(_job_spool_sqlite_path())
    if backend == "redis":
        return RedisJobSpoolStore(_job_spool_redis_url(), _job_spool_namespace())
    raise JobSpoolUnavailableError(f"Unsupported job spool backend: {backend}")


def _job_spool_backend() -> str:
    return os.getenv("JOB_SPOOL_BACKEND", "auto").strip().lower() or "auto"


def _job_spool_dir() -> str:
    return os.getenv("JOB_SPOOL_DIR", os.path.join(str(os.getcwd()), "tmp", "job_spool")).strip()


def _job_spool_sqlite_path() -> str:
    return os.getenv("JOB_SPOOL_SQLITE_PATH", str(os.path.join(str(os.getcwd()), ".job_spool.sqlite3"))).strip()


def _job_spool_redis_url() -> str:
    return os.getenv("JOB_SPOOL_REDIS_URL", os.getenv("REDIS_URL", "")).strip()


def _job_spool_namespace() -> str:
    env_name = (os.getenv("ENV") or "local").strip().lower() or "local"
    return os.getenv("JOB_SPOOL_NAMESPACE", f"kyclarity:spool:{env_name}").strip()


def _job_spool_ttl_seconds() -> float:
    raw = os.getenv("JOB_SPOOL_TTL_SECONDS")
    if raw is not None:
        return float(raw)
    processing_timeout = float(os.getenv("JOB_PROCESSING_TIMEOUT_SECONDS", "240"))
    return max(processing_timeout + 600.0, 1800.0)


def get_job_spool_store() -> JobSpoolStore:
    global _spool_store
    if _spool_store is None:
        _spool_store = _build_spool_store()
    return _spool_store


def reset_job_spool_store() -> None:
    global _spool_store
    _spool_store = None


def create_job_spool(job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
    return get_job_spool_store().create(job_id, file_payloads)


def load_job_spool(spool_path: str | None) -> list[UploadedFilePayload]:
    return get_job_spool_store().load(spool_path)


def purge_job_spool(spool_path: str | None) -> None:
    get_job_spool_store().purge(spool_path)


def job_spool_exists(spool_path: str | None) -> bool:
    return get_job_spool_store().exists(spool_path)
