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
import binascii
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from config.runtime import (
    JOB_PROCESSING_TIMEOUT_SECONDS,
    JOB_SPOOL_EXPIRY_RESERVE_SECONDS,
    JOB_SPOOL_MAX_FILES,
    JOB_SPOOL_MAX_TOTAL_BYTES,
    JOB_SPOOL_READ_CHUNK_BYTES,
    JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS,
    MAX_UPLOAD_SIZE_BYTES,
    REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
    REDIS_SOCKET_TIMEOUT_SECONDS,
    UploadedFilePayload,
)
from domain.privacy import clear_uploaded_file_payloads

try:
    import redis as redis_lib
    from redis.exceptions import RedisError, WatchError
except Exception:  # pragma: no cover - optional dependency
    redis_lib = None
    RedisError = Exception
    WatchError = Exception


class JobSpoolUnavailableError(RuntimeError):
    """Raised when the configured short-lived spool backend is unavailable."""


@dataclass(frozen=True)
class SpoolSweepResult:
    """Non-sensitive counters from one bounded spool cleanup pass."""

    scanned: int = 0
    removed: int = 0
    completed_cycle: bool = True
    deferred: bool = False


_SAFE_SPOOL_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}\Z")
_SPOOL_MANIFEST_MAX_BYTES = 64 * 1024


def _validate_spool_key(value: str) -> str:
    key = str(value or "")
    if not _SAFE_SPOOL_KEY.fullmatch(key):
        raise JobSpoolUnavailableError("Invalid job spool reference.")
    return key


def _build_payload_document(file_payloads: list[UploadedFilePayload]) -> dict[str, Any]:
    if len(file_payloads) > JOB_SPOOL_MAX_FILES:
        raise JobSpoolUnavailableError("Job spool file-count limit exceeded.")
    if any(len(payload.raw) > MAX_UPLOAD_SIZE_BYTES for payload in file_payloads):
        raise JobSpoolUnavailableError("Job spool per-file size limit exceeded.")
    if sum(len(payload.raw) for payload in file_payloads) > JOB_SPOOL_MAX_TOTAL_BYTES:
        raise JobSpoolUnavailableError("Job spool total size limit exceeded.")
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
    manifest_files = document.get("files") or []
    if not isinstance(manifest_files, list) or len(manifest_files) > JOB_SPOOL_MAX_FILES:
        return []
    total_bytes = 0
    for item in manifest_files:
        raw_b64 = str(item.get("raw_b64") or "")
        if not raw_b64:
            continue
        if (len(raw_b64) * 3) // 4 > MAX_UPLOAD_SIZE_BYTES:
            clear_uploaded_file_payloads(payloads)
            return []
        try:
            raw = base64.b64decode(raw_b64.encode("ascii"), validate=True)
        except (UnicodeError, ValueError, binascii.Error):
            clear_uploaded_file_payloads(payloads)
            return []
        total_bytes += len(raw)
        if len(raw) > MAX_UPLOAD_SIZE_BYTES or total_bytes > JOB_SPOOL_MAX_TOTAL_BYTES:
            clear_uploaded_file_payloads(payloads)
            return []
        payloads.append(
            UploadedFilePayload(
                filename=str(item.get("filename") or ""),
                content_type=str(item.get("content_type") or ""),
                raw=raw,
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

    @abstractmethod
    def extend(self, spool_ref: str | None, *, ttl_seconds: float) -> bool:
        """Keep a claimed job's raw spool available through processing/reclaim."""

        raise NotImplementedError

    def sweep_expired(
        self,
        *,
        limit: int,
        now: float | None = None,
        time_budget_seconds: float = JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS,
    ) -> SpoolSweepResult:
        """Remove at most one bounded batch of expired spool records."""

        return SpoolSweepResult()

    def close(self) -> None:
        """Release backend-local handles when a store instance is reset."""

        return None


class FilesystemJobSpoolStore(JobSpoolStore):
    def __init__(self, root_dir: str) -> None:
        configured_root = Path(root_dir)
        if configured_root.is_symlink():
            raise JobSpoolUnavailableError("Filesystem spool root must not be a symlink.")
        configured_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        root_stat = configured_root.lstat()
        if not stat.S_ISDIR(root_stat.st_mode) or stat.S_ISLNK(root_stat.st_mode):
            raise JobSpoolUnavailableError("Filesystem spool root is not a safe directory.")
        self.root_dir = configured_root.resolve(strict=True)
        self._root_identity = (root_stat.st_dev, root_stat.st_ino)
        root_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        self._root_fd: int | None = os.open(self.root_dir, root_flags)
        self._thread_lock = threading.RLock()
        self._sweep_iterator: Any | None = None

    def _assert_safe_root(self) -> None:
        try:
            root_stat = self.root_dir.lstat()
        except OSError as exc:
            raise JobSpoolUnavailableError("Filesystem spool root is unavailable.") from exc
        if (
            not stat.S_ISDIR(root_stat.st_mode)
            or stat.S_ISLNK(root_stat.st_mode)
            or (root_stat.st_dev, root_stat.st_ino) != self._root_identity
        ):
            raise JobSpoolUnavailableError("Filesystem spool root changed unexpectedly.")
        if self._root_fd is None:
            raise JobSpoolUnavailableError("Filesystem spool store is closed.")
        descriptor_stat = os.fstat(self._root_fd)
        if (descriptor_stat.st_dev, descriptor_stat.st_ino) != self._root_identity:
            raise JobSpoolUnavailableError("Filesystem spool root changed unexpectedly.")

    @contextmanager
    def _exclusive_root(self):
        """Serialize expiry check/update/delete across worker processes."""

        with self._thread_lock:
            if self._root_fd is None:
                raise JobSpoolUnavailableError("Filesystem spool store is closed.")
            fcntl.flock(self._root_fd, fcntl.LOCK_EX)
            try:
                self._assert_safe_root()
                yield
            finally:
                fcntl.flock(self._root_fd, fcntl.LOCK_UN)

    def _job_dir(self, key: str) -> Path:
        return self.root_dir / _validate_spool_key(key)

    def _legacy_key(self, spool_path: str) -> str | None:
        candidate = Path(spool_path)
        if not candidate.is_absolute():
            candidate = self.root_dir / candidate
        try:
            if candidate.parent.resolve(strict=True) != self.root_dir:
                return None
        except OSError:
            return None
        try:
            return _validate_spool_key(candidate.name)
        except JobSpoolUnavailableError:
            return None

    def _key_from_reference(self, spool_ref: str) -> str | None:
        if spool_ref.startswith("fs:"):
            try:
                return _validate_spool_key(spool_ref.split(":", 1)[1])
            except JobSpoolUnavailableError:
                return None
        return self._legacy_key(spool_ref)

    def _read_manifest(self, spool_dir: Path) -> dict[str, Any] | list[Any]:
        manifest_path = spool_dir / "manifest.json"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(manifest_path, flags)
        try:
            manifest_stat = os.fstat(descriptor)
            if (
                not stat.S_ISREG(manifest_stat.st_mode)
                or manifest_stat.st_size > _SPOOL_MANIFEST_MAX_BYTES
            ):
                raise ValueError("Invalid job spool manifest.")
            with os.fdopen(descriptor, "rb", closefd=False) as manifest_file:
                raw = manifest_file.read(_SPOOL_MANIFEST_MAX_BYTES + 1)
            if len(raw) > _SPOOL_MANIFEST_MAX_BYTES:
                raise ValueError("Invalid job spool manifest.")
            document = json.loads(raw.decode("utf-8"))
            if not isinstance(document, (dict, list)):
                raise ValueError("Invalid job spool manifest.")
            return document
        finally:
            os.close(descriptor)

    def _write_manifest_atomic(
        self,
        spool_dir: Path,
        document: dict[str, Any],
    ) -> None:
        manifest_bytes = json.dumps(document, ensure_ascii=True).encode("utf-8")
        if len(manifest_bytes) > _SPOOL_MANIFEST_MAX_BYTES:
            raise JobSpoolUnavailableError("Job spool manifest is too large.")
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        directory_fd = os.open(spool_dir, directory_flags)
        temporary_name = f".manifest.json.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            descriptor = os.open(
                temporary_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory_fd,
            )
            try:
                with os.fdopen(descriptor, "wb", closefd=False) as manifest_file:
                    manifest_file.write(manifest_bytes)
            finally:
                os.close(descriptor)
            os.replace(
                temporary_name,
                "manifest.json",
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
        finally:
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            os.close(directory_fd)

    def _safe_remove_name(self, name: str) -> bool:
        """Remove one direct root child without following any symlink target."""

        if not name or Path(name).name != name or name in {".", ".."}:
            return False
        self._assert_safe_root()
        candidate = self.root_dir / name
        try:
            candidate_stat = candidate.lstat()
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(candidate_stat.st_mode) or not stat.S_ISDIR(candidate_stat.st_mode):
            candidate.unlink(missing_ok=True)
            return True
        if not shutil.rmtree.avoids_symlink_attacks:
            raise JobSpoolUnavailableError(
                "Safe recursive spool cleanup is unavailable on this platform."
            )
        shutil.rmtree(candidate)
        return True

    def _load_key(self, key: str) -> list[UploadedFilePayload]:
        self._assert_safe_root()
        spool_dir = self._job_dir(key)
        try:
            directory_stat = spool_dir.lstat()
            if not stat.S_ISDIR(directory_stat.st_mode) or stat.S_ISLNK(directory_stat.st_mode):
                return []
            document = self._read_manifest(spool_dir)
        except (FileNotFoundError, OSError, UnicodeError, ValueError, json.JSONDecodeError):
            return []

        if isinstance(document, dict):
            expires_at = float(document.get("expires_at") or 0.0)
            if expires_at and expires_at <= time.time():
                self._safe_remove_name(key)
                return []
            manifest_files = document.get("files") or []
        else:
            # Legacy manifests were lists and had no enforceable TTL. They are
            # readable only while retained under the configured safe root.
            manifest_files = document
        if not isinstance(manifest_files, list) or len(manifest_files) > JOB_SPOOL_MAX_FILES:
            self._safe_remove_name(key)
            return []

        payloads: list[UploadedFilePayload] = []
        total_bytes = 0
        for item in manifest_files:
            if not isinstance(item, dict):
                continue
            blob_name = str(item.get("blob") or "")
            if not blob_name or Path(blob_name).name != blob_name:
                continue
            blob_path = spool_dir / blob_name
            try:
                blob_stat = blob_path.lstat()
                if not stat.S_ISREG(blob_stat.st_mode) or stat.S_ISLNK(blob_stat.st_mode):
                    continue
                if blob_stat.st_size > MAX_UPLOAD_SIZE_BYTES:
                    raise ValueError("Job spool blob exceeds the per-file limit.")
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(blob_path, flags)
                try:
                    with os.fdopen(descriptor, "rb", closefd=False) as blob_file:
                        chunks: list[bytes] = []
                        file_bytes = 0
                        read_size = min(
                            max(1, JOB_SPOOL_READ_CHUNK_BYTES),
                            64 * 1024,
                            MAX_UPLOAD_SIZE_BYTES + 1,
                        )
                        while True:
                            chunk = blob_file.read(read_size)
                            if not chunk:
                                break
                            file_bytes += len(chunk)
                            total_bytes += len(chunk)
                            if (
                                file_bytes > MAX_UPLOAD_SIZE_BYTES
                                or total_bytes > JOB_SPOOL_MAX_TOTAL_BYTES
                            ):
                                raise ValueError("Job spool blob limits were exceeded.")
                            chunks.append(chunk)
                        raw = b"".join(chunks)
                finally:
                    os.close(descriptor)
            except ValueError:
                clear_uploaded_file_payloads(payloads)
                self._safe_remove_name(key)
                return []
            except OSError:
                continue
            payloads.append(
                UploadedFilePayload(
                    filename=str(item.get("filename") or ""),
                    content_type=str(item.get("content_type") or ""),
                    raw=raw,
                )
            )
        return payloads

    def extend(self, spool_ref: str | None, *, ttl_seconds: float) -> bool:
        if not spool_ref or ttl_seconds <= 0:
            return False
        key = self._key_from_reference(spool_ref)
        if key is None:
            return False
        spool_dir = self._job_dir(key)
        try:
            with self._exclusive_root():
                directory_stat = spool_dir.lstat()
                if not stat.S_ISDIR(directory_stat.st_mode) or stat.S_ISLNK(directory_stat.st_mode):
                    return False
                document = self._read_manifest(spool_dir)
                if not isinstance(document, dict):
                    return False
                current_time = time.time()
                current_expiry = float(document.get("expires_at") or 0.0)
                if current_expiry <= current_time:
                    self._safe_remove_name(key)
                    return False
                document["expires_at"] = max(
                    current_expiry,
                    current_time + ttl_seconds,
                )
                self._write_manifest_atomic(spool_dir, document)
                return True
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
            return False

    def _remove_if_still_expired(self, key: str, *, now: float) -> bool:
        """Revalidate expiry under the same cross-process lock as extension."""

        try:
            with self._exclusive_root():
                spool_dir = self._job_dir(key)
                directory_stat = spool_dir.lstat()
                if not stat.S_ISDIR(directory_stat.st_mode) or stat.S_ISLNK(directory_stat.st_mode):
                    return False
                document = self._read_manifest(spool_dir)
                if not isinstance(document, dict):
                    return False
                expires_at = float(document.get("expires_at") or 0.0)
                if expires_at <= 0 or expires_at > now:
                    return False
                return self._safe_remove_name(key)
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
            return False

    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        self._assert_safe_root()
        key = _validate_spool_key(job_id)
        spool_dir = self._job_dir(key)
        try:
            spool_dir.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise JobSpoolUnavailableError("Job spool reference already exists.") from exc
        document = _build_payload_document(file_payloads)
        manifest: list[dict[str, str | float]] = []
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            directory_fd = os.open(spool_dir, directory_flags)
            try:
                for index, item in enumerate(document["files"]):
                    file_name = f"{index:02d}.bin"
                    descriptor = os.open(
                        file_name,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                        0o600,
                        dir_fd=directory_fd,
                    )
                    try:
                        with os.fdopen(descriptor, "wb", closefd=False) as blob_file:
                            blob_file.write(
                                base64.b64decode(str(item["raw_b64"]).encode("ascii"))
                            )
                    finally:
                        os.close(descriptor)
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
            finally:
                os.close(directory_fd)
            self._write_manifest_atomic(spool_dir, payload)
        except Exception:
            self._safe_remove_name(key)
            raise
        return f"fs:{key}"

    def load(self, spool_ref: str | None) -> list[UploadedFilePayload]:
        if not spool_ref:
            return []
        key = self._key_from_reference(spool_ref)
        return self._load_key(key) if key is not None else []

    def purge(self, spool_ref: str | None) -> None:
        if not spool_ref:
            return
        key = self._key_from_reference(spool_ref)
        if key is not None:
            self._safe_remove_name(key)

    def exists(self, spool_ref: str | None) -> bool:
        if not spool_ref:
            return False
        key = self._key_from_reference(spool_ref)
        if key is None:
            return False
        try:
            spool_dir = self._job_dir(key)
            directory_stat = spool_dir.lstat()
            if not stat.S_ISDIR(directory_stat.st_mode) or stat.S_ISLNK(directory_stat.st_mode):
                return False
            document = self._read_manifest(spool_dir)
        except (FileNotFoundError, OSError, UnicodeError, ValueError, json.JSONDecodeError):
            return False
        if isinstance(document, list):
            return True
        expires_at = float(document.get("expires_at") or 0.0)
        if expires_at and expires_at <= time.time():
            self._safe_remove_name(key)
            return False
        return True

    def sweep_expired(
        self,
        *,
        limit: int,
        now: float | None = None,
        time_budget_seconds: float = JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS,
    ) -> SpoolSweepResult:
        if limit <= 0:
            raise ValueError("Spool sweep limit must be positive.")
        if time_budget_seconds <= 0:
            raise ValueError("Spool sweep time budget must be positive.")
        self._assert_safe_root()
        effective_now = time.time() if now is None else now
        deadline = time.monotonic() + time_budget_seconds
        if self._sweep_iterator is None:
            self._sweep_iterator = os.scandir(self.root_dir)

        scanned = 0
        removed = 0
        completed_cycle = False
        while scanned < limit:
            if time.monotonic() >= deadline:
                break
            try:
                entry = next(self._sweep_iterator)
            except StopIteration:
                self._sweep_iterator.close()
                self._sweep_iterator = None
                completed_cycle = True
                break
            scanned += 1
            try:
                entry_stat = entry.stat(follow_symlinks=False)
                if entry.is_symlink():
                    removed += int(self._safe_remove_name(entry.name))
                    continue
                if not entry.is_dir(follow_symlinks=False):
                    if effective_now - entry_stat.st_mtime >= _job_spool_orphan_grace_seconds():
                        removed += int(self._safe_remove_name(entry.name))
                    continue
                try:
                    document = self._read_manifest(Path(entry.path))
                    if not isinstance(document, dict):
                        raise ValueError("Legacy manifest has no bounded expiry.")
                    expires_at = float(document.get("expires_at") or 0.0)
                    if expires_at <= 0:
                        raise ValueError("Manifest expiry is missing.")
                except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
                    if effective_now - entry_stat.st_mtime >= _job_spool_orphan_grace_seconds():
                        removed += int(self._safe_remove_name(entry.name))
                    continue
                if expires_at <= effective_now:
                    removed += int(
                        self._remove_if_still_expired(
                            entry.name,
                            now=effective_now,
                        )
                    )
            except FileNotFoundError:
                continue
        return SpoolSweepResult(
            scanned=scanned,
            removed=removed,
            completed_cycle=completed_cycle,
            deferred=not completed_cycle,
        )

    def close(self) -> None:
        if self._sweep_iterator is not None:
            self._sweep_iterator.close()
            self._sweep_iterator = None
        if self._root_fd is not None:
            os.close(self._root_fd)
            self._root_fd = None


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
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_job_spool_expires_at ON job_spool(expires_at, spool_key)"
        )
        self._conn.commit()

    def create(self, job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
        self.sweep_expired(limit=_job_spool_sweep_batch_size())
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
        key = spool_ref.split(":", 1)[1]
        row = self._conn.execute(
            "SELECT payload_json, expires_at FROM job_spool WHERE spool_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return []
        if float(row["expires_at"]) <= time.time():
            self.purge(spool_ref)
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
        key = spool_ref.split(":", 1)[1]
        row = self._conn.execute(
            "SELECT expires_at FROM job_spool WHERE spool_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return False
        if float(row["expires_at"]) <= time.time():
            self.purge(spool_ref)
            return False
        return True

    def extend(self, spool_ref: str | None, *, ttl_seconds: float) -> bool:
        if not spool_ref or not spool_ref.startswith("sqlite:") or ttl_seconds <= 0:
            return False
        key = spool_ref.split(":", 1)[1]
        now = time.time()
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT payload_json, expires_at FROM job_spool WHERE spool_key = ?",
                (key,),
            ).fetchone()
            if row is None or float(row["expires_at"]) <= now:
                self._conn.rollback()
                return False
            document = json.loads(str(row["payload_json"]))
            if not isinstance(document, dict):
                self._conn.rollback()
                return False
            expires_at = max(float(row["expires_at"]), now + ttl_seconds)
            document["expires_at"] = expires_at
            self._conn.execute(
                "UPDATE job_spool SET payload_json = ?, expires_at = ? WHERE spool_key = ?",
                (json.dumps(document, ensure_ascii=True), expires_at, key),
            )
            self._conn.commit()
            return True
        except (sqlite3.Error, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._conn.rollback()
            if isinstance(exc, sqlite3.Error):
                raise JobSpoolUnavailableError("SQLite spool backend is unavailable.") from exc
            return False

    def _delete_selected_expired(self, keys: list[str], *, now: float) -> int:
        """Delete selected rows only if expiry is still current at this statement."""

        if not keys:
            return 0
        placeholders = ",".join("?" for _ in keys)
        cursor = self._conn.execute(
            f"DELETE FROM job_spool WHERE expires_at <= ? AND spool_key IN ({placeholders})",
            (now, *keys),
        )
        self._conn.commit()
        return max(0, int(cursor.rowcount))

    def sweep_expired(
        self,
        *,
        limit: int,
        now: float | None = None,
        time_budget_seconds: float = JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS,
    ) -> SpoolSweepResult:
        if limit <= 0:
            raise ValueError("Spool sweep limit must be positive.")
        if time_budget_seconds <= 0:
            raise ValueError("Spool sweep time budget must be positive.")
        deadline = time.monotonic() + time_budget_seconds
        if time.monotonic() >= deadline:
            return SpoolSweepResult(completed_cycle=False, deferred=True)
        effective_now = time.time() if now is None else now
        rows = self._conn.execute(
            "SELECT spool_key FROM job_spool WHERE expires_at <= ? ORDER BY expires_at, spool_key LIMIT ?",
            (effective_now, limit),
        ).fetchall()
        keys = [str(row["spool_key"]) for row in rows]
        removed = self._delete_selected_expired(keys, now=effective_now)
        completed_cycle = len(keys) < limit and time.monotonic() < deadline
        return SpoolSweepResult(
            scanned=len(keys),
            removed=removed,
            completed_cycle=completed_cycle,
            deferred=not completed_cycle,
        )

    def close(self) -> None:
        self._conn.close()


class RedisJobSpoolStore(JobSpoolStore):
    def __init__(self, redis_url: str, namespace: str) -> None:
        if redis_lib is None:
            raise JobSpoolUnavailableError("Redis dependency is not installed.")
        try:
            self._client = redis_lib.Redis.from_url(
                redis_url,
                decode_responses=False,
                socket_connect_timeout=REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS,
                socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS,
                retry_on_timeout=False,
            )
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

    def extend(self, spool_ref: str | None, *, ttl_seconds: float) -> bool:
        if not spool_ref or not spool_ref.startswith("redis:") or ttl_seconds <= 0:
            return False
        key = self._key(spool_ref.split(":", 1)[1])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                with self._client.pipeline() as pipe:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if raw is None:
                        pipe.reset()
                        return False
                    document = json.loads(raw.decode("utf-8"))
                    if not isinstance(document, dict):
                        pipe.reset()
                        return False
                    now = time.time()
                    current_expiry = float(document.get("expires_at") or 0.0)
                    if current_expiry <= now:
                        pipe.reset()
                        return False
                    expires_at = max(current_expiry, now + ttl_seconds)
                    document["expires_at"] = expires_at
                    pipe.multi()
                    pipe.set(
                        key,
                        json.dumps(document, ensure_ascii=True).encode("utf-8"),
                        ex=max(1, math.ceil(expires_at - now)),
                    )
                    pipe.execute()
                    return True
            except WatchError:
                continue
            except (RedisError, TypeError, ValueError, json.JSONDecodeError) as exc:
                if isinstance(exc, RedisError):
                    raise JobSpoolUnavailableError("Redis spool backend is unavailable.") from exc
                return False
        raise JobSpoolUnavailableError("Redis spool retention contention exceeded its deadline.")

    def sweep_expired(
        self,
        *,
        limit: int,
        now: float | None = None,
        time_budget_seconds: float = JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS,
    ) -> SpoolSweepResult:
        if limit <= 0:
            raise ValueError("Spool sweep limit must be positive.")
        if time_budget_seconds <= 0:
            raise ValueError("Spool sweep time budget must be positive.")
        # Redis expiry is native and independent of worker/API traffic.
        return SpoolSweepResult()

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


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
    expiry_reserve = float(
        os.getenv(
            "JOB_SPOOL_EXPIRY_RESERVE_SECONDS",
            str(JOB_SPOOL_EXPIRY_RESERVE_SECONDS),
        )
    )
    return max(processing_timeout + expiry_reserve, 1800.0)


def _job_spool_sweep_batch_size() -> int:
    try:
        value = int(os.getenv("JOB_SPOOL_SWEEP_BATCH_SIZE", "64"))
    except (TypeError, ValueError):
        value = 64
    return max(1, value)


def _job_spool_orphan_grace_seconds() -> float:
    try:
        value = float(os.getenv("JOB_SPOOL_ORPHAN_GRACE_SECONDS", "60"))
    except (TypeError, ValueError):
        value = 60.0
    return max(1.0, value)


def _job_spool_sweep_time_budget_seconds() -> float:
    try:
        value = float(os.getenv("JOB_SPOOL_SWEEP_TIME_BUDGET_SECONDS", "0.25"))
    except (TypeError, ValueError):
        value = 0.25
    return max(0.01, value)


def get_job_spool_store() -> JobSpoolStore:
    global _spool_store
    if _spool_store is None:
        _spool_store = _build_spool_store()
    return _spool_store


def reset_job_spool_store() -> None:
    global _spool_store
    if _spool_store is not None:
        _spool_store.close()
    _spool_store = None


def create_job_spool(job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
    return get_job_spool_store().create(job_id, file_payloads)


def load_job_spool(spool_path: str | None) -> list[UploadedFilePayload]:
    return get_job_spool_store().load(spool_path)


def purge_job_spool(spool_path: str | None) -> None:
    get_job_spool_store().purge(spool_path)


def job_spool_exists(spool_path: str | None) -> bool:
    return get_job_spool_store().exists(spool_path)


def extend_job_spool_retention(
    spool_path: str | None,
    *,
    ttl_seconds: float | None = None,
) -> bool:
    """Protect one freshly claimed spool through processing and reclaim reserve."""

    effective_ttl = (
        JOB_PROCESSING_TIMEOUT_SECONDS + JOB_SPOOL_EXPIRY_RESERVE_SECONDS
        if ttl_seconds is None
        else ttl_seconds
    )
    return get_job_spool_store().extend(
        spool_path,
        ttl_seconds=effective_ttl,
    )


def sweep_expired_job_spools(
    *,
    limit: int | None = None,
    now: float | None = None,
    time_budget_seconds: float | None = None,
) -> SpoolSweepResult:
    """Run one proactive bounded cleanup pass for the configured spool."""

    effective_limit = _job_spool_sweep_batch_size() if limit is None else limit
    effective_budget = (
        _job_spool_sweep_time_budget_seconds()
        if time_budget_seconds is None
        else time_budget_seconds
    )
    return get_job_spool_store().sweep_expired(
        limit=effective_limit,
        now=now,
        time_budget_seconds=effective_budget,
    )
