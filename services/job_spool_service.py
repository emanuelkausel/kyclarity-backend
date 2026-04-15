"""Short-lived local spool for asynchronous job inputs.

The durable runtime store intentionally persists only metadata. To make queued
jobs restart-safe without keeping raw documents in Redis/SQLite, uploads are
spooled to local disk for the shortest practical window and deleted on
completion or terminal failure.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from config.runtime import JOB_SPOOL_DIR, UploadedFilePayload


def _job_spool_root() -> Path:
    root = Path(JOB_SPOOL_DIR)
    root.mkdir(parents=True, exist_ok=True)
    return root


def create_job_spool(job_id: str, file_payloads: list[UploadedFilePayload]) -> str:
    spool_dir = _job_spool_root() / job_id
    spool_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    for index, payload in enumerate(file_payloads):
        file_name = f"{index:02d}.bin"
        spool_file = spool_dir / file_name
        spool_file.write_bytes(payload.raw)
        manifest.append(
            {
                "filename": payload.filename,
                "content_type": payload.content_type,
                "blob": file_name,
            }
        )
    (spool_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True), encoding="utf-8")
    return str(spool_dir)


def load_job_spool(spool_path: str | None) -> list[UploadedFilePayload]:
    if not spool_path:
        return []
    spool_dir = Path(spool_path)
    manifest_path = spool_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payloads: list[UploadedFilePayload] = []
    for item in manifest:
        blob_name = item.get("blob")
        if not blob_name:
            continue
        blob_path = spool_dir / str(blob_name)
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


def purge_job_spool(spool_path: str | None) -> None:
    if not spool_path:
        return
    spool_dir = Path(spool_path)
    if spool_dir.exists():
        shutil.rmtree(spool_dir, ignore_errors=True)


def job_spool_exists(spool_path: str | None) -> bool:
    if not spool_path:
        return False
    spool_dir = Path(spool_path)
    return spool_dir.exists() and (spool_dir / "manifest.json").exists()
