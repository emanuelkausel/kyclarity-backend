"""Short-lived async job state and retention helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from config.runtime import (
    ExtractionJob,
    JOB_RETENTION_COMPLETED_SECONDS,
    JOB_RETENTION_FAILED_SECONDS,
    JOB_RETENTION_TIMED_OUT_SECONDS,
    RETENTION_INCLUDE_EVIDENCE_TEXT,
    RETENTION_INCLUDE_LEGACY_IDS,
    RETENTION_INCLUDE_SOURCE_FILE,
)

extraction_jobs: dict[str, ExtractionJob] = {}
request_id_job_index: dict[tuple[str, str], str] = {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def job_retention_seconds(status: str) -> float:
    if status == "completed":
        return JOB_RETENTION_COMPLETED_SECONDS
    if status == "timed_out":
        return JOB_RETENTION_TIMED_OUT_SECONDS
    return JOB_RETENTION_FAILED_SECONDS


def purge_expired_jobs() -> None:
    now = datetime.now(timezone.utc)
    expired_job_ids: list[str] = []
    for job_id, job in extraction_jobs.items():
        if job.status in {"queued", "processing"}:
            continue
        reference_timestamp = job.updated_at or job.created_at
        try:
            updated_at = datetime.fromisoformat(reference_timestamp)
        except ValueError:
            expired_job_ids.append(job_id)
            continue
        if (now - updated_at).total_seconds() > job_retention_seconds(job.status):
            expired_job_ids.append(job_id)
    for job_id in expired_job_ids:
        job = extraction_jobs.pop(job_id, None)
        if job:
            request_id_job_index.pop((job.client_id, job.request_id), None)


def sanitized_job_error_payload(error_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not error_payload:
        return None
    return {
        "code": error_payload.get("code"),
        "message": error_payload.get("message"),
        "stage": error_payload.get("stage"),
        "type": error_payload.get("type"),
        "details": error_payload.get("details"),
        "upstream_service": error_payload.get("upstream_service"),
        "request_id": error_payload.get("request_id"),
    }


def minimize_payload_for_retention(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip optional sensitive fields from stored job payloads by default."""

    if not payload:
        return payload

    # Job state is a convenience surface for asynchronous polling, not a second
    # document store. Keep only the public response shape and drop optional
    # provenance fields unless operators explicitly opt in.
    def minimize(value: Any) -> Any:
        if isinstance(value, dict):
            minimized: dict[str, Any] = {}
            for key, nested in value.items():
                if key == "identity_result" and isinstance(nested, dict):
                    minimized[key] = {
                        "holders": [
                            {
                                "id": holder.get("id"),
                                "name": holder.get("name"),
                                "canonical_name": holder.get("canonical_name"),
                                "jurisdiction": holder.get("jurisdiction"),
                                "page": holder.get("page"),
                            }
                            for holder in nested.get("holders", [])
                            if isinstance(holder, dict)
                        ],
                        "documents": [
                            {
                                "id": document.get("id"),
                                "name": document.get("name"),
                                "jurisdiction": document.get("jurisdiction"),
                                "page": document.get("page"),
                            }
                            for document in nested.get("documents", [])
                            if isinstance(document, dict)
                        ],
                        "notes": nested.get("notes", []),
                    }
                    continue
                if key == "evidence_text" and not RETENTION_INCLUDE_EVIDENCE_TEXT:
                    minimized[key] = None
                elif key == "source_file" and not RETENTION_INCLUDE_SOURCE_FILE:
                    minimized[key] = None
                elif key in {"legacy_id", "entity_id", "relationship_id"} and not RETENTION_INCLUDE_LEGACY_IDS:
                    minimized[key] = None
                else:
                    minimized[key] = minimize(nested)
            return minimized
        if isinstance(value, list):
            return [minimize(item) for item in value]
        return value

    return minimize(payload)


def serialize_job(job: ExtractionJob) -> dict[str, Any]:
    payload = {
        "job_id": job.job_id,
        "request_id": job.request_id,
        "status": job.status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "files": job.files,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "failed_at": job.failed_at,
        "retry_count": job.retry_count,
    }
    if job.result is not None:
        payload["result"] = job.result
    if job.last_error is not None:
        sanitized_error = sanitized_job_error_payload(job.last_error)
        payload["error"] = sanitized_error
        # Preserve the legacy field name because existing clients and tests still
        # read terminal job failures from `last_error`.
        payload["last_error"] = sanitized_error
    return payload


def update_job(
    job: ExtractionJob,
    *,
    status: str | None = None,
    result: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
    last_error: dict[str, Any] | None = None,
    retry_count: int | None = None,
) -> ExtractionJob:
    now_iso = utc_now_iso()
    if status:
        job.status = status
    job.updated_at = now_iso
    if result is not None:
        job.result = minimize_payload_for_retention(result)
    effective_error = error if error is not None else last_error
    if effective_error is not None:
        job.last_error = sanitized_job_error_payload(effective_error)
    if retry_count is not None:
        job.retry_count = retry_count
    if job.status == "processing" and job.started_at is None:
        job.started_at = now_iso
    if job.status == "completed":
        job.completed_at = now_iso
    elif job.status in {"failed", "timed_out"}:
        job.failed_at = now_iso
    return job
