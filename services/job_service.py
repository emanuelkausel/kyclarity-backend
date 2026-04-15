"""Durable async job state and retention helpers."""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Iterator

from config.runtime import (
    ExtractionJob,
    RETENTION_INCLUDE_EVIDENCE_TEXT,
    RETENTION_INCLUDE_LEGACY_IDS,
    RETENTION_INCLUDE_SOURCE_FILE,
)
from services.runtime_state_store import get_runtime_state_store

JOB_STATUS_QUEUED = "queued"
JOB_STATUS_PROCESSING = "processing"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_FAILED = "failed"
JOB_STATUS_TIMED_OUT = "timed_out"
JOB_STATUS_INTERRUPTED = "interrupted"

TERMINAL_JOB_STATUSES = {
    JOB_STATUS_COMPLETED,
    JOB_STATUS_FAILED,
    JOB_STATUS_TIMED_OUT,
    JOB_STATUS_INTERRUPTED,
}
ACTIVE_JOB_STATUSES = {
    JOB_STATUS_QUEUED,
    JOB_STATUS_PROCESSING,
}
ALLOWED_JOB_TRANSITIONS = {
    JOB_STATUS_QUEUED: {
        JOB_STATUS_PROCESSING,
        JOB_STATUS_COMPLETED,
        JOB_STATUS_FAILED,
        JOB_STATUS_TIMED_OUT,
        JOB_STATUS_INTERRUPTED,
    },
    JOB_STATUS_PROCESSING: {JOB_STATUS_COMPLETED, JOB_STATUS_FAILED, JOB_STATUS_TIMED_OUT, JOB_STATUS_INTERRUPTED},
    JOB_STATUS_COMPLETED: set(),
    JOB_STATUS_FAILED: set(),
    JOB_STATUS_TIMED_OUT: set(),
    JOB_STATUS_INTERRUPTED: set(),
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def purge_expired_jobs() -> None:
    get_runtime_state_store().purge_expired()


def _list_known_clients() -> list[str]:
    store = get_runtime_state_store()
    keys = store.get("__job_clients__") or []
    return list(keys)


def list_jobs_by_client(client_id: str, *, statuses: set[str] | None = None) -> list[ExtractionJob]:
    return [job_from_payload(row) for row in get_runtime_state_store().job_list_by_client(client_id, statuses=statuses)]


def iter_active_jobs() -> Iterator[ExtractionJob]:
    for client_id in _list_known_clients():
        yield from list_jobs_by_client(client_id, statuses=ACTIVE_JOB_STATUSES)


def validate_job_transition(current_status: str, next_status: str) -> None:
    if current_status == next_status:
        return
    allowed = ALLOWED_JOB_TRANSITIONS.get(current_status, set())
    if next_status not in allowed:
        raise ValueError(f"Invalid job state transition: {current_status} -> {next_status}")


def reconcile_incomplete_jobs() -> int:
    """Mark active jobs as interrupted on startup.

    The backend intentionally does not persist raw uploads or full extraction
    context, so restart-safe behavior must be explicit: unfinished jobs are
    failed honestly instead of being left in a stale running state.
    """

    reconciled = 0
    for job in list(iter_active_jobs()):
        if job.status not in ACTIVE_JOB_STATUSES:
            continue
        update_job(
            job,
            status=JOB_STATUS_INTERRUPTED,
            last_error={
                "code": "processing_interrupted",
                "message": "Processing was interrupted before completion.",
                "stage": "pipeline",
                "type": "interrupted",
                "details": "The worker stopped before the job completed; resubmit the request if a fresh result is required.",
                "failure_category": "runtime_interruption",
                "retryable": True,
            },
        )
        if job.concurrency_token:
            from services.auth_service import release_concurrent_job_slot

            release_concurrent_job_slot(client_id=job.client_id, token=job.concurrency_token)
        reconciled += 1
    return reconciled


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
        "failure_category": error_payload.get("failure_category"),
        "retryable": error_payload.get("retryable"),
    }


def minimize_payload_for_retention(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip optional sensitive fields from stored job payloads by default."""

    if not payload:
        return payload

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
        payload["last_error"] = sanitized_error
    return payload


def job_from_payload(payload: dict[str, Any]) -> ExtractionJob:
    return ExtractionJob(
        job_id=str(payload["job_id"]),
        client_id=str(payload["client_id"]),
        request_id=str(payload["request_id"]),
        status=str(payload["status"]),
        created_at=str(payload["created_at"]),
        updated_at=str(payload["updated_at"]),
        files=list(payload.get("files") or []),
        started_at=payload.get("started_at"),
        completed_at=payload.get("completed_at"),
        failed_at=payload.get("failed_at"),
        retry_count=int(payload.get("retry_count") or 0),
        result=payload.get("result"),
        last_error=payload.get("last_error"),
        concurrency_token=payload.get("concurrency_token"),
    )


def _remember_job_client(client_id: str) -> None:
    store = get_runtime_state_store()
    known_clients = list(store.get("__job_clients__") or [])
    if client_id in known_clients:
        return
    known_clients.append(client_id)
    store.set_with_ttl("__job_clients__", known_clients, 365 * 24 * 3600)


def persist_job(job: ExtractionJob) -> ExtractionJob:
    _remember_job_client(job.client_id)
    get_runtime_state_store().job_update(asdict(job))
    return job


def get_job(job_id: str) -> ExtractionJob | None:
    payload = get_runtime_state_store().job_get(job_id)
    return job_from_payload(payload) if payload else None


def get_job_by_request(client_id: str, request_id: str) -> ExtractionJob | None:
    payload = get_runtime_state_store().job_get_by_request_id(client_id, request_id)
    return job_from_payload(payload) if payload else None


def create_job(job: ExtractionJob) -> ExtractionJob:
    _remember_job_client(job.client_id)
    get_runtime_state_store().job_create(asdict(job))
    return job


def delete_job(job_id: str) -> None:
    get_runtime_state_store().job_delete(job_id)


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
        validate_job_transition(job.status, status)
        job.status = status
    job.updated_at = now_iso
    if result is not None:
        job.result = minimize_payload_for_retention(result)
    effective_error = error if error is not None else last_error
    if effective_error is not None:
        job.last_error = sanitized_job_error_payload(effective_error)
    if retry_count is not None:
        job.retry_count = retry_count
    if job.status == JOB_STATUS_PROCESSING and job.started_at is None:
        job.started_at = now_iso
    if job.status == JOB_STATUS_COMPLETED:
        job.completed_at = now_iso
    elif job.status in {JOB_STATUS_FAILED, JOB_STATUS_TIMED_OUT, JOB_STATUS_INTERRUPTED}:
        job.failed_at = now_iso
    return persist_job(job)


class _JobStateView(MutableMapping[str, ExtractionJob]):
    """Compatibility view for older tests and tooling that still patch mappings."""

    def __getitem__(self, key: str) -> ExtractionJob:
        job = get_job(key)
        if job is None:
            raise KeyError(key)
        return job

    def __setitem__(self, key: str, value: ExtractionJob) -> None:
        if key != value.job_id:
            value.job_id = key
        create_job(value)

    def __delitem__(self, key: str) -> None:
        if get_job(key) is None:
            raise KeyError(key)
        delete_job(key)

    def __iter__(self) -> Iterator[str]:
        for job in self.values():
            yield job.job_id

    def __len__(self) -> int:
        return len(list(self.values()))

    def get(self, key: str, default: ExtractionJob | None = None) -> ExtractionJob | None:
        return get_job(key) or default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and get_job(key) is not None

    def pop(self, key: str, default: ExtractionJob | None = None) -> ExtractionJob | None:
        job = get_job(key)
        if job is None:
            return default
        delete_job(key)
        return job

    def clear(self) -> None:
        get_runtime_state_store().clear_all()

    def values(self):
        rows = []
        for client_id in self._list_known_clients():
            rows.extend(get_runtime_state_store().job_list_by_client(client_id))
        return [job_from_payload(row) for row in rows]

    def items(self):
        return [(job.job_id, job) for job in self.values()]

    def _list_known_clients(self) -> list[str]:
        return _list_known_clients()


class _RequestIdIndexView(MutableMapping[tuple[str, str], str]):
    def __getitem__(self, key: tuple[str, str]) -> str:
        client_id, request_id = key
        job_id = get_runtime_state_store().get_request_job_index(client_id, request_id)
        if job_id is None:
            raise KeyError(key)
        return job_id

    def __setitem__(self, key: tuple[str, str], value: str) -> None:
        client_id, request_id = key
        get_runtime_state_store().set_request_job_index(client_id, request_id, value)

    def __delitem__(self, key: tuple[str, str]) -> None:
        client_id, request_id = key
        get_runtime_state_store().delete_request_job_index(client_id, request_id)

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(())

    def __len__(self) -> int:
        return 0

    def get(self, key: tuple[str, str], default: str | None = None) -> str | None:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        client_id, request_id = key
        return get_runtime_state_store().get_request_job_index(str(client_id), str(request_id)) is not None

    def clear(self) -> None:
        # Job deletion clears the index; this keeps old tests deterministic.
        get_runtime_state_store().clear_all()


extraction_jobs: MutableMapping[str, ExtractionJob] = _JobStateView()
request_id_job_index: MutableMapping[tuple[str, str], str] = _RequestIdIndexView()
