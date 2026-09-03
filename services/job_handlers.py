"""HTTP-facing async job handlers.

The underlying job state lives in ``services.job_service``. This module owns
request-bound orchestration so API routes can depend on explicit job handlers
without importing a broader backend facade. Actual job execution is handled by
the background worker after the request returns.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from config.runtime import (
    FORCE_REPROCESS_HEADER,
    JOB_PROCESSING_TIMEOUT_SECONDS,
    JOB_WORKER_MODE,
    REQUEST_ID_HEADER,
    UploadedFilePayload,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
    registry_job_id_ctx,
)
from domain.logging_utils import get_request_id_from_state, log_event, project_public_job_error
from domain.privacy import clear_uploaded_file_payloads
from services.extraction_service import extract_payload_from_uploads
from services.job_service import create_job as persist_new_job
from services.job_service import delete_job
from services.job_service import get_job as load_job
from services.job_service import (
    JOB_STATUS_PROCESSING,
    JOB_STATUS_QUEUED,
    TERMINAL_JOB_STATUSES,
    get_job_by_request,
    job_is_compatible_with_current_runtime,
    serialize_job,
    update_job,
    utc_now_iso,
)
from services.openai_service import UpstreamServiceError
from services.job_spool_service import create_job_spool
from services.job_spool_service import JobSpoolUnavailableError
from services.job_spool_service import purge_job_spool
from services.job_worker import ensure_job_worker_started
from services.runtime_state_store import RuntimeStateUnavailableError
from services.upload_service import read_upload_bytes, validate_upload


def _run_extraction_job_sync(file_payloads: list[UploadedFilePayload]) -> dict[str, Any]:
    """Run async extraction in a dedicated worker thread event loop.

    Embedded job workers share a process with the HTTP app. Running the full
    extraction coroutine on the main loop lets OCR/PDF work starve cheap
    health-check requests. Spinning up a separate loop inside a worker thread
    keeps the web loop responsive while preserving the async extraction stack.
    """

    return asyncio.run(extract_payload_from_uploads(file_payloads))


async def execute_job_extraction(file_payloads: list[UploadedFilePayload]) -> dict[str, Any]:
    """Offload heavy queued extraction away from the web event loop."""

    return await asyncio.to_thread(_run_extraction_job_sync, file_payloads)


def build_job_error_payload(exc: Exception) -> dict[str, Any]:
    """Normalize terminal background-job failures into the public job shape."""

    error_payload: dict[str, Any] = {
        "code": "processing_error",
        "message": "Document processing failed.",
        "request_id": request_id_ctx.get(),
    }
    if isinstance(exc, UpstreamServiceError):
        error_payload.update(
            {
                "code": "upstream_error",
                "message": "Upstream document processing failed.",
                "stage": "entity_extraction",
                "type": exc.error_kind,
                "upstream_service": exc.upstream_service,
                "failure_category": exc.failure_category,
                "retryable": exc.retryable,
            }
        )
    elif isinstance(exc, asyncio.TimeoutError):
        error_payload.update(
            {
                "message": "Document processing timed out.",
                "type": "timeout",
                "failure_category": "timeout",
                "retryable": False,
            }
        )
    elif isinstance(exc, HTTPException):
        error_payload.update(
            {
                "message": (
                    "Document processing timed out."
                    if exc.status_code == 504
                    else "Document processing failed."
                ),
                "type": "upstream_timeout" if exc.status_code == 504 else "http_error",
                "failure_category": "timeout" if exc.status_code == 504 else "unknown_failure",
                "retryable": False,
            }
        )
    else:
        error_payload.update(
            {
                "type": "processing_failure",
                "failure_category": "unknown_failure",
                "retryable": False,
            }
        )
    return project_public_job_error(
        error_payload,
        default_code="processing_error",
        request_id=request_id_ctx.get(),
    )


async def process_extraction_job(job_id: str, file_payloads: list[UploadedFilePayload], request_id: str) -> None:
    """Run one asynchronous extraction job to completion and persist terminal state."""

    request_token = request_id_ctx.set(request_id)
    method_token = request_method_ctx.set("JOB")
    path_token = request_path_ctx.set(f"/jobs/{job_id}")
    registry_job_token = registry_job_id_ctx.set(job_id)
    job = load_job(job_id)
    if job is None:
        clear_uploaded_file_payloads(file_payloads)
        return
    client_token = auth_client_ctx.set(job.client_id)
    try:
        if job.status not in {JOB_STATUS_QUEUED, JOB_STATUS_PROCESSING}:
            clear_uploaded_file_payloads(file_payloads)
            return
        if job.status == JOB_STATUS_QUEUED:
            update_job(job, status=JOB_STATUS_PROCESSING)
        payload = await asyncio.wait_for(
            execute_job_extraction(file_payloads),
            timeout=JOB_PROCESSING_TIMEOUT_SECONDS,
        )
        update_job(job, status="completed", result=payload)
        log_event(logging.INFO, f"Job {job_id} completed", step="job", status="completed")
    except asyncio.TimeoutError:
        error_payload = {
            "code": "processing_error",
            "message": "Document processing timed out.",
            "stage": "pipeline",
            "upstream_service": "pipeline",
            "type": "timeout",
            "failure_category": "timeout",
            "retryable": False,
            "request_id": request_id,
        }
        update_job(job, status="timed_out", last_error=error_payload)
        log_event(logging.ERROR, f"Job {job_id} timed out", step="job", status="failed")
    except Exception as exc:
        error_payload = build_job_error_payload(exc)
        terminal_status = "timed_out" if isinstance(exc, HTTPException) and exc.status_code == 504 else "failed"
        update_job(job, status=terminal_status, last_error=error_payload)
        log_event(
            logging.ERROR,
            f"Job {job_id} failed",
            step="job",
            status="failed",
            error_type=type(exc).__name__,
            # Error text belongs only in the explicitly configured public
            # response projection, never in the structured log record.
            details=None,
            # Exception text can contain document material or provider secrets
            # that generic regex redaction cannot prove safe.
            exc_info=False,
        )
    finally:
        from services.auth_service import release_concurrent_job_slot

        if job.status in TERMINAL_JOB_STATUSES:
            release_concurrent_job_slot(client_id=job.client_id, token=job.concurrency_token)
        clear_uploaded_file_payloads(file_payloads)
        auth_client_ctx.reset(client_token)
        request_id_ctx.reset(request_token)
        request_method_ctx.reset(method_token)
        request_path_ctx.reset(path_token)
        registry_job_id_ctx.reset(registry_job_token)


async def create_job(request: Request, files: list[UploadFile]):
    """Create one queued extraction job for the authenticated client."""

    from services.auth_service import acquire_concurrent_job_slot

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    force_reprocess = (
        str(request.query_params.get("force_reprocess", "")).strip().lower() in {"1", "true", "yes", "on"}
        or str(request.headers.get(FORCE_REPROCESS_HEADER, "")).strip().lower() in {"1", "true", "yes", "on"}
    )
    request_id = get_request_id_from_state(request)
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")
    concurrency_token = acquire_concurrent_job_slot(principal, request=request)
    file_payloads: list[UploadedFilePayload] = []
    spool_path: str | None = None

    try:
        existing_job = get_job_by_request(principal.client_id, request_id)
        if existing_job is not None and not force_reprocess and (
            existing_job.status not in TERMINAL_JOB_STATUSES
            or job_is_compatible_with_current_runtime(existing_job)
        ):
            from services.auth_service import release_concurrent_job_slot

            release_concurrent_job_slot(client_id=principal.client_id, token=concurrency_token)
            return JSONResponse(serialize_job(existing_job), status_code=200)
        if existing_job is not None and existing_job.status in TERMINAL_JOB_STATUSES:
            # The durable job store currently enforces one row per
            # (client_id, request_id). Incompatible completed jobs therefore
            # have to be replaced before a fresh run can be enqueued. We keep
            # the compatibility gate explicit here so a future archival path
            # can swap this delete for a versioned-history strategy.
            delete_job(existing_job.job_id)

        filenames: list[str] = []
        for uploaded_file in files:
            raw = await read_upload_bytes(uploaded_file)
            validate_upload(uploaded_file, raw)
            filename = uploaded_file.filename or ""
            filenames.append(filename)
            file_payloads.append(
                UploadedFilePayload(
                    filename=filename,
                    content_type=(uploaded_file.content_type or "").lower(),
                    raw=raw,
                )
            )

        job_id = str(uuid.uuid4())
        now = utc_now_iso()
        from config.runtime import ExtractionJob

        job = ExtractionJob(
            job_id=job_id,
            client_id=principal.client_id,
            request_id=request_id,
            status="queued",
            created_at=now,
            updated_at=now,
            files=filenames,
            concurrency_token=concurrency_token,
        )
        spool_path = create_job_spool(job_id, file_payloads)
        job.spool_path = spool_path
        persist_new_job(job)
        # Embedded mode is for local/test operation. In external mode the API
        # must stay honest and only queue work for a separate worker process.
        if JOB_WORKER_MODE == "embedded":
            ensure_job_worker_started()
    except (RuntimeStateUnavailableError, JobSpoolUnavailableError) as exc:
        from services.auth_service import release_concurrent_job_slot

        release_concurrent_job_slot(client_id=principal.client_id, token=concurrency_token)
        raise HTTPException(status_code=503, detail="Runtime job backend unavailable.") from exc
    except Exception:
        from services.auth_service import release_concurrent_job_slot

        release_concurrent_job_slot(client_id=principal.client_id, token=concurrency_token)
        purge_job_spool(spool_path)
        clear_uploaded_file_payloads(file_payloads)
        raise
    log_event(
        logging.INFO,
        "Extraction job accepted",
        step="job",
        status="accepted",
        request=request,
        client_id=principal.client_id,
        details={"job_id": job_id, "file_count": len(files)},
    )
    clear_uploaded_file_payloads(file_payloads)
    return JSONResponse(serialize_job(job), status_code=202, headers={REQUEST_ID_HEADER: request_id})


async def get_job(request: Request, job_id: str):
    """Return one in-memory extraction job if the caller owns it."""

    from services.auth_service import AUTH_SCOPE_ADMIN_OPS
    from services.job_service import purge_expired_jobs

    try:
        purge_expired_jobs()
        job = load_job(job_id)
    except RuntimeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")
    if principal.client_id != job.client_id and AUTH_SCOPE_ADMIN_OPS not in principal.scopes:
        log_event(
            logging.WARNING,
            "Job access forbidden",
            step="authz",
            status="failed",
            request=request,
            client_id=principal.client_id,
            response_status=403,
            details={"job_id": job_id},
        )
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another client's job.")
    return JSONResponse(serialize_job(job), headers={REQUEST_ID_HEADER: job.request_id})
