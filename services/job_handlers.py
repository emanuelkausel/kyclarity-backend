"""HTTP-facing async job handlers.

The underlying job state lives in ``services.job_service``. This module owns
request-bound orchestration so API routes can depend on explicit job handlers
without importing a broader backend facade. Actual job execution is handled by
the background worker after the request returns.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from typing import Any

from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from config.runtime import (
    FORCE_REPROCESS_HEADER,
    JOB_ID_HEADER,
    JOB_PROTOCOL_VERSION,
    JOB_RESERVATION_LEASE_SECONDS,
    JOB_WORKER_MODE,
    MAX_JOB_UPLOAD_FILES,
    MAX_JOB_UPLOAD_TOTAL_BYTES,
    MAX_UPLOAD_SIZE_BYTES,
    REQUEST_ID_HEADER,
    UPLOAD_INTENT_DIGEST_HEADER,
    UploadedFilePayload,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
    registry_job_id_ctx,
)
from domain.logging_utils import get_request_id_from_state, log_event
from domain.privacy import clear_uploaded_file_payloads
from services.job_execution import build_job_error_payload, execute_job_extraction
from services.job_service import activate_job_reservation
from services.job_service import create_job as persist_new_job
from services.job_service import delete_job
from services.job_service import get_job as load_job
from services.job_service import (
    JOB_STATUS_PROCESSING,
    JOB_STATUS_QUEUED,
    JOB_STATUS_RESERVING,
    TERMINAL_JOB_STATUSES,
    get_job_by_request,
    get_job_tombstone,
    job_is_compatible_with_current_runtime,
    job_from_payload,
    release_job_reservation,
    reserve_job,
    serialize_job,
    update_job,
    utc_now_iso,
)
from services.job_spool_service import create_job_spool
from services.job_spool_service import JobSpoolUnavailableError
from services.job_spool_service import purge_job_spool
from services.job_worker import ensure_job_worker_started
from services.runtime_state_store import (
    JobProtocolConflictError,
    RuntimeStateUnavailableError,
)
from services.upload_service import read_upload_bytes, validate_upload


_CALLER_JOB_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z"
)
_INTENT_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_TERMINAL_TOMBSTONE_STATUSES = {"completed", "failed", "timed_out", "interrupted"}


async def _close_upload_files(files: list[UploadFile]) -> None:
    """Best-effort close parsed multipart resources on every early exit."""

    for uploaded_file in files:
        try:
            await uploaded_file.close()
        except Exception:
            pass


def _safe_protocol_error(
    code: str,
    message: str,
    request_id: str,
    *,
    retryable: bool | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id,
    }
    if retryable is not None:
        error["retryable"] = retryable
    return {"error": error}


def _tombstone_response(tombstone: dict[str, Any], request_id: str) -> JSONResponse:
    """Expose terminal identity without re-exposing expired result material."""

    from api.response_schemas import JobResultExpiredResponse

    status = str(tombstone.get("status") or "")
    original_request_id = str(tombstone.get("request_id") or "")
    if (
        status not in _TERMINAL_TOMBSTONE_STATUSES
        or tombstone.get("protocol_version") != JOB_PROTOCOL_VERSION
        or not original_request_id
    ):
        # A corrupt state record must never be projected as an invented
        # terminal outcome. Keep the error transient and payload-free.
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.")
    try:
        payload = JobResultExpiredResponse.model_validate(
            {
                "job_id": str(tombstone.get("job_id") or ""),
                "request_id": original_request_id,
                "status": status,
                "terminal_at": tombstone.get("terminal_at"),
                "result_expires_at": tombstone.get("result_expires_at"),
                "tombstone_expires_at": tombstone.get("tombstone_expires_at"),
                "protocol_version": tombstone.get("protocol_version"),
                "error": {
                    "code": "job_result_expired",
                    "message": "The job result is no longer available.",
                    "request_id": original_request_id,
                    "retryable": False,
                },
            }
        ).model_dump(mode="json", exclude_none=True)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
    return JSONResponse(
        payload,
        status_code=410,
        headers={REQUEST_ID_HEADER: request_id},
    )


def _compute_upload_intent_digest(file_payloads: list[UploadedFilePayload]) -> str:
    """Recompute the browser/Edge v1 ordered manifest without retaining it."""

    manifest = [
        {
            "index": index,
            "name": payload.filename,
            "size": len(payload.raw),
            "type": payload.content_type,
            "sha256": hashlib.sha256(payload.raw).hexdigest(),
        }
        for index, payload in enumerate(file_payloads)
    ]
    canonical = json.dumps(
        {"version": 1, "files": manifest},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


async def _materialize_validated_job_uploads(
    request: Request,
    files: list[UploadFile],
) -> tuple[list[str], list[UploadedFilePayload]]:
    """Read one bounded, validated upload set for both new jobs and replays."""

    filenames: list[str] = []
    file_payloads: list[UploadedFilePayload] = []
    total_bytes = 0
    deadline_at = getattr(request.state, "job_upload_deadline_monotonic", None)
    try:
        if len(files) > MAX_JOB_UPLOAD_FILES:
            raise HTTPException(status_code=413, detail="Too many files were uploaded for one job.")
        for uploaded_file in files:
            remaining_bytes = MAX_JOB_UPLOAD_TOTAL_BYTES - total_bytes
            try:
                raw = await read_upload_bytes(
                    uploaded_file,
                    max_bytes=min(MAX_UPLOAD_SIZE_BYTES, max(0, remaining_bytes)),
                    deadline_at=deadline_at,
                )
            except HTTPException as exc:
                if exc.status_code == 413 and remaining_bytes < MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Combined job uploads exceed the maximum allowed size.",
                    ) from exc
                raise
            total_bytes += len(raw)
            if total_bytes > MAX_JOB_UPLOAD_TOTAL_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Combined job uploads exceed the maximum allowed size.",
                )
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
    except Exception:
        clear_uploaded_file_payloads(file_payloads)
        raise
    finally:
        # Starlette normally closes parsed files at request teardown, but doing
        # so here bounds descriptor/tempfile lifetimes on every early return.
        await _close_upload_files(files)
    return filenames, file_payloads


async def process_extraction_job(job_id: str, file_payloads: list[UploadedFilePayload], request_id: str) -> None:
    """Run one asynchronous extraction job to completion and persist terminal state."""

    request_token = request_id_ctx.set(request_id)
    method_token = request_method_ctx.set("JOB")
    path_token = request_path_ctx.set("/jobs/{job_id}")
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
        payload = await execute_job_extraction(file_payloads)
        update_job(job, status="completed", result=payload)
        log_event(logging.INFO, "Job completed", step="job", status="completed")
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
        log_event(logging.ERROR, "Job timed out", step="job", status="failed")
    except Exception as exc:
        error_payload = build_job_error_payload(exc)
        terminal_status = (
            "timed_out"
            if getattr(exc, "is_timeout", False)
            or isinstance(exc, HTTPException) and exc.status_code == 504
            else "failed"
        )
        update_job(job, status=terminal_status, last_error=error_payload)
        log_event(
            logging.ERROR,
            "Job failed",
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
    """Create a server-assigned job under the original unversioned contract."""

    from config.runtime import ExtractionJob
    from services.auth_service import acquire_concurrent_job_slot, release_concurrent_job_slot

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    request_id = get_request_id_from_state(request)
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        await _close_upload_files(files)
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")

    filenames, file_payloads = await _materialize_validated_job_uploads(request, files)
    concurrency_token: str | None = None
    spool_path: str | None = None
    force_reprocess = (
        str(request.query_params.get("force_reprocess", "")).strip().lower()
        in {"1", "true", "yes", "on"}
        or str(request.headers.get(FORCE_REPROCESS_HEADER, "")).strip().lower()
        in {"1", "true", "yes", "on"}
    )
    try:
        concurrency_token = acquire_concurrent_job_slot(principal, request=request)
        existing_job = get_job_by_request(principal.client_id, request_id)
        if (
            existing_job is not None
            and existing_job.protocol_version is not None
        ):
            # The two API generations share a request lookup for compatibility,
            # but legacy replay/refresh must never project or mutate v2 state.
            raise JobProtocolConflictError(
                "Legacy job requests cannot reuse protocol-v2 identities."
            )
        if existing_job is not None and not force_reprocess and (
            existing_job.status not in TERMINAL_JOB_STATUSES
            or job_is_compatible_with_current_runtime(existing_job)
        ):
            release_concurrent_job_slot(
                client_id=principal.client_id,
                token=concurrency_token,
            )
            concurrency_token = None
            return JSONResponse(serialize_job(existing_job), status_code=200)
        if existing_job is not None and existing_job.status in TERMINAL_JOB_STATUSES:
            # This is the established legacy refresh behavior. The immutable
            # caller-owned identity rules intentionally apply only to v2.
            delete_job(existing_job.job_id)

        job_id = str(uuid.uuid4())
        now = utc_now_iso()
        job = ExtractionJob(
            job_id=job_id,
            client_id=principal.client_id,
            request_id=request_id,
            status=JOB_STATUS_QUEUED,
            created_at=now,
            updated_at=now,
            files=filenames,
            concurrency_token=concurrency_token,
        )
        spool_path = create_job_spool(job_id, file_payloads)
        job.spool_path = spool_path
        persist_new_job(job)
        if JOB_WORKER_MODE == "embedded":
            ensure_job_worker_started()
    except JobProtocolConflictError:
        release_concurrent_job_slot(
            client_id=principal.client_id,
            token=concurrency_token,
        )
        concurrency_token = None
        return JSONResponse(
            _safe_protocol_error(
                "idempotency_conflict",
                "The request identity is already bound to an incompatible job protocol.",
                request_id,
                retryable=False,
            ),
            status_code=409,
            headers={REQUEST_ID_HEADER: request_id},
        )
    except (RuntimeStateUnavailableError, JobSpoolUnavailableError) as exc:
        release_concurrent_job_slot(
            client_id=principal.client_id,
            token=concurrency_token,
        )
        try:
            purge_job_spool(spool_path)
        except JobSpoolUnavailableError:
            pass
        raise HTTPException(status_code=503, detail="Runtime job backend unavailable.") from exc
    except Exception:
        release_concurrent_job_slot(
            client_id=principal.client_id,
            token=concurrency_token,
        )
        try:
            purge_job_spool(spool_path)
        except JobSpoolUnavailableError:
            pass
        raise
    finally:
        clear_uploaded_file_payloads(file_payloads)

    log_event(
        logging.INFO,
        "Extraction job accepted",
        step="job",
        status="accepted",
        request=request,
        details={"file_count": len(files)},
    )
    return JSONResponse(
        serialize_job(job),
        status_code=202,
        headers={REQUEST_ID_HEADER: request_id},
    )


async def create_job_v2(
    request: Request,
    files: list[UploadFile],
    *,
    job_id: str | None = None,
    intent_digest: str | None = None,
):
    """Create or replay one caller-owned job under the fixed v2 contract."""

    from config.runtime import ExtractionJob
    from services.auth_service import acquire_concurrent_job_slot, release_concurrent_job_slot

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    request_id = get_request_id_from_state(request)
    job_id = str(job_id or request.headers.get(JOB_ID_HEADER) or "")
    intent_digest = str(intent_digest or request.headers.get(UPLOAD_INTENT_DIGEST_HEADER) or "")
    if not _CALLER_JOB_ID.fullmatch(job_id) or not _INTENT_DIGEST.fullmatch(intent_digest):
        await _close_upload_files(files)
        return JSONResponse(
            _safe_protocol_error(
                "invalid_job_identity",
                "A canonical job UUID and upload intent digest are required.",
                request_id,
            ),
            status_code=400,
            headers={REQUEST_ID_HEADER: request_id},
        )
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        await _close_upload_files(files)
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")

    filenames, file_payloads = await _materialize_validated_job_uploads(request, files)
    if _compute_upload_intent_digest(file_payloads) != intent_digest:
        clear_uploaded_file_payloads(file_payloads)
        return JSONResponse(
            _safe_protocol_error(
                "idempotency_conflict",
                "The uploaded files do not match the declared upload intent.",
                request_id,
            ),
            status_code=409,
            headers={REQUEST_ID_HEADER: request_id},
        )

    now = utc_now_iso()
    candidate = ExtractionJob(
        job_id=job_id,
        client_id=principal.client_id,
        request_id=request_id,
        status="reserving",
        created_at=now,
        updated_at=now,
        files=[],
        intent_digest=intent_digest,
        protocol_version=JOB_PROTOCOL_VERSION,
    )
    try:
        reservation = reserve_job(candidate, lease_seconds=JOB_RESERVATION_LEASE_SECONDS)
    except RuntimeStateUnavailableError as exc:
        clear_uploaded_file_payloads(file_payloads)
        raise HTTPException(status_code=503, detail="Runtime job backend unavailable.") from exc
    except Exception:
        clear_uploaded_file_payloads(file_payloads)
        raise

    if reservation.outcome == "conflict":
        clear_uploaded_file_payloads(file_payloads)
        return JSONResponse(
            _safe_protocol_error(
                "idempotency_conflict",
                "The job identity is already bound to a different upload intent.",
                request_id,
            ),
            status_code=409,
            headers={REQUEST_ID_HEADER: request_id},
        )
    if reservation.outcome == "expired" and reservation.tombstone is not None:
        clear_uploaded_file_payloads(file_payloads)
        return _tombstone_response(reservation.tombstone, request_id)
    if reservation.outcome == "replay" and reservation.job_payload is not None:
        try:
            existing_job = job_from_payload(reservation.job_payload)
            if existing_job.protocol_version != JOB_PROTOCOL_VERSION:
                raise HTTPException(status_code=503, detail="Runtime job backend unavailable.")
            if JOB_WORKER_MODE == "embedded" and existing_job.status == JOB_STATUS_QUEUED:
                ensure_job_worker_started()
            return JSONResponse(
                serialize_job(existing_job, protocol_version=JOB_PROTOCOL_VERSION),
                status_code=200,
                headers={REQUEST_ID_HEADER: existing_job.request_id},
            )
        finally:
            clear_uploaded_file_payloads(file_payloads)
    if reservation.outcome == "pending":
        clear_uploaded_file_payloads(file_payloads)
        return JSONResponse(
            _safe_protocol_error(
                "job_reservation_in_progress",
                "The same job is currently being accepted.",
                request_id,
                retryable=True,
            ),
            status_code=503,
            headers={REQUEST_ID_HEADER: request_id, "Retry-After": "1"},
        )
    reservation_token = reservation.reservation_token
    if reservation.outcome != "owned" or not reservation_token:
        clear_uploaded_file_payloads(file_payloads)
        raise HTTPException(status_code=503, detail="Runtime job backend unavailable.")

    concurrency_token: str | None = None
    spool_path: str | None = None
    activated = False

    try:
        # Exact replays are resolved above without consuming a concurrency
        # slot, so the capacity control cannot turn an already accepted job
        # into a second job or block its identity lookup.
        concurrency_token = acquire_concurrent_job_slot(principal, request=request)

        # The lease suffix prevents a stale owner from deleting or overwriting
        # a newer owner's spool if an unusually slow upload crosses the lease.
        spool_path = create_job_spool(f"{job_id}.{reservation_token}", file_payloads)
        job = job_from_payload(reservation.job_payload or {})
        job.files = filenames
        job.concurrency_token = concurrency_token
        job.spool_path = spool_path
        job.updated_at = utc_now_iso()
        activated = activate_job_reservation(job, reservation_token=reservation_token)
        if not activated:
            raise RuntimeStateUnavailableError("Job reservation ownership changed before activation.")
        job.status = JOB_STATUS_QUEUED
        job.reservation_token = None
        job.reservation_expires_at = None
        # Embedded mode is for local/test operation. In external mode the API
        # must stay honest and only queue work for a separate worker process.
        if JOB_WORKER_MODE == "embedded":
            ensure_job_worker_started()
    except (RuntimeStateUnavailableError, JobSpoolUnavailableError) as exc:
        raise HTTPException(status_code=503, detail="Runtime job backend unavailable.") from exc
    except Exception:
        raise
    finally:
        if not activated:
            # This also covers controlled validation/digest responses returned
            # from inside the try block.
            release_concurrent_job_slot(client_id=principal.client_id, token=concurrency_token)
            try:
                release_job_reservation(job_id=job_id, reservation_token=reservation_token)
            except RuntimeStateUnavailableError:
                # The bounded lease remains the crash-safe fallback if the
                # state backend becomes unavailable during cleanup.
                pass
            try:
                purge_job_spool(spool_path)
            except JobSpoolUnavailableError:
                # Spool backends enforce their own short retention; cleanup
                # failure must not replace the safe public protocol response.
                pass
        clear_uploaded_file_payloads(file_payloads)
    log_event(
        logging.INFO,
        "Extraction job accepted",
        step="job",
        status="accepted",
        request=request,
        details={"file_count": len(files)},
    )
    return JSONResponse(
        serialize_job(job, protocol_version=JOB_PROTOCOL_VERSION),
        status_code=202,
        headers={REQUEST_ID_HEADER: request_id},
    )


async def get_job(request: Request, job_id: str):
    """Return one legacy job without exposing v2-only state."""

    from services.auth_service import AUTH_SCOPE_ADMIN_OPS
    from services.job_service import purge_expired_jobs

    try:
        purge_expired_jobs()
        job = load_job(job_id)
    except RuntimeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
    if job is None or job.protocol_version is not None:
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
            response_status=403,
        )
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another client's job.")
    return JSONResponse(serialize_job(job), headers={REQUEST_ID_HEADER: job.request_id})


async def get_job_v2(request: Request, job_id: str):
    """Return an owned v2 live job or its immutable terminal tombstone."""

    from services.auth_service import AUTH_SCOPE_ADMIN_OPS
    from services.job_service import purge_expired_jobs

    if not _CALLER_JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    try:
        purge_expired_jobs()
        job = load_job(job_id)
        tombstone = get_job_tombstone(job_id) if job is None else None
    except RuntimeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
    if job is not None and job.protocol_version != JOB_PROTOCOL_VERSION:
        raise HTTPException(status_code=404, detail="Job not found.")
    if tombstone is not None and tombstone.get("protocol_version") != JOB_PROTOCOL_VERSION:
        raise HTTPException(status_code=404, detail="Job not found.")
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")
    owner_client_id = job.client_id if job is not None else str((tombstone or {}).get("client_id") or "")
    if not owner_client_id:
        raise HTTPException(status_code=404, detail="Job not found.")
    if principal.client_id != owner_client_id and AUTH_SCOPE_ADMIN_OPS not in principal.scopes:
        log_event(
            logging.WARNING,
            "Job access forbidden",
            step="authz",
            status="failed",
            request=request,
            response_status=403,
        )
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another client's job.")
    if job is not None and job.status == JOB_STATUS_RESERVING:
        # A reservation is not yet an accepted/dispatchable job. While its
        # owner is active the lookup stays transient; after the lease expires,
        # 404 authorizes the Edge reconciler to repeat the same POST safely.
        if float(job.reservation_expires_at or 0.0) > time.time():
            request_id = get_request_id_from_state(request)
            return JSONResponse(
                _safe_protocol_error(
                    "job_reservation_in_progress",
                    "The same job is currently being accepted.",
                    request_id,
                    retryable=True,
                ),
                status_code=503,
                headers={REQUEST_ID_HEADER: request_id, "Retry-After": "1"},
            )
        raise HTTPException(status_code=404, detail="Job not found.")
    if job is None and tombstone is not None:
        return _tombstone_response(tombstone, get_request_id_from_state(request))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(
        serialize_job(job, protocol_version=JOB_PROTOCOL_VERSION),
        headers={REQUEST_ID_HEADER: job.request_id},
    )
