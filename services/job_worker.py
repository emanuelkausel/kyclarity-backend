"""Background worker loop for queued extraction jobs.

The worker is intentionally small and restart-aware:
- API requests only enqueue short-lived spooled input plus durable metadata.
- A local worker claims queued jobs from the runtime store.
- Tests and compatibility shims may monkeypatch owner modules directly, so this
  module must dereference those modules at runtime instead of capturing stale
  function objects at import time.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from config.runtime import (
    JOB_CLAIM_HEARTBEAT_SECONDS,
    JOB_CLAIM_TTL_SECONDS,
    JOB_PROCESSING_TIMEOUT_SECONDS,
    JOB_WORKER_MODE,
    JOB_WORKER_POLL_SECONDS,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
    registry_job_id_ctx,
)
from domain.logging_utils import log_event
from domain.privacy import clear_uploaded_file_payloads
import services.extraction_service as extraction_service
import services.job_handlers as job_handlers
from services.job_service import (
    JOB_STATUS_COMPLETED,
    JOB_STATUS_FAILED,
    JOB_STATUS_PROCESSING,
    JOB_STATUS_TIMED_OUT,
    claim_next_job,
    extend_job_claim,
    get_job,
    release_job_claim,
    update_job,
)
from services.job_spool_service import load_job_spool, purge_job_spool
_worker_task: asyncio.Task | None = None
_worker_stop: asyncio.Event | None = None
_worker_id: str | None = None


async def _claim_heartbeat(job_id: str, worker_id: str, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        await asyncio.sleep(JOB_CLAIM_HEARTBEAT_SECONDS)
        if stop_event.is_set():
            break
        if not extend_job_claim(job_id=job_id, worker_id=worker_id, claim_ttl_seconds=JOB_CLAIM_TTL_SECONDS):
            break


async def _process_claimed_job(job_id: str, worker_id: str) -> None:
    job = get_job(job_id)
    if job is None:
        return
    file_payloads = load_job_spool(job.spool_path)
    if not file_payloads:
        update_job(
            job,
            status=JOB_STATUS_FAILED,
            last_error={
                "code": "job_spool_missing",
                "message": "Queued job input was no longer available.",
                "stage": "pipeline",
                "type": "spool_missing",
                "details": "The short-lived job spool expired or was removed before processing started.",
                "failure_category": "runtime_interruption",
                "retryable": False,
            },
        )
        release_job_claim(job_id=job_id, worker_id=worker_id)
        return

    request_token = request_id_ctx.set(job.request_id)
    method_token = request_method_ctx.set("JOB")
    path_token = request_path_ctx.set(f"/jobs/{job_id}")
    registry_job_token = registry_job_id_ctx.set(job_id)
    client_token = auth_client_ctx.set(job.client_id)
    heartbeat_stop = asyncio.Event()
    heartbeat_task = asyncio.create_task(_claim_heartbeat(job_id, worker_id, heartbeat_stop))
    try:
        if job.status != JOB_STATUS_PROCESSING:
            update_job(job, status=JOB_STATUS_PROCESSING)
        payload = await asyncio.wait_for(
            job_handlers.execute_job_extraction(file_payloads),
            timeout=JOB_PROCESSING_TIMEOUT_SECONDS,
        )
        update_job(job, status=JOB_STATUS_COMPLETED, result=payload)
        purge_job_spool(job.spool_path)
        log_event(logging.INFO, f"Job {job_id} completed", step="job", status="completed")
    except asyncio.TimeoutError:
        update_job(
            job,
            status=JOB_STATUS_TIMED_OUT,
            last_error={
                "code": "processing_error",
                "message": "Document processing timed out.",
                "stage": "pipeline",
                "upstream_service": "pipeline",
                "type": "timeout",
                "failure_category": "timeout",
                "retryable": False,
                "request_id": job.request_id,
            },
        )
        purge_job_spool(job.spool_path)
        log_event(logging.ERROR, f"Job {job_id} timed out", step="job", status="failed")
    except Exception as exc:
        terminal_status = JOB_STATUS_TIMED_OUT if getattr(exc, "status_code", None) == 504 else JOB_STATUS_FAILED
        update_job(job, status=terminal_status, last_error=job_handlers.build_job_error_payload(exc))
        purge_job_spool(job.spool_path)
        # Worker exceptions may embed provider responses or extracted document
        # material; log the allowlisted type without serializing the traceback.
        log_event(
            logging.ERROR,
            f"Job {job_id} failed",
            step="job",
            status="failed",
            error_type=type(exc).__name__,
            exc_info=False,
        )
    finally:
        from services.auth_service import release_concurrent_job_slot

        heartbeat_stop.set()
        heartbeat_task.cancel()
        release_job_claim(job_id=job_id, worker_id=worker_id)
        release_concurrent_job_slot(client_id=job.client_id, token=job.concurrency_token)
        clear_uploaded_file_payloads(file_payloads)
        auth_client_ctx.reset(client_token)
        request_id_ctx.reset(request_token)
        request_method_ctx.reset(method_token)
        request_path_ctx.reset(path_token)
        registry_job_id_ctx.reset(registry_job_token)


async def _job_worker_loop(worker_id: str, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            job = claim_next_job(worker_id=worker_id, claim_ttl_seconds=JOB_CLAIM_TTL_SECONDS)
            if job is None:
                await asyncio.sleep(JOB_WORKER_POLL_SECONDS)
                continue
            await _process_claimed_job(job.job_id, worker_id)
        except Exception:
            log_event(
                logging.ERROR,
                "Job worker loop failed; sleeping before retry",
                step="job_worker",
                status="failed",
                error_type="worker_loop_error",
                # The loop boundary has no request-local context with which to
                # prove exception contents safe for logging.
                exc_info=False,
            )
            await asyncio.sleep(JOB_WORKER_POLL_SECONDS)


def start_job_worker() -> None:
    global _worker_task, _worker_stop, _worker_id
    if _worker_task is not None and not _worker_task.done():
        return
    _worker_id = f"worker-{uuid.uuid4()}"
    _worker_stop = asyncio.Event()
    _worker_task = asyncio.create_task(_job_worker_loop(_worker_id, _worker_stop))
    log_event(logging.INFO, f"Started job worker {_worker_id}", step="startup", status="ready")


def ensure_job_worker_started() -> None:
    """Start the worker lazily when a request loop exists.

    TestClient users do not always enter the FastAPI lifespan context. Starting
    the worker on first job submission keeps queued jobs progressing without
    reintroducing fragile request-bound execution.
    """

    if JOB_WORKER_MODE != "embedded":
        return
    if _worker_task is not None and not _worker_task.done():
        return
    start_job_worker()


async def stop_job_worker() -> None:
    global _worker_task, _worker_stop, _worker_id
    if _worker_stop is not None:
        _worker_stop.set()
    if _worker_task is not None:
        _worker_task.cancel()
        try:
            await _worker_task
        except asyncio.CancelledError:
            pass
    _worker_task = None
    _worker_stop = None
    _worker_id = None


def reset_job_worker_state() -> None:
    """Clear local worker state between tests or after loop teardown.

    The durable job metadata lives in the runtime store. This helper only
    removes process-local task references so new loops can start a fresh worker
    instead of reusing a dead one from an earlier TestClient/session.
    """

    global _worker_task, _worker_stop, _worker_id
    if _worker_stop is not None:
        try:
            _worker_stop.set()
        except RuntimeError:
            pass
    if _worker_task is not None:
        try:
            loop = _worker_task.get_loop()
        except RuntimeError:
            loop = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(_worker_task.cancel)
            except RuntimeError:
                pass
    _worker_task = None
    _worker_stop = None
    _worker_id = None


async def run_worker_forever() -> None:
    """Run a dedicated external worker until cancelled.

    This is the production-safe mode: the API process only queues jobs, while a
    separate process claims and executes them against the durable runtime store.
    """

    worker_id = f"worker-{uuid.uuid4()}"
    stop_event = asyncio.Event()
    log_event(logging.INFO, f"Started dedicated job worker {worker_id}", step="startup", status="ready")
    try:
        await _job_worker_loop(worker_id, stop_event)
    except asyncio.CancelledError:
        stop_event.set()
        raise


def main() -> None:
    """Entry point for an external job-worker process."""

    try:
        asyncio.run(run_worker_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
