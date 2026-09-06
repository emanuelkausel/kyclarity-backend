"""Background worker loop for queued extraction jobs.

The worker is intentionally small and restart-aware:
- API requests only enqueue short-lived spooled input plus durable metadata.
- A local worker claims queued jobs from the runtime store.
- Tests and compatibility shims may monkeypatch owner modules directly, so this
  module must dereference those modules at runtime instead of capturing stale
  function objects at import time.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import uuid
from typing import Any, Callable, TypeVar

from config.runtime import (
    JOB_CLAIM_HEARTBEAT_SECONDS,
    JOB_CLAIM_TTL_SECONDS,
    JOB_PROCESSING_TIMEOUT_SECONDS,
    JOB_SPOOL_SWEEP_BATCH_SIZE,
    JOB_SPOOL_SWEEP_INTERVAL_SECONDS,
    JOB_WORKER_MODE,
    JOB_WORKER_HEARTBEAT_SECONDS,
    JOB_WORKER_POLL_SECONDS,
    JOB_WORKER_STORE_IO_TIMEOUT_SECONDS,
    UploadedFilePayload,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
    registry_job_id_ctx,
    validate_job_runtime_configuration,
)
from domain.logging_utils import log_event
from domain.privacy import clear_uploaded_file_payloads
from services.job_execution import build_job_error_payload, execute_job_extraction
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
from services.job_spool_service import (
    extend_job_spool_retention,
    get_job_spool_store,
    load_job_spool,
    purge_job_spool,
    sweep_expired_job_spools,
)
from services.job_worker_readiness import (
    record_job_worker_heartbeat,
    record_job_worker_housekeeping,
)
from services.runtime_state_store import get_runtime_state_store
_worker_task: asyncio.Task | None = None
_worker_stop: asyncio.Event | None = None
_worker_id: str | None = None


class _JobClaimLost(RuntimeError):
    """Internal control signal raised after the worker loses claim ownership."""


class _JobStoreIOTimeout(RuntimeError):
    """Internal signal for a bounded synchronous store operation."""


_StoreResult = TypeVar("_StoreResult")


async def _run_store_io(
    operation: Callable[..., _StoreResult],
    /,
    *args: Any,
    timeout_seconds: float | None = None,
    **kwargs: Any,
) -> _StoreResult:
    """Run blocking runtime/spool I/O off-loop behind a finite deadline."""

    timeout = (
        JOB_WORKER_STORE_IO_TIMEOUT_SECONDS
        if timeout_seconds is None
        else float(timeout_seconds)
    )
    if timeout <= 0:
        raise ValueError("Worker store I/O timeout must be positive.")
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(operation, *args, **kwargs),
            timeout=timeout,
        )
    except asyncio.TimeoutError as exc:
        # The underlying client has its own finite socket deadline.  Returning
        # control here keeps the event loop, claim-loss cancellation, and child
        # process deadline independent from a slow backend call.
        raise _JobStoreIOTimeout("Worker store operation exceeded its deadline.") from exc


def _log_worker_event_without_context(
    level: int,
    message: str,
    *,
    status: str,
    error_type: str | None = None,
    details: dict[str, object] | None = None,
) -> None:
    """Emit worker readiness signals without inherited request/job metadata."""

    request_token = request_id_ctx.set("-")
    method_token = request_method_ctx.set("-")
    path_token = request_path_ctx.set("-")
    registry_token = registry_job_id_ctx.set("-")
    client_token = auth_client_ctx.set("-")
    try:
        log_event(
            level,
            message,
            step="job_worker",
            status=status,
            error_type=error_type,
            details=details,
            exc_info=False,
        )
    finally:
        auth_client_ctx.reset(client_token)
        registry_job_id_ctx.reset(registry_token)
        request_path_ctx.reset(path_token)
        request_method_ctx.reset(method_token)
        request_id_ctx.reset(request_token)


def _log_worker_heartbeat(*, mode: str) -> None:
    _log_worker_event_without_context(
        logging.INFO,
        "Job worker heartbeat",
        status="ready",
        details={"job_worker_mode": mode},
    )


async def _publish_worker_heartbeat(*, mode: str) -> None:
    if mode == "external":
        try:
            await _run_store_io(record_job_worker_heartbeat)
        except Exception:
            _log_worker_event_without_context(
                logging.ERROR,
                "Job worker heartbeat persistence failed",
                status="failed",
                error_type="worker_heartbeat_error",
            )
            return
    _log_worker_heartbeat(mode=mode)


async def _worker_liveness_loop(mode: str, stop_event: asyncio.Event) -> None:
    """Publish liveness independently while a long-running claim is active."""

    while not stop_event.is_set():
        await _publish_worker_heartbeat(mode=mode)
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=JOB_WORKER_HEARTBEAT_SECONDS,
            )
        except asyncio.TimeoutError:
            continue


def _run_worker_housekeeping_sync():
    """Physically purge expired runtime rows and one bounded spool batch."""

    spool_result = sweep_expired_job_spools(limit=JOB_SPOOL_SWEEP_BATCH_SIZE)
    # SQLite needs an active caller to enforce physical expiry; Redis implements
    # this as a cheap no-op because native TTLs already run independently.
    get_runtime_state_store().purge_expired()
    record_job_worker_housekeeping(
        scanned=spool_result.scanned,
        removed=spool_result.removed,
        completed_cycle=spool_result.completed_cycle,
    )
    return spool_result


async def _run_worker_housekeeping() -> None:
    try:
        result = await _run_store_io(_run_worker_housekeeping_sync)
    except Exception:
        _log_worker_event_without_context(
            logging.ERROR,
            "Job worker housekeeping failed",
            status="failed",
            error_type="housekeeping_error",
        )
        return
    if result.removed:
        _log_worker_event_without_context(
            logging.INFO,
            "Expired job spool records removed",
            status="completed",
            details={
                "scanned": result.scanned,
                "removed": result.removed,
                "completed_cycle": result.completed_cycle,
            },
        )


async def _claim_heartbeat(
    job_id: str,
    worker_id: str,
    stop_event: asyncio.Event,
    ownership_lost: asyncio.Event,
) -> None:
    try:
        while not stop_event.is_set():
            await asyncio.sleep(JOB_CLAIM_HEARTBEAT_SECONDS)
            if stop_event.is_set():
                break
            if not await _run_store_io(
                extend_job_claim,
                job_id=job_id,
                worker_id=worker_id,
                claim_ttl_seconds=JOB_CLAIM_TTL_SECONDS,
            ):
                ownership_lost.set()
                break
    except asyncio.CancelledError:
        raise
    except Exception:
        ownership_lost.set()
        _log_worker_event_without_context(
            logging.ERROR,
            "Job claim heartbeat failed",
            status="failed",
            error_type="claim_heartbeat_error",
        )


async def _execute_while_claim_owned(
    file_payloads: list[UploadedFilePayload],
    *,
    request_id: str,
    ownership_lost: asyncio.Event,
    extractor: Callable[..., Any] | None = None,
    process_context: Any | None = None,
) -> dict:
    """Cancel and reap extraction as soon as claim ownership is uncertain."""

    execution_task = asyncio.create_task(
        execute_job_extraction(
            file_payloads,
            timeout_seconds=JOB_PROCESSING_TIMEOUT_SECONDS,
            request_id=request_id,
            extractor=extractor,
            process_context=process_context,
        )
    )
    ownership_task = asyncio.create_task(ownership_lost.wait())
    try:
        await asyncio.wait(
            {execution_task, ownership_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if ownership_lost.is_set():
            execution_task.cancel()
            try:
                await execution_task
            except BaseException:
                # Ownership loss is authoritative. Cleanup failures must never
                # fall through to a terminal write by the former owner.
                pass
            raise _JobClaimLost("Job claim ownership was lost during extraction.")
        return await execution_task
    except asyncio.CancelledError:
        execution_task.cancel()
        try:
            await execution_task
        except asyncio.CancelledError:
            pass
        raise
    finally:
        ownership_task.cancel()
        try:
            await ownership_task
        except asyncio.CancelledError:
            pass


async def _process_claimed_job(
    job_id: str,
    worker_id: str,
    *,
    extractor: Callable[..., Any] | None = None,
    process_context: Any | None = None,
) -> None:
    """Process one owned claim without ever running store I/O on the event loop."""

    job = None
    file_payloads: list[UploadedFilePayload] = []
    request_token = method_token = path_token = registry_job_token = client_token = None
    heartbeat_stop = asyncio.Event()
    ownership_lost = asyncio.Event()
    heartbeat_task = asyncio.create_task(
        _claim_heartbeat(job_id, worker_id, heartbeat_stop, ownership_lost)
    )
    terminal_persisted = False
    try:
        try:
            job = await _run_store_io(get_job, job_id)
        except Exception:
            _log_worker_event_without_context(
                logging.ERROR,
                "Job preparation store access failed",
                status="failed",
                error_type="job_store_error",
            )
            return
        if job is None or ownership_lost.is_set():
            return

        request_token = request_id_ctx.set(job.request_id)
        method_token = request_method_ctx.set("JOB")
        path_token = request_path_ctx.set("/jobs/{job_id}")
        registry_job_token = registry_job_id_ctx.set(job_id)
        client_token = auth_client_ctx.set(job.client_id)

        try:
            spool_protected = await _run_store_io(
                extend_job_spool_retention,
                job.spool_path,
            )
            if spool_protected:
                file_payloads = await _run_store_io(load_job_spool, job.spool_path)
        except Exception:
            _log_worker_event_without_context(
                logging.ERROR,
                "Job spool preparation failed",
                status="failed",
                error_type="job_spool_error",
            )
            return

        # Loading/decrypting a spool can be slow.  Revalidate ownership after
        # every preparatory operation and immediately before a provider-capable
        # child can be started.
        try:
            lease_is_current = await _run_store_io(
                extend_job_claim,
                job_id=job_id,
                worker_id=worker_id,
                claim_ttl_seconds=JOB_CLAIM_TTL_SECONDS,
            )
        except Exception:
            ownership_lost.set()
            return
        if not lease_is_current or ownership_lost.is_set():
            ownership_lost.set()
            return

        if not file_payloads:
            terminal_job = await _run_store_io(
                update_job,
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
                expected_claimed_by=worker_id,
            )
            terminal_persisted = terminal_job is not None
            return

        if job.status != JOB_STATUS_PROCESSING:
            # `claim_next_job` owns the queued -> processing transition. A stale
            # or malformed snapshot must never be rewritten non-atomically here.
            ownership_lost.set()
            return

        try:
            payload = await _execute_while_claim_owned(
                file_payloads,
                request_id=job.request_id,
                ownership_lost=ownership_lost,
                extractor=extractor,
                process_context=process_context,
            )
        except _JobClaimLost:
            return
        except asyncio.TimeoutError:
            terminal_job = await _run_store_io(
                update_job,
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
                expected_claimed_by=worker_id,
            )
            if terminal_job is None:
                return
            terminal_persisted = True
            await _run_store_io(purge_job_spool, job.spool_path)
            log_event(logging.ERROR, "Job timed out", step="job", status="failed")
        except Exception as exc:
            terminal_status = (
                JOB_STATUS_TIMED_OUT
                if getattr(exc, "is_timeout", False)
                or getattr(exc, "status_code", None) == 504
                else JOB_STATUS_FAILED
            )
            terminal_job = await _run_store_io(
                update_job,
                job,
                status=terminal_status,
                last_error=build_job_error_payload(exc),
                expected_claimed_by=worker_id,
            )
            if terminal_job is None:
                return
            terminal_persisted = True
            await _run_store_io(purge_job_spool, job.spool_path)
            # Worker exceptions may embed provider responses or extracted document
            # material; log the allowlisted type without serializing the traceback.
            log_event(
                logging.ERROR,
                "Job failed",
                step="job",
                status="failed",
                error_type=type(exc).__name__,
                exc_info=False,
            )
        else:
            terminal_job = await _run_store_io(
                update_job,
                job,
                status=JOB_STATUS_COMPLETED,
                result=payload,
                expected_claimed_by=worker_id,
            )
            if terminal_job is None:
                return
            terminal_persisted = True
            await _run_store_io(purge_job_spool, job.spool_path)
            log_event(logging.INFO, "Job completed", step="job", status="completed")
    finally:
        heartbeat_stop.set()
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        if terminal_persisted and job is not None:
            from services.auth_service import release_concurrent_job_slot

            for operation, arguments in (
                (release_job_claim, {"job_id": job_id, "worker_id": worker_id}),
                (
                    release_concurrent_job_slot,
                    {"client_id": job.client_id, "token": job.concurrency_token},
                ),
            ):
                try:
                    await _run_store_io(operation, **arguments)
                except Exception:
                    _log_worker_event_without_context(
                        logging.ERROR,
                        "Job terminal cleanup failed",
                        status="failed",
                        error_type="job_cleanup_error",
                    )
        clear_uploaded_file_payloads(file_payloads)
        if client_token is not None:
            auth_client_ctx.reset(client_token)
        if request_token is not None:
            request_id_ctx.reset(request_token)
        if method_token is not None:
            request_method_ctx.reset(method_token)
        if path_token is not None:
            request_path_ctx.reset(path_token)
        if registry_job_token is not None:
            registry_job_id_ctx.reset(registry_job_token)


async def _job_worker_loop(worker_id: str, stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    next_housekeeping_at = 0.0
    liveness_task = asyncio.create_task(
        _worker_liveness_loop(JOB_WORKER_MODE, stop_event)
    )
    try:
        while not stop_event.is_set():
            try:
                now = loop.time()
                if now >= next_housekeeping_at:
                    await _run_worker_housekeeping()
                    next_housekeeping_at = loop.time() + JOB_SPOOL_SWEEP_INTERVAL_SECONDS
                job = await _run_store_io(
                    claim_next_job,
                    worker_id=worker_id,
                    claim_ttl_seconds=JOB_CLAIM_TTL_SECONDS,
                )
                if job is None:
                    await asyncio.sleep(JOB_WORKER_POLL_SECONDS)
                    continue
                await _process_claimed_job(job.job_id, worker_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                _log_worker_event_without_context(
                    logging.ERROR,
                    "Job worker loop failed; sleeping before retry",
                    status="failed",
                    error_type="worker_loop_error",
                )
                await asyncio.sleep(JOB_WORKER_POLL_SECONDS)
    finally:
        liveness_task.cancel()
        try:
            await liveness_task
        except asyncio.CancelledError:
            pass


def start_job_worker() -> None:
    global _worker_task, _worker_stop, _worker_id
    if _worker_task is not None and not _worker_task.done():
        return
    _worker_id = f"worker-{uuid.uuid4()}"
    _worker_stop = asyncio.Event()
    _worker_task = asyncio.create_task(_job_worker_loop(_worker_id, _worker_stop))
    _log_worker_event_without_context(
        logging.INFO,
        "Started embedded job worker",
        status="ready",
        details={"job_worker_mode": "embedded"},
    )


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

    validate_job_runtime_configuration(worker_process=True)
    await _run_store_io(_run_worker_housekeeping_sync)
    worker_id = f"worker-{uuid.uuid4()}"
    stop_event = asyncio.Event()
    _log_worker_event_without_context(
        logging.INFO,
        "Started dedicated job worker",
        status="ready",
        details={"job_worker_mode": "external"},
    )
    loop = asyncio.get_running_loop()
    registered_signals: list[signal.Signals] = []
    for shutdown_signal in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(shutdown_signal, stop_event.set)
        except (NotImplementedError, RuntimeError, ValueError):
            continue
        registered_signals.append(shutdown_signal)

    worker_task = asyncio.create_task(_job_worker_loop(worker_id, stop_event))
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, _pending = await asyncio.wait(
            {worker_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if worker_task in done:
            await worker_task
        else:
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass
    except asyncio.CancelledError:
        stop_event.set()
        raise
    finally:
        stop_event.set()
        for task in (stop_task, worker_task):
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        for shutdown_signal in registered_signals:
            loop.remove_signal_handler(shutdown_signal)
    _log_worker_event_without_context(
        logging.INFO,
        "Stopped dedicated job worker",
        status="stopped",
        details={"job_worker_mode": "external"},
    )


async def check_worker_readiness() -> None:
    """Validate external-worker wiring and execute startup housekeeping once."""

    validate_job_runtime_configuration(worker_process=True)
    await _run_store_io(get_job_spool_store)
    await _run_store_io(lambda: get_runtime_state_store().ping())
    await _run_store_io(_run_worker_housekeeping_sync)
    _log_worker_heartbeat(mode="external")


def main(argv: list[str] | None = None) -> int:
    """Entry point for an external job-worker process."""

    parser = argparse.ArgumentParser(description="Run the KYClarity job worker.")
    parser.add_argument(
        "--check-ready",
        action="store_true",
        help="Validate worker dependencies and exit without claiming a job.",
    )
    args = parser.parse_args(argv)
    try:
        asyncio.run(check_worker_readiness() if args.check_ready else run_worker_forever())
    except KeyboardInterrupt:
        return 0
    except Exception:
        # Startup errors can wrap connection strings or provider exceptions.
        # The fixed record is sufficient for orchestration and safe to expose.
        _log_worker_event_without_context(
            logging.CRITICAL,
            "Job worker readiness validation failed",
            status="failed",
            error_type="worker_readiness_error",
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
