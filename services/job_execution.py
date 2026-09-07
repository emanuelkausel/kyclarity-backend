"""Process-isolated execution for queued document extraction jobs.

Raw uploads are intentionally passed only through an in-memory multiprocessing
pipe/process boundary.  The child returns either the validated extraction
payload or a closed, privacy-safe error projection; arbitrary exception text is
never serialized back to the worker.
"""

from __future__ import annotations

import asyncio
import inspect
import multiprocessing
from multiprocessing.connection import Connection, wait as wait_for_connections
import os
import signal
from typing import Any, Awaitable, Callable

from fastapi import HTTPException

from config.runtime import (
    JOB_CHILD_PROCESS_POLL_SECONDS,
    JOB_CHILD_TERMINATE_GRACE_SECONDS,
    JOB_PROCESSING_TIMEOUT_SECONDS,
    UploadedFilePayload,
    registry_job_id_ctx,
    request_id_ctx,
)
from domain.logging_utils import project_public_job_error
from domain.privacy import clear_uploaded_file_payloads
from services.extraction_service import extract_payload_from_uploads
from services.openai_service import UpstreamServiceError


ExtractionCallable = Callable[
    [list[UploadedFilePayload]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


class JobExecutionFailure(RuntimeError):
    """A child failure represented only by its closed public error fields."""

    def __init__(self, public_error: dict[str, Any]) -> None:
        super().__init__("Document processing failed in the extraction process.")
        self.public_error = project_public_job_error(
            public_error,
            default_code="processing_error",
            request_id=str(public_error.get("request_id") or request_id_ctx.get()),
        )
        self.is_timeout = self.public_error.get("failure_category") == "timeout"


class JobExecutionTimeout(asyncio.TimeoutError):
    """Raised only after the timed-out extraction process has been reaped."""

    is_timeout = True


def build_job_error_payload(exc: BaseException) -> dict[str, Any]:
    """Normalize background failures without exposing arbitrary exception text."""

    if isinstance(exc, JobExecutionFailure):
        return dict(exc.public_error)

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
    elif isinstance(exc, (asyncio.TimeoutError, JobExecutionTimeout)):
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


def _run_child_extractor(
    file_payloads: list[UploadedFilePayload],
    extractor: ExtractionCallable | None,
) -> dict[str, Any]:
    outcome = (extractor or extract_payload_from_uploads)(file_payloads)
    if inspect.isawaitable(outcome):
        return asyncio.run(outcome)
    return outcome


def _extraction_child_main(
    result_connection: Connection,
    file_payloads: list[UploadedFilePayload],
    request_id: str,
    registry_job_id: str,
    extractor: ExtractionCallable | None,
) -> None:
    """Execute extraction and send only a closed result message to the parent."""

    request_token = request_id_ctx.set(request_id)
    # Spawned processes start with fresh ContextVars. Propagate the internal job
    # identifier explicitly so registry idempotency remains scoped to this job.
    registry_job_token = registry_job_id_ctx.set(registry_job_id)
    owns_process_group = False
    try:
        if hasattr(os, "setsid"):
            try:
                os.setsid()
                owns_process_group = True
            except OSError:
                # Process termination still falls back to the direct child PID.
                owns_process_group = False
        result_connection.send(("ready", {"owns_process_group": owns_process_group}))
        try:
            payload = _run_child_extractor(file_payloads, extractor)
        except BaseException as exc:
            # Exception messages and tracebacks can contain provider responses or
            # document fragments.  Only the established allowlisted projection
            # crosses the process boundary.
            result_connection.send(("error", build_job_error_payload(exc)))
        else:
            result_connection.send(("completed", payload))
    except (BrokenPipeError, EOFError, OSError):
        # The worker may have timed out and closed its receive end already.
        pass
    finally:
        clear_uploaded_file_payloads(file_payloads)
        registry_job_id_ctx.reset(registry_job_token)
        request_id_ctx.reset(request_token)
        result_connection.close()


def _owns_dedicated_process_group(process_pid: int | None) -> bool:
    if process_pid is None or not hasattr(os, "getpgid"):
        return False
    try:
        return os.getpgid(process_pid) == process_pid
    except (OSError, ProcessLookupError):
        return False


def _terminate_kill_and_reap(
    process: multiprocessing.Process,
    *,
    owns_process_group: bool,
    grace_seconds: float,
) -> None:
    """Stop a child and any process-group descendants, then reap its PID."""

    group_owned = owns_process_group or _owns_dedicated_process_group(process.pid)
    if process.exitcode is None:
        try:
            if group_owned and process.pid is not None:
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except ProcessLookupError:
            pass
    elif group_owned and process.pid is not None:
        # The direct child can exit between the deadline/sentinel observation
        # and cleanup while a helper remains in its dedicated process group.
        # The known group must still be stopped before the Process is closed.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    process.join(timeout=grace_seconds)

    # The child may exit promptly while leaving a helper process behind.  Kill
    # the dedicated group once more before returning so timeout completion never
    # means document processing is still running elsewhere.
    if group_owned and process.pid is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.is_alive():
        process.kill()
    if process.is_alive():
        process.join(timeout=grace_seconds)
    if process.is_alive():  # pragma: no cover - SIGKILL failure is OS-level
        raise RuntimeError("Extraction child process could not be reaped.")
    process.join()


async def _reap_after_result(
    process: multiprocessing.Process,
    *,
    owns_process_group: bool,
) -> None:
    await asyncio.to_thread(process.join, JOB_CHILD_TERMINATE_GRACE_SECONDS)
    if process.is_alive():
        await asyncio.to_thread(
            _terminate_kill_and_reap,
            process,
            owns_process_group=owns_process_group,
            grace_seconds=JOB_CHILD_TERMINATE_GRACE_SECONDS,
        )


async def _stop_child(
    process: multiprocessing.Process,
    *,
    owns_process_group: bool,
) -> None:
    await asyncio.to_thread(
        _terminate_kill_and_reap,
        process,
        owns_process_group=owns_process_group,
        grace_seconds=JOB_CHILD_TERMINATE_GRACE_SECONDS,
    )


async def execute_job_extraction(
    file_payloads: list[UploadedFilePayload],
    *,
    timeout_seconds: float = JOB_PROCESSING_TIMEOUT_SECONDS,
    request_id: str | None = None,
    extractor: ExtractionCallable | None = None,
    process_context: Any | None = None,
) -> dict[str, Any]:
    """Run extraction in a killable spawned process and return its safe result."""

    if timeout_seconds <= 0:
        raise ValueError("Extraction timeout must be positive.")

    # Production uses ``spawn`` so SDK clients, event loops, and worker threads
    # are never inherited. Tests may inject a platform context to exercise the
    # lifecycle without depending on spawn startup latency.
    context = process_context or multiprocessing.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_extraction_child_main,
        args=(
            send_connection,
            file_payloads,
            str(request_id or request_id_ctx.get()),
            str(registry_job_id_ctx.get()),
            extractor,
        ),
        name="kyclarity-extraction",
    )
    try:
        process.start()
    except Exception as exc:
        receive_connection.close()
        send_connection.close()
        try:
            process.close()
        except ValueError:
            pass
        raise JobExecutionFailure({}) from exc
    send_connection.close()

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    owns_process_group = False
    terminal_message: tuple[str, Any] | None = None
    try:
        while terminal_message is None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise JobExecutionTimeout("Document processing timed out.")
            ready = await asyncio.to_thread(
                wait_for_connections,
                [receive_connection, process.sentinel],
                min(JOB_CHILD_PROCESS_POLL_SECONDS, remaining),
            )
            if receive_connection in ready:
                try:
                    message_type, message_payload = await asyncio.to_thread(
                        receive_connection.recv
                    )
                except EOFError:
                    message_type, message_payload = "closed", None
                if message_type == "ready":
                    owns_process_group = bool(
                        isinstance(message_payload, dict)
                        and message_payload.get("owns_process_group")
                    )
                elif message_type in {"completed", "error"}:
                    terminal_message = (message_type, message_payload)
                else:
                    raise JobExecutionFailure({})
            if process.sentinel in ready and terminal_message is None:
                if receive_connection.poll():
                    continue
                raise JobExecutionFailure({})

        await _reap_after_result(
            process,
            owns_process_group=owns_process_group,
        )
        message_type, message_payload = terminal_message
        if message_type == "error":
            raise JobExecutionFailure(
                message_payload if isinstance(message_payload, dict) else {}
            )
        if not isinstance(message_payload, dict):
            raise JobExecutionFailure({})
        return message_payload
    except asyncio.CancelledError:
        await _stop_child(process, owns_process_group=owns_process_group)
        raise
    except JobExecutionTimeout:
        await _stop_child(process, owns_process_group=owns_process_group)
        raise
    finally:
        receive_connection.close()
        # EOF, malformed IPC, wait errors, and any future exception path must
        # provide the same no-orphan guarantee as an explicit timeout.
        await _stop_child(process, owns_process_group=owns_process_group)
        process.close()


__all__ = [
    "JobExecutionFailure",
    "JobExecutionTimeout",
    "build_job_error_payload",
    "execute_job_extraction",
]
