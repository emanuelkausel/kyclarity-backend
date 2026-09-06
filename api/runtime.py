"""FastAPI lifecycle and request-context middleware.

This module owns framework-facing startup and request metadata handling so the
service layer can focus on extraction and domain behavior instead of HTTP
plumbing.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware

from config.runtime import OPENAI_MODEL, OPENAI_SERVICE_TIER, REQUEST_ID_HEADER, auth_client_ctx, request_id_ctx, request_method_ctx, request_path_ctx, validate_job_runtime_configuration
from domain.logging_utils import log_event
from services.auth_service import validate_auth_configuration
from services.job_service import purge_expired_jobs, reconcile_incomplete_jobs
from services.openai_service import is_production_environment
from services.runtime_state_store import RuntimeStateUnavailableError, get_runtime_state_store


_PUBLIC_REQUEST_ID = re.compile(r"[A-Za-z0-9_.:\-]{1,160}\Z")


def validate_runtime_configuration() -> None:
    """Validate startup-time operational configuration with privacy-safe logging."""

    try:
        validate_job_runtime_configuration()
    except RuntimeError as exc:
        message = str(exc)
        log_event(logging.CRITICAL, message, step="startup", status="failed")
        raise

    try:
        validate_auth_configuration()
    except RuntimeError as exc:
        message = str(exc)
        if is_production_environment():
            log_event(logging.CRITICAL, message, step="startup", status="failed")
            raise RuntimeError(message)
        log_event(logging.WARNING, message, step="startup", status="degraded")

    log_event(
        logging.INFO,
        f"OpenAI request configuration active (model={OPENAI_MODEL}, service_tier={OPENAI_SERVICE_TIER})",
        step="startup",
        status="ready",
    )
    try:
        store = get_runtime_state_store()
        store.ping()
        log_event(
            logging.INFO,
            f"Runtime state backend active (backend={store.backend_name()})",
            step="startup",
            status="ready",
        )
    except RuntimeStateUnavailableError as exc:
        message = str(exc)
        log_event(logging.CRITICAL, message, step="startup", status="failed")
        raise RuntimeError(message) from exc


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request metadata once so logs and error payloads stay correlated."""

    async def dispatch(self, request, call_next):
        if request.url.path not in {"/health", "/"}:
            purge_expired_jobs()
        presented_request_id = request.headers.get(REQUEST_ID_HEADER)
        request_id = (
            presented_request_id
            if presented_request_id and _PUBLIC_REQUEST_ID.fullmatch(presented_request_id)
            else str(uuid.uuid4())
        )
        request.state.request_id = request_id

        request_token = request_id_ctx.set(request_id)
        method_token = request_method_ctx.set(request.method)
        path_token = request_path_ctx.set(request.url.path)
        client_token = auth_client_ctx.set("-")
        started = time.perf_counter()

        log_event(logging.INFO, "Request started", step="request", status="started")
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - started) * 1000
            response.headers[REQUEST_ID_HEADER] = request_id
            log_event(
                logging.INFO,
                f"Request completed with status {response.status_code}",
                step="request",
                status="completed",
                duration_ms=duration_ms,
            )
            return response
        finally:
            auth_client_ctx.reset(client_token)
            request_id_ctx.reset(request_token)
            request_method_ctx.reset(method_token)
            request_path_ctx.reset(path_token)


async def startup_event() -> None:
    validate_runtime_configuration()
    reconciled = reconcile_incomplete_jobs()
    if reconciled:
        log_event(
            logging.WARNING,
            f"Reconciled {reconciled} interrupted jobs after startup",
            step="startup",
            status="recovered",
        )
