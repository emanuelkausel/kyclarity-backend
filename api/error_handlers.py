"""Exception handler registration for the FastAPI app."""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.job_upload_limits import JOB_UPLOAD_TIMEOUT_DETAIL
from domain.logging_utils import build_error_response, error_code_for_status, get_request_id_from_state, log_event
from services.openai_service import UpstreamServiceError


async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Convert HTTP/service failures into one privacy-safe public error shape."""

    request_id = get_request_id_from_state(request)
    upload_timed_out = exc.detail == JOB_UPLOAD_TIMEOUT_DETAIL
    status_code = 408 if upload_timed_out else exc.status_code
    if isinstance(exc, UpstreamServiceError):
        detail = "Upstream document processing failed."
    elif status_code >= 500:
        detail = "Internal server error."
    elif upload_timed_out:
        detail = JOB_UPLOAD_TIMEOUT_DETAIL
    else:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    extra_error_fields = None
    if isinstance(exc, UpstreamServiceError):
        extra_error_fields = {
            "stage": exc.stage,
            "upstream_service": exc.upstream_service,
            "type": exc.error_kind,
            "upstream_status_code": exc.upstream_status_code,
            "model": exc.model,
            "retry_attempt": exc.retry_attempt,
        }
    log_details = None
    if isinstance(exc, UpstreamServiceError):
        log_details = {
            key: value
            for key, value in {
                "stage": exc.stage,
                "type": exc.error_kind,
                "failure_category": exc.failure_category,
                "retryable": exc.retryable,
                "upstream_status_code": exc.upstream_status_code,
                "retry_attempt": exc.retry_attempt,
            }.items()
            if value is not None
        }
    log_event(
        logging.WARNING if status_code < 500 else logging.ERROR,
        "Upstream request failed" if isinstance(exc, UpstreamServiceError) else "HTTP request failed",
        step="http_exception",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        upstream_service=getattr(exc, "upstream_service", None),
        response_status=status_code,
        details=log_details,
        exc_info=False,
    )
    return build_error_response(
        status_code,
        error_code_for_status(status_code),
        detail,
        request_id,
        extra_error_fields=extra_error_fields,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Hide raw request bodies while still reporting validation failures."""

    request_id = get_request_id_from_state(request)
    error_types = sorted(
        {str(err.get("type")) for err in exc.errors() if err.get("type")}
    )
    log_event(
        logging.WARNING,
        "Request validation failed",
        step="validation",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        details={"error_count": len(exc.errors()), "error_types": error_types},
        exc_info=False,
    )
    return build_error_response(422, error_code_for_status(422), "Invalid request payload.", request_id)


async def unhandled_exception_handler(request: Request, exc: Exception):
    """Return one stable 500 response without leaking exception internals."""

    request_id = get_request_id_from_state(request)
    log_event(
        logging.ERROR,
        "Unhandled internal server error",
        step="unhandled_exception",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        exc_info=False,
    )
    return build_error_response(500, "internal_server_error", "Internal server error.", request_id)


def register_error_handlers(app: FastAPI) -> None:
    """Register the backend's privacy-safe exception handlers on the app."""

    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    # FastAPI's subclass is registered explicitly for version compatibility.
    app.add_exception_handler(HTTPException, http_exception_handler)
