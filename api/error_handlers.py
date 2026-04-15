"""Exception handler registration for the FastAPI app."""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError

from domain.logging_utils import build_error_response, error_code_for_status, get_request_id_from_state, log_event
from services.openai_service import UpstreamServiceError


async def http_exception_handler(request: Request, exc: HTTPException):
    """Convert HTTP/service failures into one privacy-safe public error shape."""

    request_id = get_request_id_from_state(request)
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    status_code = exc.status_code
    extra_error_fields = None
    if isinstance(exc, UpstreamServiceError):
        extra_error_fields = {
            "stage": exc.stage,
            "upstream_service": exc.upstream_service,
            "type": exc.error_kind,
            "details": exc.details,
            "upstream_status_code": exc.upstream_status_code,
            "model": exc.model,
            "retry_attempt": exc.retry_attempt,
        }
    log_event(
        logging.WARNING if status_code < 500 else logging.ERROR,
        detail,
        step="http_exception",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        upstream_service=getattr(exc, "upstream_service", None),
        response_status=status_code,
        details=getattr(exc, "details", None),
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
    sanitized_errors = [{"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")} for err in exc.errors()]
    log_event(
        logging.WARNING,
        f"Validation failed: {sanitized_errors}",
        step="validation",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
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
        exc_info=True,
    )
    return build_error_response(500, "internal_server_error", "Internal server error.", request_id)


def register_error_handlers(app: FastAPI) -> None:
    """Register the backend's privacy-safe exception handlers on the app."""

    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    # HTTPException is registered last so the more specific handler wins.
    app.add_exception_handler(HTTPException, http_exception_handler)
