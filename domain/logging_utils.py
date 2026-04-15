"""Structured logging and public error boundary helpers."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from config.runtime import (
    LOG_STACKTRACES,
    PUBLIC_ERROR_INCLUDE_DETAILS,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
)
from domain.privacy import sanitize_text_for_logs, sanitize_value_for_logging


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_ctx.get()),
            "client_id": getattr(record, "client_id", auth_client_ctx.get()),
            "method": getattr(record, "method", request_method_ctx.get()),
            "route": getattr(record, "route", request_path_ctx.get()),
            "step": getattr(record, "step", "app"),
            "status": getattr(record, "status", "unknown"),
            "message": sanitize_text_for_logs(record.getMessage()),
        }
        for field_name in ("error_type", "duration_ms", "upstream_service", "payload_size", "response_status", "attempt"):
            field_value = getattr(record, field_name, None)
            if field_value is not None:
                payload[field_name] = round(field_value, 2) if field_name == "duration_ms" else field_value
        details = getattr(record, "details", None)
        if details:
            payload["details"] = sanitize_value_for_logging(details)
        if record.exc_info and LOG_STACKTRACES:
            payload["stacktrace"] = sanitize_text_for_logs(self.formatException(record.exc_info), max_length=1200)
        return json.dumps(payload, ensure_ascii=True)


def configure_logging() -> logging.Logger:
    """Initialize structured JSON logging for application and request events."""

    logger = logging.getLogger("kyclarity")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.propagate = False
    return logger


logger = configure_logging()


def log_event(
    level: int,
    message: str,
    *,
    step: str,
    status: str,
    request: Request | None = None,
    request_id: str | None = None,
    method: str | None = None,
    route: str | None = None,
    client_id: str | None = None,
    error_type: str | None = None,
    duration_ms: float | None = None,
    upstream_service: str | None = None,
    payload_size: int | None = None,
    response_status: int | None = None,
    attempt: int | None = None,
    details: Any = None,
    exc_info: Any = None,
) -> None:
    extra = {
        "request_id": request_id or getattr(getattr(request, "state", None), "request_id", None) or request_id_ctx.get(),
        "client_id": client_id or getattr(getattr(getattr(request, "state", None), "auth_principal", None), "client_id", None) or auth_client_ctx.get(),
        "method": method or getattr(request, "method", None) or request_method_ctx.get(),
        "route": route or getattr(getattr(request, "url", None), "path", None) or request_path_ctx.get(),
        "step": step,
        "status": status,
        "error_type": error_type,
        "duration_ms": duration_ms,
        "upstream_service": upstream_service,
        "payload_size": payload_size,
        "response_status": response_status,
        "attempt": attempt,
        "details": details,
    }
    logger.log(level, message, extra=extra, exc_info=exc_info)


def public_error_details(details: Any) -> str | None:
    if not PUBLIC_ERROR_INCLUDE_DETAILS or not details:
        return None
    return sanitize_text_for_logs(details, max_length=300)


def build_error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: Any = None,
    stage: str | None = None,
    upstream_service: str | None = None,
    error_type: str | None = None,
    extra_error_fields: dict[str, Any] | None = None,
) -> JSONResponse:
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
    }
    if stage:
        payload["error"]["stage"] = stage
    if upstream_service:
        payload["error"]["upstream_service"] = upstream_service
    if error_type:
        payload["error"]["type"] = error_type
    public_details = public_error_details(details)
    if public_details:
        payload["error"]["details"] = public_details
    if extra_error_fields:
        for key, value in extra_error_fields.items():
            if value is not None and key != "details":
                payload["error"][key] = value
        if "details" in extra_error_fields and not public_details:
            extra_public_details = public_error_details(extra_error_fields["details"])
            if extra_public_details:
                payload["error"]["details"] = extra_public_details
    return JSONResponse(status_code=status_code, content=payload, headers={"X-Request-ID": request_id})


def get_request_id_from_state(request: Request) -> str:
    return getattr(request.state, "request_id", request_id_ctx.get())


def error_code_for_status(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_server_error",
        502: "upstream_error",
        503: "upstream_unavailable",
        504: "upstream_timeout",
    }.get(status_code, "http_error")


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    request_id = get_request_id_from_state(request)
    return build_error_response(
        status_code=exc.status_code,
        code=error_code_for_status(exc.status_code),
        message=str(exc.detail),
        request_id=request_id,
    )
