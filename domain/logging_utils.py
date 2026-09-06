"""Structured logging and public error boundary helpers."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from config.runtime import (
    LOG_STACKTRACES,
    OPENAI_MODEL,
    PUBLIC_ERROR_INCLUDE_DETAILS,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
)
from domain.privacy import sanitize_text_for_logs, sanitize_value_for_logging

_DYNAMIC_JOB_ROUTE = re.compile(r"^(/(?:v2/)?jobs)/[^/?#]+$")


def _safe_log_route(value: Any) -> str:
    """Project request paths without serializing dynamic job identifiers."""

    route = str(value or "-")
    match = _DYNAMIC_JOB_ROUTE.fullmatch(route)
    if match:
        return f"{match.group(1)}/{{job_id}}"
    return sanitize_text_for_logs(route)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            # Correlation and caller identifiers remain available on the HTTP
            # protocol but never enter the log serialization boundary.
            "request_id": "-",
            "client_id": "-",
            "method": getattr(record, "method", request_method_ctx.get()),
            "route": _safe_log_route(
                getattr(record, "route", request_path_ctx.get())
            ),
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


# Public errors are a closed protocol, not a sanitized view of arbitrary
# exceptions. Regex redaction is useful as a defence-in-depth logging measure,
# but it cannot prove that OCR fragments, MRZ data, document numbers, or a
# provider body are safe to return to a caller.
_PUBLIC_ERROR_MESSAGES = {
    "bad_request": "Request could not be processed.",
    "unauthorized": "Authentication failed.",
    "conflict": "The request conflicts with the current processing mode.",
    "payload_too_large": "The uploaded payload exceeds the maximum allowed size.",
    "unsupported_media_type": "The uploaded file type is not supported.",
    "validation_error": "Invalid request payload.",
    "rate_limited": "The request rate limit was exceeded.",
    "internal_server_error": "Internal server error.",
    "upstream_error": "Upstream document processing failed.",
    "upstream_unavailable": "Upstream document processing is unavailable.",
    "upstream_timeout": "Upstream document processing timed out.",
    "request_timeout": "The upload request deadline was exceeded.",
    "http_error": "Request failed.",
    "processing_error": "Document processing failed.",
    "processing_interrupted": "Processing was interrupted before completion.",
    "incompatible_result": "Stored extraction result is incompatible with the current response schema.",
    "job_spool_missing": "Queued job input was no longer available.",
}
_SAFE_PUBLIC_MESSAGES = frozenset(
    {
        *_PUBLIC_ERROR_MESSAGES.values(),
        "No files uploaded.",
        "Uploaded file is missing a filename.",
        "Uploaded file is empty.",
        "Uploaded file exceeds the maximum allowed size.",
        "Uploaded file has an unsupported file type.",
        "Uploaded file has an unsupported content type.",
        "Failed to read uploaded file.",
        "Uploaded image is invalid or corrupted.",
        "Uploaded PDF is invalid or could not be rendered.",
        "No extractable content found in uploaded files.",
        "No processable document content found.",
        "Document processing timed out.",
        "The upload request deadline was exceeded.",
        "Identity-document debug extraction stages are disabled.",
        "Unsupported debug stage.",
        "Invalid or missing credential.",
        "Credential disabled.",
        "Forbidden: insufficient scope.",
        "Invalid or missing debug token.",
        "Not found.",
        "Job not found.",
        "Forbidden: cannot access another client's job.",
        "Rate limit exceeded.",
        "Daily quota exceeded.",
        "Too many concurrent jobs for this client.",
        "Runtime state backend unavailable.",
        "Runtime job backend unavailable.",
        "Authenticated client context missing.",
        "Upstream input was withheld by the privacy guard.",
        "No extractable content was found for this upload.",
        "No safe high-signal inputs remained after routing and minimization.",
        "Upstream extraction returned no usable entities or relationships.",
        "Local document processing failed for this upload.",
    }
)
_PUBLIC_ERROR_TYPES = frozenset(
    {
        "timeout",
        "upstream_timeout",
        "connection",
        "rate_limit",
        "invalid_response",
        "circuit_open",
        "http_error",
        "privacy_guard",
        "processing_failure",
        "local_processing_failure",
        "content_insufficiency",
        "minimization_starvation",
        "interrupted",
        "spool_missing",
        "result_validation_error",
    }
)
_PUBLIC_ERROR_STAGES = frozenset(
    {
        "pipeline",
        "entity_extraction",
        "document_ingestion",
        "document_processing",
        "response_serialization",
        "multimodal_guardrails",
    }
)
_PUBLIC_UPSTREAM_SERVICES = frozenset({"openai", "pipeline"})
_PUBLIC_FAILURE_CATEGORIES = frozenset(
    {
        "availability_failure",
        "upstream_availability",
        "timeout",
        "rate_limit",
        "transient_provider_error",
        "malformed_response",
        "content_insufficiency",
        "content_failure",
        "minimization_starvation",
        "local_preprocessing_failure",
        "runtime_interruption",
        "unknown_failure",
    }
)
_PUBLIC_EXECUTION_MODES = frozenset(
    {
        "direct",
        "single_call",
        "sequential_chart_tiles",
        "sequential_multimodal",
        "grouped_multimodal",
        "bounded_parallel_chunks",
        "no_upstream_call",
        "multimodal",
        "text",
        "local_document_isolation",
    }
)
_PUBLIC_TIMEOUT_PROFILES = frozenset(
    {
        "compatibility_default",
        "multimodal_chart_async",
        "multimodal_conservative",
        "chunked_text",
        "single_text",
    }
)


def public_error_code(value: Any, *, default: str = "processing_error") -> str:
    """Return an allowlisted public code, never an exception-derived value."""

    candidate = str(value or "").strip()
    if candidate in _PUBLIC_ERROR_MESSAGES:
        return candidate
    return default if default in _PUBLIC_ERROR_MESSAGES else "processing_error"


def public_error_message(code: str, candidate: Any = None) -> str:
    """Select a pre-reviewed public message without interpolating private data."""

    normalized_code = public_error_code(code)
    proposed = str(candidate or "").strip()
    if proposed in _SAFE_PUBLIC_MESSAGES:
        return proposed
    # The async-only conflict previously embedded the uploaded filename. Keep
    # the useful remediation while dropping the data-bearing interpolation.
    if normalized_code == "conflict" and proposed.startswith("This document"):
        return "The request conflicts with the current processing mode."
    return _PUBLIC_ERROR_MESSAGES[normalized_code]


def public_error_details(details: Any) -> None:
    """Reject arbitrary public details even when the legacy flag is enabled.

    ``PUBLIC_ERROR_INCLUDE_DETAILS`` remains a supported configuration name,
    but it no longer widens the trust boundary. New diagnostics must be added
    as reviewed codes/standard messages or safe scalar metadata instead.
    """

    _ = (PUBLIC_ERROR_INCLUDE_DETAILS, details)
    return None


def project_public_error(
    error_payload: Any,
    *,
    default_code: str = "processing_error",
    request_id: str | None = None,
) -> dict[str, Any]:
    """Project internal or historical errors onto the closed public contract."""

    source = error_payload if isinstance(error_payload, dict) else {}
    code = public_error_code(source.get("code"), default=default_code)
    projected: dict[str, Any] = {
        "code": code,
        "message": public_error_message(code, source.get("message")),
    }

    stage = str(source.get("stage") or "").strip()
    if stage in _PUBLIC_ERROR_STAGES:
        projected["stage"] = stage
    error_type = str(source.get("type") or "").strip()
    if error_type in _PUBLIC_ERROR_TYPES:
        projected["type"] = error_type
    elif error_type:
        projected["type"] = "processing_failure"
    upstream_service = str(source.get("upstream_service") or "").strip()
    if upstream_service in _PUBLIC_UPSTREAM_SERVICES:
        projected["upstream_service"] = upstream_service
    failure_category = str(source.get("failure_category") or "").strip()
    if failure_category in _PUBLIC_FAILURE_CATEGORIES:
        projected["failure_category"] = failure_category
    if isinstance(source.get("retryable"), bool):
        projected["retryable"] = source["retryable"]

    upstream_status_code = source.get("upstream_status_code")
    if (
        isinstance(upstream_status_code, int)
        and not isinstance(upstream_status_code, bool)
        and 400 <= upstream_status_code <= 599
    ):
        projected["upstream_status_code"] = upstream_status_code
    retry_attempt = source.get("retry_attempt")
    if (
        isinstance(retry_attempt, int)
        and not isinstance(retry_attempt, bool)
        and 0 <= retry_attempt <= 100
    ):
        projected["retry_attempt"] = retry_attempt
    model = source.get("model")
    if model == OPENAI_MODEL:
        projected["model"] = model
    execution_mode = source.get("execution_mode")
    if isinstance(execution_mode, str) and execution_mode in _PUBLIC_EXECUTION_MODES:
        projected["execution_mode"] = execution_mode
    timeout_profile = source.get("timeout_profile")
    if isinstance(timeout_profile, str) and timeout_profile in _PUBLIC_TIMEOUT_PROFILES:
        projected["timeout_profile"] = timeout_profile

    effective_request_id = request_id if request_id is not None else source.get("request_id")
    if isinstance(effective_request_id, str) and re.fullmatch(
        r"[A-Za-z0-9_.:\-]{1,160}",
        effective_request_id,
    ):
        projected["request_id"] = effective_request_id
    # ``details`` is deliberately absent. It is the legacy free-text channel
    # through which OCR and provider bodies reached processing/job responses.
    return projected


def project_public_job_error(
    error_payload: Any,
    *,
    default_code: str = "processing_error",
    request_id: str | None = None,
) -> dict[str, Any]:
    """Apply the narrower, schema-closed terminal job error projection."""

    projected = project_public_error(
        error_payload,
        default_code=default_code,
        request_id=request_id,
    )
    allowed_fields = {
        "code",
        "message",
        "stage",
        "type",
        "upstream_service",
        "request_id",
        "failure_category",
        "retryable",
    }
    return {key: value for key, value in projected.items() if key in allowed_fields}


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
        # Do not attach raw identifiers to LogRecord objects: alternate handlers
        # must be as closed as the default JSON formatter.
        "request_id": "-",
        "client_id": "-",
        "method": method or getattr(request, "method", None) or request_method_ctx.get(),
        "route": _safe_log_route(
            route
            or getattr(getattr(request, "url", None), "path", None)
            or request_path_ctx.get()
        ),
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
    safe_code = public_error_code(code, default=error_code_for_status(status_code))
    payload: dict[str, Any] = {
        "error": {
            "code": safe_code,
            "message": public_error_message(safe_code, message),
            "request_id": request_id,
        }
    }
    metadata = project_public_error(
        {
            "code": safe_code,
            "message": payload["error"]["message"],
            "stage": stage,
            "upstream_service": upstream_service,
            "type": error_type,
        },
        default_code=safe_code,
    )
    payload["error"].update(
        {key: value for key, value in metadata.items() if key not in {"code", "message"}}
    )
    if extra_error_fields:
        metadata = project_public_error(
            {"code": safe_code, "message": payload["error"]["message"], **extra_error_fields},
            default_code=safe_code,
        )
        payload["error"].update(
            {key: value for key, value in metadata.items() if key not in {"code", "message", "request_id"}}
        )
    return JSONResponse(status_code=status_code, content=payload, headers={"X-Request-ID": request_id})


def get_request_id_from_state(request: Request) -> str:
    return getattr(request.state, "request_id", request_id_ctx.get())


def error_code_for_status(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        409: "conflict",
        413: "payload_too_large",
        415: "unsupported_media_type",
        408: "request_timeout",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_server_error",
        502: "upstream_error",
        503: "upstream_unavailable",
        504: "upstream_timeout",
    }.get(status_code, "http_error")
