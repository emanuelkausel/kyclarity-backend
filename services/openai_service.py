"""OpenAI client helpers, retry metadata, and upstream circuit state."""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any

from fastapi import HTTPException
from openai import APIStatusError, OpenAI, OpenAIError

from config.runtime import (
    OPENAI_MAX_BASE64_BYTES,
    OPENAI_MAX_IMAGE_COUNT,
    OPENAI_MAX_TOTAL_PAYLOAD_BYTES,
    OPENAI_RETRY_BACKOFF_SECONDS,
    OPENAI_RETRY_JITTER_SECONDS,
    OPENAI_MODEL,
    OPENAI_TIMEOUT_SECONDS,
    REQUEST_ID_HEADER,
    UPSTREAM_CIRCUIT_OPEN_SECONDS,
    UPSTREAM_FAILURE_THRESHOLD,
)
from domain.logging_utils import log_event
from domain.privacy import sanitize_text_for_logs
from services.cache_service import extract_base64_bytes_from_data_url

_openai_client: OpenAI | None = None


def get_openai_client() -> OpenAI:
    """Lazily build the upstream client so process startup never depends on the OpenAI key.

    The backend must be able to boot, serve health endpoints, and report a
    degraded configuration state even when the OpenAI credential is absent.
    Eager client construction at import time turns a recoverable config issue
    into a hard process crash during deploy.
    """

    global _openai_client
    if _openai_client is not None:
        return _openai_client

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise OpenAIError("OPENAI_API_KEY environment variable is required for upstream extraction.")

    _openai_client = OpenAI(api_key=api_key)
    return _openai_client


class _LazyOpenAIClientProxy:
    """Keep backward-compatible `client.responses.create` access without eager initialization."""

    def __getattr__(self, name: str) -> Any:
        return getattr(get_openai_client(), name)


client = _LazyOpenAIClientProxy()

FAILURE_CATEGORY_AVAILABILITY = "availability_failure"
FAILURE_CATEGORY_TIMEOUT = "timeout"
FAILURE_CATEGORY_RATE_LIMIT = "rate_limit"
FAILURE_CATEGORY_PROVIDER_TRANSIENT = "transient_provider_error"
FAILURE_CATEGORY_MALFORMED_RESPONSE = "malformed_response"
FAILURE_CATEGORY_CONTENT = "content_insufficiency"
FAILURE_CATEGORY_MINIMIZATION = "minimization_starvation"
FAILURE_CATEGORY_PREPROCESSING = "local_preprocessing_failure"
FAILURE_CATEGORY_UNKNOWN = "unknown_failure"

upstream_health_state: dict[str, dict[str, Any]] = defaultdict(
    lambda: {
        "reachable": True,
        "consecutive_failures": 0,
        "last_error_type": None,
        "last_error_message": None,
        "last_status_code": None,
        "last_failure_at": None,
    }
)


class UpstreamServiceError(HTTPException):
    """Structured upstream failure used across handlers and partial fallbacks."""

    def __init__(
        self,
        *,
        status_code: int,
        message: str,
        stage: str,
        upstream_service: str,
        error_kind: str,
        details: str,
        upstream_status_code: int | None = None,
        model: str | None = None,
        retry_attempt: int | None = None,
        failure_category: str = FAILURE_CATEGORY_UNKNOWN,
        retryable: bool = False,
        execution_mode: str | None = None,
        timeout_profile: str | None = None,
        partial_result: Any | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.stage = stage
        self.upstream_service = upstream_service
        self.error_kind = error_kind
        self.details = details
        self.upstream_status_code = upstream_status_code
        self.model = model
        self.retry_attempt = retry_attempt
        self.failure_category = failure_category
        self.retryable = retryable
        self.execution_mode = execution_mode
        self.timeout_profile = timeout_profile
        self.partial_result = partial_result


def sanitize_upstream_details(raw: Any) -> str:
    if raw is None:
        return ""
    return sanitize_text_for_logs(raw, max_length=400)


def calculate_retry_delay(attempt: int) -> float:
    base_delay = OPENAI_RETRY_BACKOFF_SECONDS * (2 ** max(attempt - 1, 0))
    jitter = random.uniform(0.0, OPENAI_RETRY_JITTER_SECONDS)
    return base_delay + jitter


def extract_upstream_error_details(exc: APIStatusError) -> tuple[int, str]:
    status_code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", 502)
    error_body = ""
    if getattr(exc, "response", None) is not None:
        try:
            error_body = exc.response.text
        except Exception:
            try:
                error_body = str(exc.response.json())
            except Exception:
                error_body = ""
    message = error_body or str(exc)
    return status_code, sanitize_upstream_details(message)


def enforce_multimodal_guardrails(
    visual_pages: list[Any],
    *,
    stage: str = "multimodal_guardrails",
    request_id: str | None = None,
    route: str | None = None,
    max_visual_pages_in_call: int | None = None,
    text_input: str | None = None,
) -> None:
    main_module = sys.modules.get("main")
    max_image_count = getattr(main_module, "OPENAI_MAX_IMAGE_COUNT", OPENAI_MAX_IMAGE_COUNT)
    max_base64_bytes = getattr(main_module, "OPENAI_MAX_BASE64_BYTES", OPENAI_MAX_BASE64_BYTES)
    max_total_payload_bytes = getattr(main_module, "OPENAI_MAX_TOTAL_PAYLOAD_BYTES", OPENAI_MAX_TOTAL_PAYLOAD_BYTES)

    if max_visual_pages_in_call is not None and len(visual_pages) > max_visual_pages_in_call:
        del visual_pages[max_visual_pages_in_call:]
    image_count = len(visual_pages)
    if image_count > max_image_count:
        raise HTTPException(status_code=413, detail=f"Too many images for {stage}.")

    base64_sizes = [extract_base64_bytes_from_data_url(page.data_url) for page in visual_pages]
    total_bytes = sum(base64_sizes)
    if any(size > max_base64_bytes for size in base64_sizes):
        raise HTTPException(status_code=413, detail=f"Image payload too large for {stage}.")
    if total_bytes > max_total_payload_bytes:
        raise HTTPException(status_code=413, detail=f"Combined image payload too large for {stage}.")

    log_event(
        logging.INFO,
        "Multimodal payload guardrails passed",
        step=stage,
        status="ok",
        request_id=request_id,
        route=route,
        payload_size=total_bytes,
        details={"image_count": image_count},
    )


def mark_upstream_success(upstream_service: str) -> None:
    state = upstream_health_state[upstream_service]
    state["reachable"] = True
    state["consecutive_failures"] = 0
    state["last_error_type"] = None
    state["last_error_message"] = None
    state["last_status_code"] = None
    state["last_failure_at"] = None


def mark_upstream_failure(
    upstream_service: str,
    *,
    error_type: str,
    message: str,
    status_code: int | None = None,
) -> None:
    state = upstream_health_state[upstream_service]
    state["consecutive_failures"] += 1
    state["last_error_type"] = error_type
    state["last_error_message"] = sanitize_upstream_details(message)
    state["last_status_code"] = status_code
    state["last_failure_at"] = time.time()
    if state["consecutive_failures"] >= UPSTREAM_FAILURE_THRESHOLD:
        state["reachable"] = False


def ensure_upstream_ready(upstream_service: str, *, stage: str) -> None:
    state = upstream_health_state[upstream_service]
    if state["reachable"]:
        return
    last_failure_at = state.get("last_failure_at")
    if last_failure_at and time.time() - last_failure_at >= UPSTREAM_CIRCUIT_OPEN_SECONDS:
        state["reachable"] = True
        state["consecutive_failures"] = 0
        return
    raise UpstreamServiceError(
        status_code=503,
        message="Upstream service unavailable.",
        stage=stage,
        upstream_service=upstream_service,
        error_kind="circuit_open",
        details=state.get("last_error_message") or "Circuit breaker open",
        upstream_status_code=state.get("last_status_code"),
        model=OPENAI_MODEL,
    )


def serialize_processing_error(exc: Exception, *, default_stage: str) -> dict[str, Any]:
    if isinstance(exc, UpstreamServiceError):
        return {
            "code": "upstream_error",
            "message": str(exc.detail),
            # Keep internal upstream stage names out of the public payload unless the
            # caller explicitly wants to surface that boundary.
            "stage": default_stage,
            "type": exc.error_kind,
            "upstream_service": exc.upstream_service,
            "details": exc.details,
            "upstream_status_code": exc.upstream_status_code,
            "model": exc.model,
            "retry_attempt": exc.retry_attempt,
            "failure_category": exc.failure_category,
            "retryable": exc.retryable,
            "execution_mode": exc.execution_mode,
            "timeout_profile": exc.timeout_profile,
        }
    if isinstance(exc, HTTPException):
        return {
            "code": "processing_error",
            "message": str(exc.detail),
            "stage": default_stage,
            "type": "http_error",
            "failure_category": FAILURE_CATEGORY_UNKNOWN,
            "retryable": False,
        }
    return {
        "code": "processing_error",
        "message": "Document processing failed.",
        "stage": default_stage,
        "type": exc.__class__.__name__,
        "failure_category": FAILURE_CATEGORY_UNKNOWN,
        "retryable": False,
    }


def get_api_key() -> str:
    api_key = os.getenv("KYCLARITY_API_KEY")
    if not api_key:
        raise RuntimeError("KYCLARITY_API_KEY environment variable is required.")
    return api_key


def is_production_environment() -> bool:
    return os.getenv("RENDER", "").strip().lower() == "true" or os.getenv("ENV", "").strip().lower() in {
        "production",
        "staging",
    }
