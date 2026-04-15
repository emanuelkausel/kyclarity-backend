"""KYClarity backend entrypoint and orchestration layer.

This module wires together upload validation, document ingestion, OpenAI
structured extraction, post-processing, and deterministic UBO analysis. The
domain-specific parsing lives in helper modules, while this file keeps the
request lifecycle and operational safeguards visible in one place.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import time
import uuid
import zipfile
from typing import Any
from xml.etree import ElementTree as ET

import pdfplumber
import pytesseract
from fastapi import File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pdf2image import convert_from_bytes
from PIL import Image, ImageOps
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware

# Shared domain heuristics live outside this file so the entrypoint can focus
# on orchestration instead of hard-coded legal-form tables.
from config.jurisdictions import strip_person_titles
from parsers import share_capital as share_capital_parser
from schemas import Entity, FinalUBOResult

from config.runtime import *  # noqa: F401,F403 - compatibility facade re-exports runtime settings and dataclasses
from domain.entity_utils import *  # noqa: F401,F403 - compatibility facade for stable ID and entity merge helpers
from domain.logging_utils import *  # noqa: F401,F403 - compatibility facade for handlers and structured logging
from domain.normalization import *  # noqa: F401,F403 - compatibility facade for pure name and endpoint normalization helpers
from domain.privacy import *  # noqa: F401,F403 - compatibility facade for privacy boundaries
from domain.deduplication import *  # noqa: F401,F403 - compatibility facade for semantic dedupe helpers
from domain.reference_resolution import *  # noqa: F401,F403 - compatibility facade for alias lookup and endpoint resolution
from domain.relationship_resolution import *  # noqa: F401,F403 - compatibility facade for graph repair helpers
from domain.target_resolution import *  # noqa: F401,F403 - compatibility facade for target selection helpers
from services.cache_service import *  # noqa: F401,F403 - compatibility facade for short-lived extraction caching
from services.extraction_service import *  # noqa: F401,F403 - compatibility facade for extraction orchestration
from services.ingestion_service import *  # noqa: F401,F403 - compatibility facade for ingestion/routing helpers
from services.job_service import *  # noqa: F401,F403 - compatibility facade for async job state helpers
from services.auth_service import *  # noqa: F401,F403 - compatibility facade for scoped auth helpers
from services.openai_service import *  # noqa: F401,F403 - compatibility facade for upstream client helpers
from services.parser_service import *  # noqa: F401,F403 - compatibility facade for parser-first register extraction helpers
from services.postprocess_service import *  # noqa: F401,F403 - compatibility facade for final payload assembly
from services.relationship_service import *  # noqa: F401,F403 - compatibility facade for relationship graph normalization helpers
from services.routing_service import *  # noqa: F401,F403 - compatibility facade for extraction strategy helpers
from services.upload_service import *  # noqa: F401,F403 - compatibility facade for upload validation helpers
from services.ubo_service import *  # noqa: F401,F403 - compatibility facade for deterministic UBO derivation


def build_job_error_payload(exc: Exception) -> dict[str, Any]:
    error_payload: dict[str, Any] = {
        "code": "processing_error",
        "message": "Document processing failed.",
        "request_id": request_id_ctx.get(),
    }
    if isinstance(exc, UpstreamServiceError):
        error_payload.update(
            {
                "code": "upstream_error",
                "message": str(exc.detail),
                "stage": "entity_extraction",
                "type": exc.error_kind,
                "upstream_service": exc.upstream_service,
            }
        )
        public_details = public_error_details(exc.details)
        error_payload["details"] = public_details or str(exc.detail)
    elif isinstance(exc, asyncio.TimeoutError):
        error_payload.update(
            {
                "message": "Document processing timed out.",
                "type": "timeout",
                "details": "Background processing exceeded the allowed execution window.",
            }
        )
    elif isinstance(exc, HTTPException):
        error_payload.update(
            {
                "message": str(exc.detail),
                "type": "upstream_timeout" if exc.status_code == 504 else "http_error",
                "details": str(exc.detail),
            }
        )
    else:
        error_payload.update({"type": exc.__class__.__name__, "details": str(exc)})
    return error_payload


def privacy_transform_text_for_upstream(text: str) -> str:
    """Apply optional minimization/pseudonymization before upstream model calls.

    The hook is intentionally conservative. By default it only strips
    unnecessary provenance fields such as filenames; stronger pseudonymization
    is opt-in because it can reduce extraction quality on registry documents.
    """

    transformed = text or ""
    # Filenames are rarely required for extraction quality, but they can be
    # customer-identifying metadata. Strip them before every upstream call.
    transformed = re.sub(r"(?im)^\s*-\s*source_files?:\s*.*$", "", transformed)
    transformed = re.sub(r"(?im)^\s*-\s*source_file:\s*.*$", "", transformed)
    transformed = re.sub(r"\[source_file=[^\]]+\s+", "[", transformed)
    if PRIVACY_ENABLE_PSEUDONYMIZATION:
        transformed = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[DATE]", transformed)
        transformed = re.sub(r"\bFN\s*\d+[A-Za-z]?\b", "[REGISTRATION]", transformed, flags=re.I)
        transformed = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", transformed)
    transformed = re.sub(r"\n{3,}", "\n\n", transformed)
    return transformed


def validate_runtime_configuration() -> None:
    try:
        validate_auth_configuration()
    except RuntimeError as exc:
        msg = str(exc)
        if is_production_environment():
            log_event(logging.CRITICAL, msg, step="startup", status="failed")
            raise RuntimeError(msg)
        log_event(logging.WARNING, msg, step="startup", status="degraded")

    log_event(
        logging.INFO,
        f"OpenAI request configuration active (model={OPENAI_MODEL}, service_tier={OPENAI_SERVICE_TIER})",
        step="startup",
        status="ready",
    )


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request-scoped metadata so logs and error responses stay correlated."""

    async def dispatch(self, request: Request, call_next):
        purge_expired_jobs()
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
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


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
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


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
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


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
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


def _extract_message_content(response: Any) -> str:
    if getattr(response, "output_text", None):
        return response.output_text
    try:
        output_items = getattr(response, "output", []) or []
        for item in output_items:
            if getattr(item, "type", None) == "message":
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", None) in {"output_text", "text"}:
                        text = getattr(content, "text", None)
                        if text:
                            return text
        raise ValueError("Upstream response missing text output")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Upstream response missing text output") from exc


def build_json_schema(schema_model: type[BaseModel], schema_name: str) -> dict[str, Any]:
    def make_openai_strict_schema(node: Any) -> Any:
        if isinstance(node, dict):
            transformed = {key: make_openai_strict_schema(value) for key, value in node.items() if key != "default"}
            if transformed.get("type") == "object":
                properties = transformed.get("properties", {})
                transformed["required"] = list(properties.keys())
                transformed.setdefault("additionalProperties", False)
            return transformed
        if isinstance(node, list):
            return [make_openai_strict_schema(item) for item in node]
        return node

    return {
        "type": "json_schema",
        "name": schema_name,
        "schema": make_openai_strict_schema(schema_model.model_json_schema()),
        "strict": True,
    }


# ---------------------------------------------------------------------------
# Async job endpoints
# ---------------------------------------------------------------------------
#
# These endpoints exist to avoid platform/gateway timeouts on long-running
# document processing. The jobs stay in memory only briefly and are minimized
# before retention.
#
async def process_extraction_job(job_id: str, file_payloads: list[UploadedFilePayload], request_id: str) -> None:
    """Run one asynchronous extraction job to completion and persist a terminal state."""

    request_token = request_id_ctx.set(request_id)
    method_token = request_method_ctx.set("JOB")
    path_token = request_path_ctx.set(f"/jobs/{job_id}")
    job = extraction_jobs[job_id]
    client_token = auth_client_ctx.set(job.client_id)
    try:
        update_job(job, status="processing")
        payload = await asyncio.wait_for(
            extract_payload_from_uploads(file_payloads),
            timeout=JOB_PROCESSING_TIMEOUT_SECONDS,
        )
        update_job(job, status="completed", result=payload)
        log_event(logging.INFO, f"Job {job_id} completed", step="job", status="completed")
    except asyncio.TimeoutError:
        error_payload = {
            "stage": "pipeline",
            "upstream_service": "pipeline",
            "type": "timeout",
            "details": f"Job exceeded {JOB_PROCESSING_TIMEOUT_SECONDS} seconds.",
            "request_id": request_id,
        }
        update_job(job, status="timed_out", last_error=error_payload)
        log_event(logging.ERROR, f"Job {job_id} timed out", step="job", status="failed", details=error_payload["details"])
    except Exception as exc:
        error_payload = build_job_error_payload(exc)
        terminal_status = "timed_out" if isinstance(exc, HTTPException) and exc.status_code == 504 else "failed"
        update_job(job, status=terminal_status, last_error=error_payload)
        log_event(
            logging.ERROR,
            f"Job {job_id} failed",
            step="job",
            status="failed",
            error_type=type(exc).__name__,
            details=error_payload["details"],
            exc_info=True,
        )
    finally:
        clear_uploaded_file_payloads(file_payloads)
        auth_client_ctx.reset(client_token)
        request_id_ctx.reset(request_token)
        request_method_ctx.reset(method_token)
        request_path_ctx.reset(path_token)


async def create_job(request: Request, files: list[UploadFile] = File(...)):
    purge_expired_jobs()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    request_id = get_request_id_from_state(request)
    principal = getattr(request.state, "auth_principal", None)
    if principal is None:
        raise HTTPException(status_code=500, detail="Authenticated client context missing.")
    enforce_concurrent_job_limit(principal, request=request)

    existing_job_id = request_id_job_index.get((principal.client_id, request_id))
    if existing_job_id and existing_job_id in extraction_jobs:
        return JSONResponse(serialize_job(extraction_jobs[existing_job_id]), status_code=200)

    file_payloads: list[UploadedFilePayload] = []
    filenames: list[str] = []
    for uploaded_file in files:
        raw = await read_upload_bytes(uploaded_file)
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

    job_id = str(uuid.uuid4())
    now = utc_now_iso()
    job = ExtractionJob(
        job_id=job_id,
        client_id=principal.client_id,
        request_id=request_id,
        status="queued",
        created_at=now,
        updated_at=now,
        files=filenames,
    )
    extraction_jobs[job_id] = job
    request_id_job_index[(principal.client_id, request_id)] = job_id
    log_event(
        logging.INFO,
        "Extraction job accepted",
        step="job",
        status="accepted",
        request=request,
        client_id=principal.client_id,
        details={"job_id": job_id, "file_count": len(files)},
    )
    asyncio.create_task(process_extraction_job(job_id, file_payloads, request_id))
    return JSONResponse(serialize_job(job), status_code=202, headers={REQUEST_ID_HEADER: request_id})


async def get_job(request: Request, job_id: str):
    purge_expired_jobs()
    job = extraction_jobs.get(job_id)
    if job is None:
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
            client_id=principal.client_id,
            response_status=403,
            details={"job_id": job_id},
        )
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another client's job.")
    return JSONResponse(serialize_job(job), headers={REQUEST_ID_HEADER: job.request_id})


def upstream_health() -> dict[str, Any]:
    """Report local upstream readiness without adding a live dependency probe.

    The endpoint is meant for operational diagnostics during incidents. It
    distinguishes configuration issues from the local circuit-breaker state so
    callers can tell "missing key" apart from "temporarily backing off".
    """

    openai_state = dict(upstream_health_state["openai"])
    configured = bool(os.getenv("OPENAI_API_KEY"))
    circuit_open = False
    last_failure_at = openai_state.get("last_failure_at")
    if last_failure_at and openai_state.get("consecutive_failures", 0) >= UPSTREAM_FAILURE_THRESHOLD:
        circuit_open = (time.time() - last_failure_at) <= UPSTREAM_CIRCUIT_OPEN_SECONDS
    reachable = None if not configured else (False if circuit_open else bool(openai_state.get("reachable", True)))
    public_state = {
        "configured": configured,
        "reachable": reachable,
        "circuit_open": circuit_open,
    }
    if HEALTH_DETAILS_ENABLED:
        public_state.update(
            {
                "consecutive_failures": openai_state.get("consecutive_failures"),
                "last_error_type": openai_state.get("last_error_type"),
                "last_status_code": openai_state.get("last_status_code"),
                "last_failure_at": openai_state.get("last_failure_at"),
            }
        )
    return {
        "status": "ok" if configured and not circuit_open else "degraded",
        "upstreams": {"openai": public_state},
    }


async def debug_pipeline(stage: str = "ingestion", files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    uploaded_file = files[0]
    raw = await read_upload_bytes(uploaded_file)
    validate_upload(uploaded_file, raw)
    filename = uploaded_file.filename or ""
    content_type = (uploaded_file.content_type or "").lower()
    plan = route_uploaded_file(raw, filename, content_type)
    split_plans = split_plan_for_operational_classes(plan)
    filtered_segments = plan.relevant_segments or plan.segments
    if stage != "ingestion" and any(operational_class_for_document_class(split_plan.document_class) == "identity" for split_plan in split_plans):
        raise HTTPException(status_code=403, detail="Identity-document debug extraction stages are disabled.")

    if stage == "ingestion":
        return {
            "stage": "ingestion",
            "pipeline": plan.pipeline,
            "segment_count": len(plan.segments),
            "relevant_segment_count": len(filtered_segments),
            "visual_pages": len(plan.visual_pages),
            "split_document_classes": [split_plan.document_class for split_plan in split_plans],
        }
    if stage == "llm_extraction":
        result = (
            await process_single_document_call(filtered_segments, plan.visual_pages)
            if plan.pipeline in {"vision", "hybrid"}
            else await process_single_document_call(filtered_segments)
        )
        return {
            "stage": "llm_extraction",
            "entities": [entity.model_dump(mode="json") for entity in result.entities],
            "relationships": [relationship.model_dump(mode="json") for relationship in result.relationships],
            "ambiguities": result.ambiguities,
        }
    if stage == "post_processing":
        result = (
            await process_single_document_call(filtered_segments, plan.visual_pages)
            if plan.pipeline in {"vision", "hybrid"}
            else await process_single_document_call(filtered_segments)
        )
        final_output = post_process_final_output(
            FinalUBOResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in result.entities],
                    "relationships": [relationship.model_dump(mode="json") for relationship in result.relationships],
                    "ubo_analysis": {
                        "target_entity": None,
                        "methodology_version": "python-ubo-engine-v2",
                        "ubo_list": [],
                        "ownership_ubos": [],
                        "foundation_ubos": [],
                        "control_ubos": [],
                        "fallback_ubos": [],
                        "chains": [],
                        "notes": [],
                        "unresolved_ambiguities": result.ambiguities,
                    },
                }
            ),
            plan.segments,
            result.ambiguities,
        )
        return {"stage": "post_processing", "payload": build_response_payload(final_output)}
    raise HTTPException(status_code=400, detail="Unsupported debug stage.")


def root():
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
