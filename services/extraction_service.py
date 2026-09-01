"""Extraction orchestration and upstream call helpers.

This module contains the heaviest request-local execution path of the backend:
prompt construction, upstream retries, chunking, multimodal batching, and the
full upload-to-payload extraction flow. The backend facade re-exports these
helpers to preserve compatibility while reducing monolithic file size.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from typing import Any

from fastapi import HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError
from pydantic import BaseModel, ValidationError

from config.runtime import (
    CHUNK_CHAR_LIMIT,
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    DocumentChunk,
    HYBRID_EXTRACTION_PROMPT,
    MAX_VISUAL_PAGES_HYBRID,
    MAX_VISUAL_PAGES_PER_CALL,
    MAX_VISUAL_PAGES_PER_CALL_VISION,
    MAX_VISUAL_PAGES_VISION,
    OPENAI_ENABLE_PROMPT_CACHING,
    OPENAI_INCLUDE_SOURCE_METADATA,
    OPENAI_MAX_IMAGE_COUNT,
    OPENAI_MAX_RETRIES,
    OPENAI_MODEL,
    OPENAI_PROMPT_CACHE_RETENTION,
    OPENAI_SERVICE_TIER,
    OPENAI_TIMEOUT_SECONDS,
    PARALLEL_LLM_CALLS,
    REQUEST_ID_HEADER,
    TEXT_EXTRACTION_PROMPT,
    UploadedFilePayload,
    VISION_EXTRACTION_PROMPT,
    request_id_ctx,
)
from domain.deduplication import (
    deduplicate_entities,
    deduplicate_relationships,
    merge_entities,
    merge_relationships,
    normalize_entity,
    normalize_relationship,
)
from domain.logging_utils import log_event
from domain.privacy import clear_document_segments, clear_uploaded_file_payloads, clear_visual_pages, privacy_transform_text_for_upstream
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship
from services.cache_service import (
    build_extraction_cache_key,
    estimate_payload_size,
    get_cached_extraction_result,
    store_cached_extraction_result,
)
from services.chart_extraction_service import assess_chart_routing, build_local_chart_extraction
from services.ingestion_service import route_uploaded_file
from services.job_service import purge_expired_jobs
from services.openai_service import (
    FAILURE_CATEGORY_AVAILABILITY,
    FAILURE_CATEGORY_CONTENT,
    FAILURE_CATEGORY_MALFORMED_RESPONSE,
    FAILURE_CATEGORY_MINIMIZATION,
    FAILURE_CATEGORY_PREPROCESSING,
    FAILURE_CATEGORY_PROVIDER_TRANSIENT,
    FAILURE_CATEGORY_RATE_LIMIT,
    FAILURE_CATEGORY_TIMEOUT,
    UpstreamServiceError,
    calculate_retry_delay,
    client,
    enforce_multimodal_guardrails,
    ensure_upstream_ready,
    extract_upstream_error_details,
    mark_upstream_failure,
    mark_upstream_success,
    serialize_processing_error,
)
from services.postprocess_service import build_fast_chart_partial_output, build_response_payload, post_process_final_output
from services.postprocess_service import build_identity_response_payload
from services.registry.reconciliation import maybe_attach_registry_check
from services.routing_service import (
    adaptive_chunk_segments,
    build_deterministic_document_facts,
    build_single_call_input,
    choose_processing_strategy,
    operational_class_for_document_class,
    prepare_segments_for_llm,
    prepare_visual_pages_for_llm,
    should_deescalate_hybrid_to_text,
    single_call_payload_too_large,
    split_plan_for_operational_classes,
)
from services.upload_service import read_upload_bytes, validate_upload


def _build_upstream_task_profile(
    *,
    pipeline: str,
    strategy: str,
    has_visual_pages: bool,
    document_class: str | None = None,
) -> dict[str, Any]:
    """Tune retries/timeouts by task shape instead of one global upstream policy."""

    if has_visual_pages:
        if document_class == "organigram_or_structure_chart":
            # Dense ownership charts are the one case where a slightly larger
            # async-only timeout budget is justified. We keep the scope narrow
            # so ordinary multimodal traffic does not silently slow down.
            return {
                "timeout_seconds": max(OPENAI_TIMEOUT_SECONDS, 140),
                "max_transport_retries": 1,
                "max_validation_retries": 0,
                "timeout_profile": "multimodal_chart_async",
                "execution_mode": "sequential_chart_tiles",
            }
        return {
            "timeout_seconds": max(OPENAI_TIMEOUT_SECONDS, 90),
            "max_transport_retries": 1,
            "max_validation_retries": 0,
            "timeout_profile": "multimodal_conservative",
            "execution_mode": "sequential_multimodal" if strategy == "single_call" else "grouped_multimodal",
        }
    if strategy == "chunked":
        return {
            "timeout_seconds": min(max(OPENAI_TIMEOUT_SECONDS, 45), 75),
            "max_transport_retries": 1,
            "max_validation_retries": 1,
            "timeout_profile": "chunked_text",
            "execution_mode": "bounded_parallel_chunks",
        }
    return {
        "timeout_seconds": min(max(OPENAI_TIMEOUT_SECONDS, 45), 75),
        "max_transport_retries": OPENAI_MAX_RETRIES,
        "max_validation_retries": 1,
        "timeout_profile": "single_text",
        "execution_mode": "single_call",
    }


def _build_local_processing_error(
    *,
    error_type: str,
    message: str,
    stage: str,
    failure_category: str,
    execution_mode: str | None = None,
    timeout_profile: str | None = None,
) -> dict[str, Any]:
    return {
        "code": "processing_error",
        "message": message,
        "stage": stage,
        "type": error_type,
        "failure_category": failure_category,
        "retryable": False,
        "execution_mode": execution_mode,
        "timeout_profile": timeout_profile,
    }


def _merge_chunk_results(results: list[ChunkExtractionResult]) -> ChunkExtractionResult:
    return ChunkExtractionResult(
        entities=[entity for result in results for entity in result.entities],
        relationships=[relationship for result in results for relationship in result.relationships],
        ambiguities=[ambiguity for result in results for ambiguity in result.ambiguities],
    )


def _append_partial_result(
    *,
    result: ChunkExtractionResult | None,
    deterministic_result: ChunkExtractionResult | None,
    operational_class: str,
    corporate_results: list[ChunkExtractionResult],
    other_results: list[ChunkExtractionResult],
    identity_results: list[ChunkExtractionResult],
) -> None:
    combined_result = result
    if deterministic_result is not None and combined_result is not None:
        combined_result = ChunkExtractionResult.model_validate(
            {
                "entities": [
                    *[entity.model_dump(mode="json") for entity in deterministic_result.entities],
                    *[entity.model_dump(mode="json") for entity in combined_result.entities],
                ],
                "relationships": [
                    *[relationship.model_dump(mode="json") for relationship in deterministic_result.relationships],
                    *[relationship.model_dump(mode="json") for relationship in combined_result.relationships],
                ],
                "ambiguities": [*deterministic_result.ambiguities, *combined_result.ambiguities],
            }
        )
    elif combined_result is None:
        combined_result = deterministic_result

    if combined_result is None:
        return
    if operational_class == "identity":
        identity_results.append(combined_result)
    elif operational_class == "corporate":
        corporate_results.append(combined_result)
    else:
        other_results.append(combined_result)


def _include_source_metadata() -> bool:
    main_module = sys.modules.get("main")
    return getattr(main_module, "OPENAI_INCLUDE_SOURCE_METADATA", OPENAI_INCLUDE_SOURCE_METADATA)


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
            transformed = {
                key: make_openai_strict_schema(value) for key, value in node.items() if key != "default"
            }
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


def call_openai_structured(
    *,
    instructions: str,
    input_payload: Any,
    schema_model: type[BaseModel],
    schema_name: str,
    step: str,
    timeout_seconds: float = OPENAI_TIMEOUT_SECONDS,
    max_transport_retries: int = OPENAI_MAX_RETRIES,
    timeout_profile: str = "compatibility_default",
    execution_mode: str = "direct",
) -> str:
    """Perform one structured Responses API call with retry/backoff and rich diagnostics."""

    upstream_service = "openai"
    ensure_upstream_ready(upstream_service, stage=step)
    payload_size = estimate_payload_size(input_payload)
    last_exc: Exception | None = None

    for attempt in range(max_transport_retries + 1):
        started = time.perf_counter()
        try:
            request_kwargs = {
                "model": OPENAI_MODEL,
                "service_tier": OPENAI_SERVICE_TIER,
                "temperature": 0,
                "timeout": timeout_seconds,
                "instructions": instructions,
                "input": input_payload,
                "text": {"format": build_json_schema(schema_model, schema_name)},
                # Privacy-sensitive KYC documents must not be retained by the
                # upstream API as stored response artifacts.
                "store": False,
            }
            if OPENAI_ENABLE_PROMPT_CACHING:
                request_kwargs["prompt_cache_key"] = f"kyclarity:{step}:{OPENAI_MODEL}"
                request_kwargs["prompt_cache_retention"] = OPENAI_PROMPT_CACHE_RETENTION
            response = client.responses.create(**request_kwargs)
            raw = _extract_message_content(response)
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_success(upstream_service)
            log_event(
                logging.INFO,
                f"Upstream call succeeded (model={OPENAI_MODEL}, service_tier={OPENAI_SERVICE_TIER})",
                step=step,
                status="ok",
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=200,
                attempt=attempt + 1,
                details={"timeout_profile": timeout_profile, "execution_mode": execution_mode},
            )
            return raw
        except APITimeoutError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI request timed out.",
                status_code=504,
            )
            log_event(
                logging.ERROR,
                "Upstream timeout",
                step=step,
                status="retrying" if attempt < max_transport_retries else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=504,
                attempt=attempt + 1,
                details="OpenAI request timed out.",
                exc_info=True,
            )
            if attempt < max_transport_retries:
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=504,
                message="Upstream timeout during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="timeout",
                details="OpenAI request timed out.",
                upstream_status_code=504,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
                failure_category=FAILURE_CATEGORY_TIMEOUT,
                retryable=False,
                execution_mode=execution_mode,
                timeout_profile=timeout_profile,
            ) from exc
        except APIConnectionError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI connection error.",
                status_code=503,
            )
            log_event(
                logging.ERROR,
                "Upstream connection failure",
                step=step,
                status="retrying" if attempt < max_transport_retries else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=503,
                attempt=attempt + 1,
                details="OpenAI connection error.",
                exc_info=True,
            )
            if attempt < max_transport_retries:
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=503,
                message="Upstream connection error during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details="OpenAI connection error.",
                upstream_status_code=503,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
                failure_category=FAILURE_CATEGORY_AVAILABILITY,
                retryable=True,
                execution_mode=execution_mode,
                timeout_profile=timeout_profile,
            ) from exc
        except APIStatusError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            status_code, upstream_details = extract_upstream_error_details(exc)
            is_rate_limited = status_code == 429
            details = (
                f"OpenAI returned status {status_code} "
                f"(model={OPENAI_MODEL}, attempt={attempt + 1}, stage={step}): "
                f"{upstream_details or 'No body returned.'}"
            )
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=status_code,
            )
            log_event(
                logging.ERROR,
                f"Upstream returned status {status_code}",
                step=step,
                status=(
                    "retrying"
                    if attempt < max_transport_retries and (status_code >= 500 or is_rate_limited)
                    else "failed"
                ),
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=status_code,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            if attempt < max_transport_retries and (status_code >= 500 or is_rate_limited):
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=429 if is_rate_limited else 502,
                message=(
                    "Upstream rate limit reached during document analysis."
                    if is_rate_limited
                    else "Upstream service returned an error."
                ),
                stage=step,
                upstream_service=upstream_service,
                error_kind="rate_limit" if is_rate_limited else ("invalid_response" if status_code < 500 else "connection"),
                details=details,
                upstream_status_code=status_code,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
                failure_category=(
                    FAILURE_CATEGORY_RATE_LIMIT
                    if is_rate_limited
                    else (FAILURE_CATEGORY_PROVIDER_TRANSIENT if status_code >= 500 else FAILURE_CATEGORY_MALFORMED_RESPONSE)
                ),
                retryable=is_rate_limited or status_code >= 500,
                execution_mode=execution_mode,
                timeout_profile=timeout_profile,
            ) from exc
        except OpenAIError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = "Unexpected OpenAI SDK error."
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            log_event(
                logging.ERROR,
                "Unexpected upstream error",
                step=step,
                status="failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=502,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            raise UpstreamServiceError(
                status_code=502,
                message="Unexpected upstream service error.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details=details,
                upstream_status_code=502,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
                failure_category=FAILURE_CATEGORY_PROVIDER_TRANSIENT,
                retryable=False,
                execution_mode=execution_mode,
                timeout_profile=timeout_profile,
            ) from exc
        except ValueError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = str(exc)
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            log_event(
                logging.ERROR,
                details,
                step=step,
                status="failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=502,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            raise UpstreamServiceError(
                status_code=502,
                message="Invalid upstream response.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="invalid_response",
                details=details,
                upstream_status_code=502,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
                failure_category=FAILURE_CATEGORY_MALFORMED_RESPONSE,
                retryable=False,
                execution_mode=execution_mode,
                timeout_profile=timeout_profile,
            ) from exc

    raise UpstreamServiceError(
        status_code=502,
        message="Unexpected upstream service error.",
        stage=step,
        upstream_service="openai",
        error_kind="connection",
        details=str(last_exc) if last_exc else "Unknown upstream failure.",
        upstream_status_code=502,
        model=OPENAI_MODEL,
        retry_attempt=max_transport_retries + 1,
        failure_category=FAILURE_CATEGORY_PROVIDER_TRANSIENT,
        retryable=False,
        execution_mode=execution_mode,
        timeout_profile=timeout_profile,
    ) from last_exc


def validate_structured_payload(raw: str, schema: type[BaseModel], *, step: str) -> BaseModel:
    """Validate model output locally even after upstream JSON Schema enforcement."""

    if not raw or not raw.strip():
        raise ValueError("Upstream response was empty")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Upstream response was not a JSON object")
    return schema.model_validate(data)


async def retry_openai_call(
    *,
    instructions: str,
    input_payload: Any,
    schema: type[BaseModel],
    schema_name: str,
    step: str,
    cache_scope: str,
    timeout_seconds: float = OPENAI_TIMEOUT_SECONDS,
    max_transport_retries: int = OPENAI_MAX_RETRIES,
    max_validation_retries: int = 1,
    timeout_profile: str = "compatibility_default",
    execution_mode: str = "direct",
) -> BaseModel:
    if cache_scope.startswith("identity"):
        raw = await run_in_threadpool(
            call_openai_structured,
            instructions=instructions,
            input_payload=input_payload,
            schema_model=schema,
            schema_name=schema_name,
            step=step,
            timeout_seconds=timeout_seconds,
            max_transport_retries=max_transport_retries,
            timeout_profile=timeout_profile,
            execution_mode=execution_mode,
        )
        return validate_structured_payload(raw, schema, step=step)
    cache_key = build_extraction_cache_key(
        cache_scope=cache_scope, schema_name=schema_name, input_payload=input_payload
    )
    cached = get_cached_extraction_result(cache_key, schema)
    if cached is not None:
        return cached
    current_input = input_payload
    last_exc: Exception | None = None

    for attempt in range(max_validation_retries + 1):
        raw = await run_in_threadpool(
            call_openai_structured,
            instructions=instructions,
            input_payload=current_input,
            schema_model=schema,
            schema_name=schema_name,
            step=step,
            timeout_seconds=timeout_seconds,
            max_transport_retries=max_transport_retries,
            timeout_profile=timeout_profile,
            execution_mode=execution_mode,
        )
        try:
            validated = validate_structured_payload(raw, schema, step=step)
            store_cached_extraction_result(cache_key, validated)
            return validated
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
            log_event(
                logging.WARNING,
                f"Structured validation failed on attempt {attempt + 1}: {str(exc)}",
                step=f"{step}_validate",
                status="retrying" if attempt < max_validation_retries else "failed",
                error_type=type(exc).__name__,
                upstream_service="openai",
                attempt=attempt + 1,
                details={
                    "reason": str(exc),
                    "timeout_profile": timeout_profile,
                    "execution_mode": execution_mode,
                },
            )
            if attempt >= max_validation_retries:
                break
            retry_note = (
                "Retry instruction: The previous output failed schema validation. "
                "Return only the exact required JSON object and do not omit required fields."
            )
            if isinstance(input_payload, str):
                current_input = f"{input_payload}\n\n{retry_note}"
            else:
                current_input = [
                    *input_payload,
                    {"role": "user", "content": [{"type": "input_text", "text": retry_note}]},
                ]

    raise UpstreamServiceError(
        status_code=502,
        message="Invalid upstream response.",
        stage=step,
        upstream_service="openai",
        error_kind="invalid_response",
        details=str(last_exc) if last_exc else "Structured validation failed.",
        upstream_status_code=502,
        model=OPENAI_MODEL,
        retry_attempt=max_validation_retries + 1,
        failure_category=FAILURE_CATEGORY_MALFORMED_RESPONSE,
        retryable=False,
        execution_mode=execution_mode,
        timeout_profile=timeout_profile,
    ) from last_exc


async def llm_process_chunk(chunk) -> ChunkExtractionResult:
    """Run one text chunk through the extraction prompt and normalize the result."""

    source_file_line = ""
    if _include_source_metadata():
        source_file_line = f"- source_file: {chunk.source_file or 'null'}\n"
    user_content = (
        "Minimized document chunk metadata:\n"
        f"{source_file_line}"
        f"- primary_page: {chunk.page if chunk.page is not None else 'null'}\n\n"
        "Relevant chunk only:\n"
        f"{chunk.text}"
    )
    user_content = privacy_transform_text_for_upstream(user_content)
    task_profile = _build_upstream_task_profile(
        pipeline="text",
        strategy="chunked",
        has_visual_pages=False,
    )
    result = await retry_openai_call(
        instructions=select_extraction_prompt(has_text=True, has_visual_pages=False),
        input_payload=user_content,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step="llm_chunk",
        cache_scope="text_chunk",
        timeout_seconds=task_profile["timeout_seconds"],
        max_transport_retries=task_profile["max_transport_retries"],
        max_validation_retries=task_profile["max_validation_retries"],
        timeout_profile=task_profile["timeout_profile"],
        execution_mode=task_profile["execution_mode"],
    )

    normalized_entities = [normalize_entity(entity) for entity in result.entities]
    normalized_relationships = [normalize_relationship(relationship) for relationship in result.relationships]
    return ChunkExtractionResult(
        entities=normalized_entities,
        relationships=normalized_relationships,
        ambiguities=result.ambiguities,
    )


def build_openai_input_parts(
    *,
    text_input: str | None = None,
    visual_pages: list | None = None,
    max_visual_pages_in_call: int | None = None,
) -> list[dict[str, Any]] | str:
    """Build the exact user payload sent to the Responses API."""

    visual_pages = visual_pages or []
    if not visual_pages:
        return text_input or ""

    max_visual_pages_in_call = max_visual_pages_in_call or MAX_VISUAL_PAGES_PER_CALL
    allowed_visual_pages = min(max_visual_pages_in_call, OPENAI_MAX_IMAGE_COUNT)
    total_visual_pages = len(visual_pages)
    if total_visual_pages > allowed_visual_pages:
        log_event(
            logging.INFO,
            (
                f"Truncated visual inputs from {total_visual_pages} to {allowed_visual_pages} "
                f"(max_visual_pages_per_call={max_visual_pages_in_call}, max_image_count={OPENAI_MAX_IMAGE_COUNT})"
            ),
            step="visual_pages_truncated",
            status="ok",
        )

    selected_visual_pages = visual_pages[:allowed_visual_pages]
    enforce_multimodal_guardrails(
        selected_visual_pages,
        max_visual_pages_in_call=max_visual_pages_in_call,
        text_input=text_input,
    )

    content_parts: list[dict[str, Any]] = []
    if text_input:
        content_parts.append({"type": "input_text", "text": privacy_transform_text_for_upstream(text_input)})
    else:
        content_parts.append(
            {
                "type": "input_text",
                "text": "Analyze the provided visual document pages directly and extract only evidence-backed facts.",
            }
        )
    for visual_page in selected_visual_pages:
        metadata_lines = ["Selected visual page metadata:"]
        if _include_source_metadata():
            metadata_lines.append(f"- source_file: {visual_page.source_file or 'null'}")
        metadata_lines.append(f"- page: {visual_page.page if visual_page.page is not None else 'null'}")
        metadata = privacy_transform_text_for_upstream("\n".join(metadata_lines))
        content_parts.append({"type": "input_text", "text": metadata})
        content_parts.append({"type": "input_image", "image_url": visual_page.data_url})
    log_event(
        logging.INFO,
        (
            f"Prepared upstream input parts "
            f"(text_chars={len(text_input or '')}, visual_pages={len(selected_visual_pages)}, "
            f"source_metadata={'on' if _include_source_metadata() else 'off'})"
        ),
        step="privacy_minimization_payload",
        status="ok",
        payload_size=len(text_input or ""),
    )
    return [{"role": "user", "content": content_parts}]


def select_extraction_prompt(
    *,
    has_text: bool,
    has_visual_pages: bool,
) -> str:
    if has_text and has_visual_pages:
        return HYBRID_EXTRACTION_PROMPT
    if has_visual_pages:
        return VISION_EXTRACTION_PROMPT
    return TEXT_EXTRACTION_PROMPT


def estimate_multimodal_timeout_risk(*, text_input: str | None, visual_pages_in_call: int, pipeline: str) -> str:
    text_length = len(text_input or "")
    risk_score = visual_pages_in_call * 2
    if text_length > 4000:
        risk_score += 1
    if text_length > 10000:
        risk_score += 1
    if pipeline == "hybrid":
        risk_score += 1
    if risk_score >= 8:
        return "high"
    if risk_score >= 4:
        return "medium"
    return "low"


def chunk_visual_pages(visual_pages: list, batch_size: int) -> list[list]:
    if batch_size <= 0:
        return [visual_pages] if visual_pages else []
    return [visual_pages[index : index + batch_size] for index in range(0, len(visual_pages), batch_size)]


async def execute_structured_extraction_call(
    *,
    input_text: str | None,
    visual_pages: list,
    step: str,
    pipeline: str,
    strategy: str,
    document_class: str | None = None,
) -> ChunkExtractionResult:
    """Execute one multimodal extraction call with timeout-risk observability."""
    task_profile = _build_upstream_task_profile(
        pipeline=pipeline,
        strategy=strategy,
        has_visual_pages=bool(visual_pages),
        document_class=document_class,
    )
    timeout_risk = estimate_multimodal_timeout_risk(
        text_input=input_text,
        visual_pages_in_call=len(visual_pages),
        pipeline=pipeline,
    )
    log_event(
        logging.INFO,
        (
            f"Preparing multimodal extraction call "
            f"(pipeline={pipeline}, strategy={strategy}, visual_pages_total={len(visual_pages)}, "
            f"visual_pages_in_call={len(visual_pages)}, timeout_seconds={task_profile['timeout_seconds']}, timeout_risk={timeout_risk})"
        ),
        step="multimodal_call",
        status="ok",
        details={"timeout_profile": task_profile["timeout_profile"], "execution_mode": task_profile["execution_mode"]},
    )
    input_payload = build_openai_input_parts(
        text_input=input_text,
        visual_pages=visual_pages,
        max_visual_pages_in_call=max(len(visual_pages), 1),
    )
    return await retry_openai_call(
        instructions=select_extraction_prompt(
            has_text=bool(input_text and input_text.strip()),
            has_visual_pages=bool(visual_pages),
        ),
        input_payload=input_payload,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step=step,
        cache_scope=f"{pipeline}_{strategy}",
        timeout_seconds=task_profile["timeout_seconds"],
        max_transport_retries=task_profile["max_transport_retries"],
        max_validation_retries=task_profile["max_validation_retries"],
        timeout_profile=task_profile["timeout_profile"],
        execution_mode=task_profile["execution_mode"],
    )


async def process_single_document_call(
    segments: list,
    visual_pages: list | None = None,
    *,
    document_class: str | None = None,
) -> ChunkExtractionResult:
    """Process one document in as few model calls as safely possible."""

    visual_pages = visual_pages or []
    input_text = build_single_call_input(segments, document_class=document_class) if segments else None
    pipeline = "hybrid" if input_text and visual_pages else ("vision" if visual_pages else "text")
    strategy = "single_call"
    if not visual_pages:
        result = await execute_structured_extraction_call(
            input_text=input_text,
            visual_pages=[],
            step="llm_single",
            pipeline=pipeline,
            strategy=strategy,
            document_class=document_class,
        )
    else:
        per_call_visual_limit = (
            MAX_VISUAL_PAGES_PER_CALL_VISION
            if pipeline == "vision"
            else MAX_VISUAL_PAGES_PER_CALL
        )
        if document_class == "organigram_or_structure_chart":
            # Chart-like documents remain the most timeout-prone multimodal
            # inputs. Forcing one tile per request trades throughput for a much
            # more predictable async execution path.
            per_call_visual_limit = 1
        batch_size = min(
            per_call_visual_limit,
            MAX_VISUAL_PAGES_HYBRID if pipeline == "hybrid" else MAX_VISUAL_PAGES_VISION,
            len(visual_pages),
        )
        while True:
            try:
                batch_results: list[ChunkExtractionResult] = []
                visual_batches = chunk_visual_pages(visual_pages, batch_size)
                for index, visual_batch in enumerate(visual_batches):
                    batch_text = input_text if index == 0 else None
                    try:
                        batch_results.append(
                            await execute_structured_extraction_call(
                                input_text=batch_text,
                                visual_pages=visual_batch,
                                step="llm_single",
                                pipeline=pipeline,
                                strategy=strategy,
                                document_class=document_class,
                            )
                        )
                    except UpstreamServiceError as exc:
                        if exc.status_code in {502, 503, 504} and len(visual_batch) > 1:
                            next_batch_size = max(1, len(visual_batch) // 2)
                            log_event(
                                logging.INFO,
                                (
                                    f"Reducing failing multimodal batch size from {len(visual_batch)} to {next_batch_size} "
                                    f"(pipeline={pipeline}, strategy={strategy}, fallback_stage=batch_resize)"
                                ),
                                step="strategy_fallback",
                                status="fallback",
                            )
                            reduced_batches = chunk_visual_pages(visual_batch, next_batch_size)
                            for reduced_batch in reduced_batches:
                                batch_results.append(
                                    await execute_structured_extraction_call(
                                        input_text=batch_text if reduced_batch == reduced_batches[0] else None,
                                        visual_pages=reduced_batch,
                                        step="llm_single",
                                        pipeline=pipeline,
                                        strategy=strategy,
                                        document_class=document_class,
                                    )
                                )
                            continue
                        if batch_results:
                            raise UpstreamServiceError(
                                status_code=exc.status_code,
                                message=str(exc.detail),
                                stage=exc.stage,
                                upstream_service=exc.upstream_service,
                                error_kind=exc.error_kind,
                                details=exc.details,
                                upstream_status_code=exc.upstream_status_code,
                                model=exc.model,
                                retry_attempt=exc.retry_attempt,
                                failure_category=exc.failure_category,
                                retryable=exc.retryable,
                                execution_mode=exc.execution_mode,
                                timeout_profile=exc.timeout_profile,
                                partial_result=_merge_chunk_results(batch_results),
                            ) from exc
                        raise
                result = _merge_chunk_results(batch_results)
                break
            except HTTPException as exc:
                if exc.status_code in {502, 504} and batch_size > 1 and visual_pages:
                    next_batch_size = max(1, batch_size // 2)
                    log_event(
                        logging.INFO,
                        (
                            f"Reducing multimodal batch size from {batch_size} to {next_batch_size} "
                            f"(pipeline={pipeline}, strategy={strategy}, fallback_stage=batch_resize)"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    batch_size = next_batch_size
                    continue
                if exc.status_code in {502, 503, 504} and input_text and pipeline == "hybrid":
                    log_event(
                        logging.INFO,
                        (
                            "Hybrid multimodal extraction failed after batch reduction; "
                            "falling back to text-only extraction (fallback_stage=text_only_last_resort)"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    result = await execute_structured_extraction_call(
                            input_text=input_text,
                            visual_pages=[],
                            step="llm_single",
                            pipeline="text",
                            strategy="single_call",
                            document_class=document_class,
                        )
                    break
                raise

    source_file = next((segment.source_file for segment in segments if segment.source_file), None) or next(
        (visual_page.source_file for visual_page in visual_pages if visual_page.source_file),
        None,
    )
    pages = {segment.page for segment in segments if segment.page is not None}
    if not pages:
        pages = {visual_page.page for visual_page in visual_pages if visual_page.page is not None}
    fallback_chunk = DocumentChunk(
        source_file=source_file,
        page=next(iter(pages)) if len(pages) == 1 else None,
        text=input_text or "",
    )
    normalized = ChunkExtractionResult(
        entities=[normalize_entity(entity) for entity in result.entities],
        relationships=[normalize_relationship(relationship) for relationship in result.relationships],
        ambiguities=result.ambiguities,
    )
    return enrich_missing_provenance(normalized, fallback_chunk)


async def process_chunked_document_call(segments: list) -> ChunkExtractionResult:
    """Run the chunked text pipeline with bounded parallelism."""

    chunks = adaptive_chunk_segments(
        segments,
        target_chars=min(CHUNK_TARGET_CHARS, CHUNK_MAX_CHARS),
        max_chars=min(CHUNK_MAX_CHARS, CHUNK_CHAR_LIMIT),
        overlap_chars=CHUNK_OVERLAP_CHARS,
    )
    if not chunks:
        return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

    sem = asyncio.Semaphore(PARALLEL_LLM_CALLS)

    async def guarded_chunk_call(chunk) -> ChunkExtractionResult:
        async with sem:
            result = await llm_process_chunk(chunk)
            return enrich_missing_provenance(result, chunk)

    raw_results = await asyncio.gather(*(guarded_chunk_call(chunk) for chunk in chunks), return_exceptions=True)
    successful_results = [result for result in raw_results if isinstance(result, ChunkExtractionResult)]
    failures = [result for result in raw_results if isinstance(result, Exception)]

    if failures and successful_results:
        representative = next(
            (failure for failure in failures if isinstance(failure, UpstreamServiceError)),
            failures[0],
        )
        if isinstance(representative, UpstreamServiceError):
            raise UpstreamServiceError(
                status_code=representative.status_code,
                message=str(representative.detail),
                stage=representative.stage,
                upstream_service=representative.upstream_service,
                error_kind=representative.error_kind,
                details=representative.details,
                upstream_status_code=representative.upstream_status_code,
                model=representative.model,
                retry_attempt=representative.retry_attempt,
                failure_category=representative.failure_category,
                retryable=representative.retryable,
                execution_mode=representative.execution_mode,
                timeout_profile=representative.timeout_profile,
                partial_result=_merge_chunk_results(successful_results),
            ) from representative
        raise representative
    if failures:
        raise failures[0]

    return _merge_chunk_results(successful_results)


def enrich_missing_provenance(result: ChunkExtractionResult, chunk) -> ChunkExtractionResult:
    """Backfill provenance omitted by the model using the source chunk metadata."""

    entities = []
    for entity in result.entities:
        payload = entity.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        entities.append(Entity.model_validate(payload))

    relationships = []
    for relationship in result.relationships:
        payload = relationship.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        relationships.append(Relationship.model_validate(payload))

    return ChunkExtractionResult(entities=entities, relationships=relationships, ambiguities=result.ambiguities)


def _record_degraded_outcome(
    *,
    exc: Exception,
    processing_errors: list[dict[str, Any]],
    message: str,
    details: str | None = None,
) -> None:
    processing_errors.append(serialize_processing_error(exc, default_stage="entity_extraction"))
    log_event(
        logging.WARNING,
        message,
        step="partial_fallback",
        status="fallback",
        upstream_service=getattr(exc, "upstream_service", "openai") if isinstance(exc, HTTPException) else None,
        details=details or (str(exc.detail) if isinstance(exc, HTTPException) else str(exc)),
    )


def _build_degraded_summary(processing_errors: list[dict[str, Any]]) -> dict[str, Any]:
    failure_categories = sorted(
        {str(entry.get("failure_category") or "") for entry in processing_errors if entry.get("failure_category")}
    )
    return {
        "upstream_failure": any(
            category in {FAILURE_CATEGORY_AVAILABILITY, FAILURE_CATEGORY_TIMEOUT, FAILURE_CATEGORY_RATE_LIMIT, FAILURE_CATEGORY_PROVIDER_TRANSIENT}
            for category in failure_categories
        ),
        "content_failure": any(category == FAILURE_CATEGORY_CONTENT for category in failure_categories),
        "minimization_starvation": any(category == FAILURE_CATEGORY_MINIMIZATION for category in failure_categories),
        "preprocessing_failure": any(category == FAILURE_CATEGORY_PREPROCESSING for category in failure_categories),
        "failure_categories": failure_categories,
    }


def _merge_quality_flags(
    existing: dict[str, Any] | None,
    *,
    degraded: dict[str, Any] | None,
    processing_errors: list[dict[str, Any]],
) -> dict[str, Any]:
    quality = dict(existing or {})
    degraded_reasons = sorted(
        {
            str(entry.get("failure_category") or entry.get("type") or "")
            for entry in processing_errors
            if entry.get("failure_category") or entry.get("type")
        }
    )
    quality.setdefault("confidence", "low" if degraded_reasons else "high")
    quality["degraded_mode"] = bool(processing_errors)
    quality["degraded_reasons"] = degraded_reasons
    quality.setdefault("evidence_strength", "weak" if degraded_reasons else "strong")
    quality.setdefault("evidence_coverage", "partial" if degraded_reasons else "complete")
    quality["ambiguity_flags"] = sorted(set(quality.get("ambiguity_flags") or []))
    if degraded:
        quality["failure_categories"] = degraded.get("failure_categories", [])
    return quality


def _requires_async_job_processing(file_payloads: list[UploadedFilePayload]) -> tuple[bool, str | None]:
    """Reject known hard chart cases from the synchronous extract endpoint.

    Large organigrams and dense structure charts are currently not reliable in
    the blocking `/extract` flow. Failing fast with an explicit `/jobs`
    recommendation is more honest than predictably timing out after a long
    multimodal request.
    """

    for uploaded_file in file_payloads:
        plan = route_uploaded_file(
            uploaded_file.raw,
            uploaded_file.filename,
            uploaded_file.content_type,
        )
        if plan.document_class == "organigram_or_structure_chart":
            return True, uploaded_file.filename or None
    return False, None


async def extract_payload_from_uploads(file_payloads: list) -> dict[str, Any]:
    """Run the full extraction pipeline on already materialized uploads."""

    if not file_payloads:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    corporate_results: list[ChunkExtractionResult] = []
    other_results: list[ChunkExtractionResult] = []
    identity_results: list[ChunkExtractionResult] = []
    processing_errors: list[dict[str, Any]] = []
    found_extractable_segments = False
    corporate_segments: list = []
    other_segments: list = []
    identity_segments: list = []
    processed_visual_pages: list = []
    pages_by_operational_class = {"corporate": 0, "identity": 0, "other": 0}
    pipelines_executed: set[str] = set()
    try:
        for uploaded_file in file_payloads:
            raw = uploaded_file.raw
            filename = uploaded_file.filename
            content_type = uploaded_file.content_type
            log_event(
                logging.INFO,
                f"Processing upload (bytes={len(raw)})",
                step="upload_validate",
                status="ok",
            )
            plan = route_uploaded_file(raw, filename, content_type)
            uploaded_file.raw = b""
            if not plan.segments and not plan.visual_pages:
                continue
            split_plans = split_plan_for_operational_classes(plan)
            found_extractable_segments = True
            processed_visual_pages.extend(plan.visual_pages)
            for split_plan in split_plans:
                operational_class = operational_class_for_document_class(split_plan.document_class)
                pipelines_executed.add(operational_class)
                page_count = len({segment.page for segment in split_plan.segments if segment.page is not None}) or len(
                    {visual_page.page for visual_page in split_plan.visual_pages if visual_page.page is not None}
                )
                pages_by_operational_class[operational_class] += page_count
                filtered_segments = split_plan.relevant_segments or split_plan.segments
                chart_routing = assess_chart_routing(split_plan)
                if chart_routing.signals:
                    log_event(
                        logging.INFO,
                        (
                            f"Chart routing decision={'chart_path' if chart_routing.is_chart_heavy_document else 'default_path'}; "
                            f"reasons={'; '.join(chart_routing.reasons[:4]) or 'none'}"
                        ),
                        step="chart_routing",
                        status="ok",
                        details=chart_routing.signals,
                    )
                chart_builder_started = time.perf_counter()
                chart_local_result = build_local_chart_extraction(split_plan)
                chart_builder_duration_ms = round((time.perf_counter() - chart_builder_started) * 1000, 2)
                if chart_local_result is not None:
                    deterministic_result = chart_local_result.chunk_result
                    parser_sufficient = chart_local_result.parser_sufficient
                    parser_notes = list(chart_local_result.parser_notes)
                    log_event(
                        logging.INFO,
                        (
                            "Activated local chart builder "
                            f"(pages={chart_local_result.observability.get('chart_pages_detected', 0)}, "
                            f"candidates={chart_local_result.observability.get('chart_candidates_extracted', 0)}, "
                            f"microcases={chart_local_result.observability.get('llm_microcase_count', 0)}, "
                            f"duration_ms={chart_builder_duration_ms})"
                        ),
                        step="chart_builder",
                        status="ok" if parser_sufficient else "partial",
                    )
                    if chart_local_result.skip_upstream_fallback:
                        log_event(
                            logging.INFO,
                            "Skipped chart micro-case fallback to avoid worker timeout on dense chart document",
                            step="chart_builder_timeout_avoidance",
                            status="fallback",
                        )
                else:
                    deterministic_result, parser_sufficient, parser_notes = build_deterministic_document_facts(split_plan)
                llm_segments = prepare_segments_for_llm(
                    filtered_segments,
                    document_class=split_plan.document_class,
                )
                if chart_local_result is not None:
                    llm_segments = chart_local_result.microcase_segments
                if chart_local_result is None and not llm_segments and filtered_segments:
                    llm_segments = filtered_segments[: min(len(filtered_segments), 2)]
                    log_event(
                        logging.INFO,
                        "Expanded empty minimized segment set to avoid silent routing starvation",
                        step="privacy_minimization",
                        status="fallback",
                    )
                visual_pages_for_extraction = prepare_visual_pages_for_llm(
                    visual_pages=split_plan.visual_pages,
                    segments=split_plan.segments,
                    llm_segments=llm_segments,
                    document_class=split_plan.document_class,
                )
                if chart_local_result is not None:
                    # Hard chart cases stay on the local OCR/deterministic path.
                    # Any fallback escalation is restricted to a couple of
                    # small region crops plus their text snippets instead of
                    # re-sending full organigram pages upstream.
                    visual_pages_for_extraction = chart_local_result.microcase_visual_pages[:2]
                if split_plan.pipeline == "hybrid" and should_deescalate_hybrid_to_text(
                    document_class=split_plan.document_class,
                    segments=llm_segments,
                    visual_pages=visual_pages_for_extraction,
                ):
                    visual_pages_for_extraction = []
                    log_event(
                        logging.INFO,
                        f"De-escalated hybrid extraction to text-only for class={split_plan.document_class}",
                        step="strategy_fallback",
                        status="fallback",
                    )
                if split_plan.decision_trace:
                    log_event(
                        logging.INFO,
                        (
                            f"Document class selected={split_plan.document_class}; "
                            f"reasons={'; '.join(split_plan.decision_trace[:4])}"
                        ),
                        step="document_class",
                        status="ok",
                    )
                if parser_notes:
                    log_event(
                        logging.INFO,
                        f"Parser extracted structured facts with {len(parser_notes)} parser notes",
                        step="parser_first",
                        status="ok" if parser_sufficient else "partial",
                    )

                if operational_class == "corporate":
                    corporate_segments.extend(split_plan.segments)
                elif operational_class == "other":
                    other_segments.extend(split_plan.segments)
                elif operational_class == "identity":
                    identity_segments.extend(split_plan.segments)

                if parser_sufficient and deterministic_result is not None:
                    if operational_class == "identity":
                        identity_results.append(deterministic_result)
                    elif operational_class == "corporate":
                        corporate_results.append(deterministic_result)
                    else:
                        other_results.append(deterministic_result)
                    log_event(
                        logging.INFO,
                        f"Skipping LLM extraction because parser sufficiency passed for class={split_plan.document_class}",
                        step="parser_sufficiency",
                        status="ok",
                    )
                    continue
                if deterministic_result is not None and not llm_segments and not visual_pages_for_extraction:
                    if operational_class == "identity":
                        identity_results.append(deterministic_result)
                    elif operational_class == "corporate":
                        corporate_results.append(deterministic_result)
                    else:
                        other_results.append(deterministic_result)
                    log_event(
                        logging.INFO,
                        "Skipping LLM extraction because minimization left no safe high-signal text segments",
                        step="privacy_minimization",
                        status="fallback",
                    )
                    continue
                if deterministic_result is None and not llm_segments and not visual_pages_for_extraction:
                    starvation_error = _build_local_processing_error(
                        error_type="minimization_starvation",
                        message="No safe high-signal inputs remained after routing and minimization.",
                        stage="entity_extraction",
                        failure_category=FAILURE_CATEGORY_MINIMIZATION,
                        execution_mode="no_upstream_call",
                    )
                    processing_errors.append(starvation_error)
                    log_event(
                        logging.WARNING,
                        "Skipping upstream extraction because routing/minimization left no safe signal",
                        step="privacy_minimization",
                        status="fallback",
                        details={"document_class": split_plan.document_class},
                    )
                    continue

                result: ChunkExtractionResult | None = None
                if visual_pages_for_extraction:
                    try:
                        result = await process_single_document_call(
                            llm_segments,
                            visual_pages_for_extraction,
                            document_class=split_plan.document_class,
                        )
                    except HTTPException as exc:
                        if exc.status_code == 502 and exc.detail == "Invalid upstream response." and llm_segments:
                            log_event(
                                logging.INFO,
                                f"{split_plan.pipeline.capitalize()} extraction failed validation; falling back to chunked text analysis",
                                step="strategy_fallback",
                                status="fallback",
                            )
                            try:
                                result = await process_chunked_document_call(llm_segments)
                            except HTTPException as fallback_exc:
                                if fallback_exc.status_code in {429, 502, 503, 504}:
                                    _record_degraded_outcome(
                                        exc=fallback_exc,
                                        processing_errors=processing_errors,
                                        message="Chunked text fallback also failed; returning partial multimodal result",
                                    )
                                    _append_partial_result(
                                        result=getattr(fallback_exc, "partial_result", None),
                                        deterministic_result=deterministic_result,
                                        operational_class=operational_class,
                                        corporate_results=corporate_results,
                                        other_results=other_results,
                                        identity_results=identity_results,
                                    )
                                    continue
                                raise
                        elif exc.status_code in {429, 502, 503, 504}:
                            _record_degraded_outcome(
                                exc=exc,
                                processing_errors=processing_errors,
                                message="Continuing with degraded multimodal result after upstream failure",
                            )
                            _append_partial_result(
                                result=getattr(exc, "partial_result", None),
                                deterministic_result=deterministic_result,
                                operational_class=operational_class,
                                corporate_results=corporate_results,
                                other_results=other_results,
                                identity_results=identity_results,
                            )
                            continue
                        else:
                            raise
                else:
                    strategy, metrics = choose_processing_strategy(llm_segments)
                    single_call_input = build_single_call_input(
                        llm_segments,
                        document_class=split_plan.document_class,
                    )
                    if strategy == "single_call" and single_call_payload_too_large(single_call_input):
                        log_event(
                            logging.INFO,
                            (
                                f"Single-call input exceeded safe limit; falling back to chunked "
                                f"(relevant_chars={metrics.relevant_char_count}, segments={metrics.segment_count})"
                            ),
                            step="strategy_fallback",
                            status="fallback",
                        )
                        strategy = "chunked"

                    if strategy == "single_call":
                        try:
                            result = await process_single_document_call(
                                llm_segments,
                                document_class=split_plan.document_class,
                            )
                        except HTTPException as exc:
                            if exc.status_code == 502 and exc.detail == "Invalid upstream response.":
                                log_event(
                                    logging.INFO,
                                    "Single-call extraction failed validation; falling back to chunked",
                                    step="strategy_fallback",
                                    status="fallback",
                                )
                                try:
                                    result = await process_chunked_document_call(llm_segments)
                                except HTTPException as fallback_exc:
                                    if fallback_exc.status_code in {429, 502, 503, 504}:
                                        _record_degraded_outcome(
                                            exc=fallback_exc,
                                            processing_errors=processing_errors,
                                            message="Chunked fallback also failed; returning degraded text result",
                                        )
                                        _append_partial_result(
                                            result=getattr(fallback_exc, "partial_result", None),
                                            deterministic_result=deterministic_result,
                                            operational_class=operational_class,
                                            corporate_results=corporate_results,
                                            other_results=other_results,
                                            identity_results=identity_results,
                                        )
                                        continue
                                    raise
                            elif exc.status_code in {429, 502, 503, 504}:
                                _record_degraded_outcome(
                                    exc=exc,
                                    processing_errors=processing_errors,
                                    message="Continuing with degraded text result after upstream failure",
                                )
                                _append_partial_result(
                                    result=getattr(exc, "partial_result", None),
                                    deterministic_result=deterministic_result,
                                    operational_class=operational_class,
                                    corporate_results=corporate_results,
                                    other_results=other_results,
                                    identity_results=identity_results,
                                )
                                continue
                            else:
                                raise
                    else:
                        try:
                            result = await process_chunked_document_call(llm_segments)
                        except HTTPException as exc:
                            if exc.status_code in {429, 502, 503, 504}:
                                _record_degraded_outcome(
                                    exc=exc,
                                    processing_errors=processing_errors,
                                    message="Continuing with degraded chunked result after upstream failure",
                                )
                                _append_partial_result(
                                    result=getattr(exc, "partial_result", None),
                                    deterministic_result=deterministic_result,
                                    operational_class=operational_class,
                                    corporate_results=corporate_results,
                                    other_results=other_results,
                                    identity_results=identity_results,
                                )
                                continue
                            raise

                if result is None:
                    if deterministic_result is not None:
                        _append_partial_result(
                            result=None,
                            deterministic_result=deterministic_result,
                            operational_class=operational_class,
                            corporate_results=corporate_results,
                            other_results=other_results,
                            identity_results=identity_results,
                        )
                    continue
                if (
                    deterministic_result is None
                    and not result.entities
                    and not result.relationships
                    and (llm_segments or visual_pages_for_extraction)
                ):
                    processing_errors.append(
                        _build_local_processing_error(
                            error_type="content_insufficiency",
                            message="Upstream extraction returned no usable entities or relationships.",
                            stage="entity_extraction",
                            failure_category=FAILURE_CATEGORY_CONTENT,
                            execution_mode="multimodal" if visual_pages_for_extraction else "text",
                        )
                    )
                if deterministic_result is not None:
                    result = ChunkExtractionResult.model_validate(
                        {
                            "entities": [
                                *[entity.model_dump(mode="json") for entity in deterministic_result.entities],
                                *[entity.model_dump(mode="json") for entity in result.entities],
                            ],
                            "relationships": [
                                *[
                                    relationship.model_dump(mode="json")
                                    for relationship in deterministic_result.relationships
                                ],
                                *[relationship.model_dump(mode="json") for relationship in result.relationships],
                            ],
                            "ambiguities": [*deterministic_result.ambiguities, *result.ambiguities],
                        }
                    )
                if operational_class == "identity":
                    identity_results.append(result)
                elif operational_class == "corporate":
                    corporate_results.append(result)
                else:
                    other_results.append(result)
    finally:
        clear_uploaded_file_payloads(file_payloads)
        clear_visual_pages(processed_visual_pages)

    if not found_extractable_segments:
        raise HTTPException(status_code=400, detail="No extractable content found in uploaded files.")
    if not corporate_results and not other_results and not identity_results and not processing_errors:
        raise HTTPException(status_code=400, detail="No processable document content found.")

    def build_graph_section(results: list[ChunkExtractionResult], segments: list) -> dict[str, Any] | None:
        if not results:
            return None
        stage_started = time.perf_counter()
        deduped_entities = deduplicate_entities([entity for result in results for entity in result.entities])
        deduped_relationships = deduplicate_relationships(
            [relationship for result in results for relationship in result.relationships]
        )
        dedupe_duration_ms = round((time.perf_counter() - stage_started) * 1000, 2)
        merge_started = time.perf_counter()
        merged_entities = merge_entities(deduped_entities) if deduped_entities else []
        merged_relationships = merge_relationships(deduped_relationships) if deduped_relationships else []
        merge_duration_ms = round((time.perf_counter() - merge_started) * 1000, 2)
        ambiguities = [ambiguity for result in results for ambiguity in result.ambiguities]
        initial_output = FinalUBOResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in merged_entities],
                "relationships": [relationship.model_dump(mode="json") for relationship in merged_relationships],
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
                    "unresolved_ambiguities": [],
                },
            }
        )
        fast_chart_partial = "chart_builder:local_partial_timeout_avoidance" in ambiguities
        finalize_started = time.perf_counter()
        if fast_chart_partial:
            final_output = build_fast_chart_partial_output(initial_output, ambiguities)
        else:
            final_output = post_process_final_output(initial_output, segments, ambiguities)
        finalize_duration_ms = round((time.perf_counter() - finalize_started) * 1000, 2)
        response_started = time.perf_counter()
        payload = build_response_payload(final_output)
        response_duration_ms = round((time.perf_counter() - response_started) * 1000, 2)
        log_event(
            logging.INFO,
            (
                "Graph section finalized "
                f"(entities={len(merged_entities)}, relationships={len(merged_relationships)}, "
                f"fast_chart_partial={'yes' if fast_chart_partial else 'no'}, "
                f"dedupe_ms={dedupe_duration_ms}, merge_ms={merge_duration_ms}, "
                f"finalize_ms={finalize_duration_ms}, response_ms={response_duration_ms})"
            ),
            step="graph_finalize",
            status="ok",
        )
        return payload

    corporate_payload: dict[str, Any] | None = None
    other_payload: dict[str, Any] | None = None
    identity_payload: dict[str, Any] | None = None
    corporate_payload = build_graph_section(corporate_results, corporate_segments)
    other_payload = build_graph_section(other_results, other_segments)
    if identity_results:
        identity_entities = merge_entities(
            deduplicate_entities([entity for result in identity_results for entity in result.entities])
        )
        identity_notes = [ambiguity for result in identity_results for ambiguity in result.ambiguities]
        identity_payload = build_identity_response_payload(
            identity_entities,
            identity_notes,
            supporting_texts=[segment.text for segment in identity_segments if segment.text],
        )

    clear_document_segments(corporate_segments)
    clear_document_segments(other_segments)
    clear_document_segments(identity_segments)

    if corporate_payload and not identity_payload and not other_payload:
        # Partial extractions must not spend registry quota or resolve identity
        # from an incomplete document result.
        if not processing_errors:
            corporate_payload = await maybe_attach_registry_check(corporate_payload)
        payload = {
            **corporate_payload,
            "document_result_type": "corporate",
            "corporate_result": corporate_payload,
        }
    elif other_payload and not identity_payload and not corporate_payload:
        payload = {
            **other_payload,
            "document_result_type": "other",
            "other_result": other_payload,
        }
    elif identity_payload and not corporate_payload and not other_payload:
        payload = {
            "document_result_type": "identity",
            "identity_result": identity_payload,
        }
    else:
        if corporate_payload and not processing_errors:
            corporate_payload = await maybe_attach_registry_check(corporate_payload)
        payload = {
            "document_result_type": "mixed",
            "corporate_result": corporate_payload,
            "identity_result": identity_payload,
            "other_result": other_payload,
            "routing": {
                "pipelines_executed": sorted(pipelines_executed),
                "pages_by_class": pages_by_operational_class,
            },
        }
    log_event(
        logging.INFO,
        (
            f"Completed class-separated extraction "
            f"(corporate_pages={pages_by_operational_class['corporate']}, "
            f"identity_pages={pages_by_operational_class['identity']}, "
            f"other_pages={pages_by_operational_class['other']}, "
            f"result_type={payload['document_result_type']})"
        ),
        step="document_class_split",
        status="ok",
    )
    if processing_errors:
        payload["partial"] = True
        payload["processing_errors"] = processing_errors
        payload["degraded"] = _build_degraded_summary(processing_errors)
    if corporate_payload:
        corporate_payload["quality"] = _merge_quality_flags(
            corporate_payload.get("quality"),
            degraded=payload.get("degraded"),
            processing_errors=processing_errors,
        )
        corporate_payload["confidence"] = corporate_payload["quality"]["confidence"]
        corporate_payload["degraded_mode"] = corporate_payload["quality"]["degraded_mode"]
        corporate_payload["evidence_strength"] = corporate_payload["quality"]["evidence_strength"]
        corporate_payload["evidence_coverage"] = corporate_payload["quality"]["evidence_coverage"]
        corporate_payload["ambiguity_flags"] = corporate_payload["quality"]["ambiguity_flags"]
    if other_payload:
        other_payload["quality"] = _merge_quality_flags(
            other_payload.get("quality"),
            degraded=payload.get("degraded"),
            processing_errors=processing_errors,
        )
        other_payload["confidence"] = other_payload["quality"]["confidence"]
        other_payload["degraded_mode"] = other_payload["quality"]["degraded_mode"]
        other_payload["evidence_strength"] = other_payload["quality"]["evidence_strength"]
        other_payload["evidence_coverage"] = other_payload["quality"]["evidence_coverage"]
        other_payload["ambiguity_flags"] = other_payload["quality"]["ambiguity_flags"]
    if identity_payload is not None:
        identity_payload["quality"] = _merge_quality_flags(
            identity_payload.get("quality"),
            degraded=payload.get("degraded"),
            processing_errors=processing_errors,
        )
        identity_payload["confidence"] = identity_payload["quality"]["confidence"]
        identity_payload["degraded_mode"] = identity_payload["quality"]["degraded_mode"]
        identity_payload["evidence_strength"] = identity_payload["quality"]["evidence_strength"]
        identity_payload["evidence_coverage"] = identity_payload["quality"]["evidence_coverage"]
        identity_payload["ambiguity_flags"] = identity_payload["quality"]["ambiguity_flags"]
    if identity_payload is not None and not corporate_payload and not other_payload:
        payload["graph"] = dict(identity_payload.get("graph") or {})
        payload["quality"] = dict(identity_payload["quality"])
        if payload.get("degraded"):
            payload["quality"] = _merge_quality_flags(
                payload["quality"],
                degraded=payload.get("degraded"),
                processing_errors=processing_errors,
            )
    else:
        payload["graph"] = payload.get("graph") or {
            "target_entity_id": None,
            "target_resolution_status": "unresolved",
            "graph_type": "mixed" if payload.get("document_result_type") == "mixed" else None,
            "entity_resolution_confidence": "low" if payload.get("document_result_type") == "mixed" else "high",
            "relationship_resolution_confidence": "high",
        }
        payload["quality"] = _merge_quality_flags(
            payload.get("quality"),
            degraded=payload.get("degraded"),
            processing_errors=processing_errors,
        )
    payload["confidence"] = payload["quality"]["confidence"]
    payload["degraded_mode"] = payload["quality"]["degraded_mode"]
    payload["evidence_strength"] = payload["quality"]["evidence_strength"]
    payload["evidence_coverage"] = payload["quality"]["evidence_coverage"]
    payload["ambiguity_flags"] = payload["quality"]["ambiguity_flags"]
    return payload


async def extract(files: list[UploadFile]):
    purge_expired_jobs()
    file_payloads: list = []
    try:
        for uploaded_file in files:
            raw = await read_upload_bytes(uploaded_file)
            validate_upload(uploaded_file, raw)
            file_payloads.append(
                UploadedFilePayload(
                    filename=uploaded_file.filename or "",
                    content_type=(uploaded_file.content_type or "").lower(),
                    raw=raw,
                )
            )
        requires_async, blocking_filename = _requires_async_job_processing(file_payloads)
        if requires_async:
            filename_hint = f" ({blocking_filename})" if blocking_filename else ""
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This document{filename_hint} requires asynchronous processing via /jobs. "
                    "Large chart or organigram files are not supported in the synchronous /extract path."
                ),
            )
        payload = await extract_payload_from_uploads(file_payloads)
        log_event(logging.INFO, "Extraction completed", step="response", status="ok")
        return JSONResponse(payload, headers={REQUEST_ID_HEADER: request_id_ctx.get()})
    finally:
        clear_uploaded_file_payloads(file_payloads)
