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
import time
from typing import Any

from fastapi import HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError
from pydantic import BaseModel, ValidationError

from schemas import ChunkExtractionResult, FinalUBOResult


def _core():
    from services import backend_service as core

    return core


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
) -> str:
    """Perform one structured Responses API call with retry/backoff and rich diagnostics."""

    core = _core()

    upstream_service = "openai"
    core.ensure_upstream_ready(upstream_service, stage=step)
    payload_size = core.estimate_payload_size(input_payload)
    last_exc: Exception | None = None

    for attempt in range(core.OPENAI_MAX_RETRIES + 1):
        started = time.perf_counter()
        try:
            request_kwargs = {
                "model": core.OPENAI_MODEL,
                "service_tier": core.OPENAI_SERVICE_TIER,
                "temperature": 0,
                "timeout": max(core.OPENAI_TIMEOUT_SECONDS, 60),
                "instructions": instructions,
                "input": input_payload,
                "text": {"format": build_json_schema(schema_model, schema_name)},
                # Privacy-sensitive KYC documents must not be retained by the
                # upstream API as stored response artifacts.
                "store": False,
            }
            if core.OPENAI_ENABLE_PROMPT_CACHING:
                request_kwargs["prompt_cache_key"] = f"kyclarity:{step}:{core.OPENAI_MODEL}"
                request_kwargs["prompt_cache_retention"] = core.OPENAI_PROMPT_CACHE_RETENTION
            response = core.client.responses.create(**request_kwargs)
            raw = _extract_message_content(response)
            duration_ms = (time.perf_counter() - started) * 1000
            core.mark_upstream_success(upstream_service)
            core.log_event(
                logging.INFO,
                f"Upstream call succeeded (model={core.OPENAI_MODEL}, service_tier={core.OPENAI_SERVICE_TIER})",
                step=step,
                status="ok",
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=200,
                attempt=attempt + 1,
            )
            return raw
        except APITimeoutError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            core.mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI request timed out.",
                status_code=504,
            )
            core.log_event(
                logging.ERROR,
                "Upstream timeout",
                step=step,
                status="retrying" if attempt < core.OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=504,
                attempt=attempt + 1,
                details="OpenAI request timed out.",
                exc_info=True,
            )
            if attempt < core.OPENAI_MAX_RETRIES:
                time.sleep(core.calculate_retry_delay(attempt))
                continue
            raise core.UpstreamServiceError(
                status_code=504,
                message="Upstream timeout during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="timeout",
                details="OpenAI request timed out.",
                upstream_status_code=504,
                model=core.OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except APIConnectionError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            core.mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI connection error.",
                status_code=503,
            )
            core.log_event(
                logging.ERROR,
                "Upstream connection failure",
                step=step,
                status="retrying" if attempt < core.OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=503,
                attempt=attempt + 1,
                details="OpenAI connection error.",
                exc_info=True,
            )
            if attempt < core.OPENAI_MAX_RETRIES:
                time.sleep(core.calculate_retry_delay(attempt))
                continue
            raise core.UpstreamServiceError(
                status_code=503,
                message="Upstream connection error during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details="OpenAI connection error.",
                upstream_status_code=503,
                model=core.OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except APIStatusError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            status_code, upstream_details = core.extract_upstream_error_details(exc)
            is_rate_limited = status_code == 429
            details = (
                f"OpenAI returned status {status_code} "
                f"(model={core.OPENAI_MODEL}, attempt={attempt + 1}, stage={step}): "
                f"{upstream_details or 'No body returned.'}"
            )
            core.mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=status_code,
            )
            core.log_event(
                logging.ERROR,
                f"Upstream returned status {status_code}",
                step=step,
                status=(
                    "retrying"
                    if attempt < core.OPENAI_MAX_RETRIES and (status_code >= 500 or is_rate_limited)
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
            if attempt < core.OPENAI_MAX_RETRIES and (status_code >= 500 or is_rate_limited):
                time.sleep(core.calculate_retry_delay(attempt))
                continue
            raise core.UpstreamServiceError(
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
                model=core.OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except OpenAIError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = "Unexpected OpenAI SDK error."
            core.mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            core.log_event(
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
            raise core.UpstreamServiceError(
                status_code=502,
                message="Unexpected upstream service error.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details=details,
                upstream_status_code=502,
                model=core.OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except ValueError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = str(exc)
            core.mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            core.log_event(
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
            raise core.UpstreamServiceError(
                status_code=502,
                message="Invalid upstream response.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="invalid_response",
                details=details,
                upstream_status_code=502,
                model=core.OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc

    raise core.UpstreamServiceError(
        status_code=502,
        message="Unexpected upstream service error.",
        stage=step,
        upstream_service="openai",
        error_kind="connection",
        details=str(last_exc) if last_exc else "Unknown upstream failure.",
        upstream_status_code=502,
        model=core.OPENAI_MODEL,
        retry_attempt=core.OPENAI_MAX_RETRIES + 1,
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
) -> BaseModel:
    core = _core()

    cache_key = core.build_extraction_cache_key(
        cache_scope=cache_scope, schema_name=schema_name, input_payload=input_payload
    )
    cached = core.get_cached_extraction_result(cache_key, schema)
    if cached is not None:
        return cached
    current_input = input_payload
    last_exc: Exception | None = None

    for attempt in range(core.OPENAI_MAX_RETRIES + 1):
        raw = await run_in_threadpool(
            core.call_openai_structured,
            instructions=instructions,
            input_payload=current_input,
            schema_model=schema,
            schema_name=schema_name,
            step=step,
        )
        try:
            validated = core.validate_structured_payload(raw, schema, step=step)
            core.store_cached_extraction_result(cache_key, validated)
            return validated
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
            core.log_event(
                logging.WARNING,
                f"Structured validation failed on attempt {attempt + 1}: {str(exc)}",
                step=f"{step}_validate",
                status="retrying" if attempt < core.OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                upstream_service="openai",
                attempt=attempt + 1,
                details=str(exc),
            )
            if attempt >= core.OPENAI_MAX_RETRIES:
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

    raise core.UpstreamServiceError(
        status_code=502,
        message="Invalid upstream response.",
        stage=step,
        upstream_service="openai",
        error_kind="invalid_response",
        details=str(last_exc) if last_exc else "Structured validation failed.",
        upstream_status_code=502,
        model=core.OPENAI_MODEL,
        retry_attempt=core.OPENAI_MAX_RETRIES + 1,
    ) from last_exc


async def llm_process_chunk(chunk) -> ChunkExtractionResult:
    """Run one text chunk through the extraction prompt and normalize the result."""

    core = _core()

    source_file_line = ""
    if core.OPENAI_INCLUDE_SOURCE_METADATA:
        source_file_line = f"- source_file: {chunk.source_file or 'null'}\n"
    user_content = (
        "Document chunk metadata:\n"
        f"{source_file_line}"
        f"- primary_page: {chunk.page if chunk.page is not None else 'null'}\n\n"
        "Document chunk:\n"
        f"{chunk.text}"
    )
    user_content = core.privacy_transform_text_for_upstream(user_content)
    result = await core.retry_openai_call(
        instructions=core.select_extraction_prompt(has_text=True, has_visual_pages=False),
        input_payload=user_content,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step="llm_chunk",
        cache_scope="text_chunk",
    )

    normalized_entities = [core.normalize_entity(entity) for entity in result.entities]
    normalized_relationships = [core.normalize_relationship(relationship) for relationship in result.relationships]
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

    core = _core()

    visual_pages = visual_pages or []
    if not visual_pages:
        return text_input or ""

    max_visual_pages_in_call = max_visual_pages_in_call or core.MAX_VISUAL_PAGES_PER_CALL
    allowed_visual_pages = min(max_visual_pages_in_call, core.OPENAI_MAX_IMAGE_COUNT)
    total_visual_pages = len(visual_pages)
    if total_visual_pages > allowed_visual_pages:
        core.log_event(
            logging.INFO,
            (
                f"Truncated visual inputs from {total_visual_pages} to {allowed_visual_pages} "
                f"(max_visual_pages_per_call={max_visual_pages_in_call}, max_image_count={core.OPENAI_MAX_IMAGE_COUNT})"
            ),
            step="visual_pages_truncated",
            status="ok",
        )

    selected_visual_pages = visual_pages[:allowed_visual_pages]
    core.enforce_multimodal_guardrails(
        selected_visual_pages,
        max_visual_pages_in_call=max_visual_pages_in_call,
        text_input=text_input,
    )

    content_parts: list[dict[str, Any]] = []
    if text_input:
        content_parts.append({"type": "input_text", "text": core.privacy_transform_text_for_upstream(text_input)})
    else:
        content_parts.append(
            {
                "type": "input_text",
                "text": "Analyze the provided visual document pages directly and extract only evidence-backed facts.",
            }
        )
    for visual_page in selected_visual_pages:
        metadata_lines = ["Visual page metadata:"]
        if core.OPENAI_INCLUDE_SOURCE_METADATA:
            metadata_lines.append(f"- source_file: {visual_page.source_file or 'null'}")
        metadata_lines.append(f"- page: {visual_page.page if visual_page.page is not None else 'null'}")
        metadata = core.privacy_transform_text_for_upstream("\n".join(metadata_lines))
        content_parts.append({"type": "input_text", "text": metadata})
        content_parts.append({"type": "input_image", "image_url": visual_page.data_url})
    return [{"role": "user", "content": content_parts}]


def select_extraction_prompt(
    *,
    has_text: bool,
    has_visual_pages: bool,
) -> str:
    core = _core()
    if has_text and has_visual_pages:
        return core.HYBRID_EXTRACTION_PROMPT
    if has_visual_pages:
        return core.VISION_EXTRACTION_PROMPT
    return core.TEXT_EXTRACTION_PROMPT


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
) -> ChunkExtractionResult:
    """Execute one multimodal extraction call with timeout-risk observability."""

    core = _core()

    timeout_risk = core.estimate_multimodal_timeout_risk(
        text_input=input_text,
        visual_pages_in_call=len(visual_pages),
        pipeline=pipeline,
    )
    core.log_event(
        logging.INFO,
        (
            f"Preparing multimodal extraction call "
            f"(pipeline={pipeline}, strategy={strategy}, visual_pages_total={len(visual_pages)}, "
            f"visual_pages_in_call={len(visual_pages)}, timeout_seconds={core.OPENAI_TIMEOUT_SECONDS}, timeout_risk={timeout_risk})"
        ),
        step="multimodal_call",
        status="ok",
    )
    input_payload = core.build_openai_input_parts(
        text_input=input_text,
        visual_pages=visual_pages,
        max_visual_pages_in_call=max(len(visual_pages), 1),
    )
    return await core.retry_openai_call(
        instructions=core.select_extraction_prompt(
            has_text=bool(input_text and input_text.strip()),
            has_visual_pages=bool(visual_pages),
        ),
        input_payload=input_payload,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step=step,
        cache_scope=f"{pipeline}_{strategy}",
    )


async def process_single_document_call(segments: list, visual_pages: list | None = None) -> ChunkExtractionResult:
    """Process one document in as few model calls as safely possible."""

    core = _core()

    visual_pages = visual_pages or []
    input_text = core.build_single_call_input(segments) if segments else None
    pipeline = "hybrid" if input_text and visual_pages else ("vision" if visual_pages else "text")
    strategy = "single_call"
    if not visual_pages:
        result = await core.execute_structured_extraction_call(
            input_text=input_text,
            visual_pages=[],
            step="llm_single",
            pipeline=pipeline,
            strategy=strategy,
        )
    else:
        per_call_visual_limit = (
            core.MAX_VISUAL_PAGES_PER_CALL_VISION
            if pipeline == "vision"
            else core.MAX_VISUAL_PAGES_PER_CALL
        )
        batch_size = min(
            per_call_visual_limit,
            core.MAX_VISUAL_PAGES_HYBRID if pipeline == "hybrid" else core.MAX_VISUAL_PAGES_VISION,
            len(visual_pages),
        )
        while True:
            try:
                batch_results: list[ChunkExtractionResult] = []
                visual_batches = core.chunk_visual_pages(visual_pages, batch_size)
                for index, visual_batch in enumerate(visual_batches):
                    batch_text = input_text if index == 0 else None
                    batch_results.append(
                        await core.execute_structured_extraction_call(
                            input_text=batch_text,
                            visual_pages=visual_batch,
                            step="llm_single",
                            pipeline=pipeline,
                            strategy=strategy,
                        )
                    )
                result = ChunkExtractionResult(
                    entities=[entity for batch in batch_results for entity in batch.entities],
                    relationships=[relationship for batch in batch_results for relationship in batch.relationships],
                    ambiguities=[ambiguity for batch in batch_results for ambiguity in batch.ambiguities],
                )
                break
            except HTTPException as exc:
                if exc.status_code in {502, 504} and batch_size > 1 and visual_pages:
                    next_batch_size = max(1, batch_size // 2)
                    core.log_event(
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
                if exc.status_code in {502, 504} and input_text and pipeline == "hybrid":
                    core.log_event(
                        logging.INFO,
                        (
                            "Hybrid multimodal extraction failed after batch reduction; "
                            "falling back to text-only extraction (fallback_stage=text_only_last_resort)"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    result = await core.execute_structured_extraction_call(
                        input_text=input_text,
                        visual_pages=[],
                        step="llm_single",
                        pipeline="text",
                        strategy="single_call",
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
    fallback_chunk = core.DocumentChunk(
        source_file=source_file,
        page=next(iter(pages)) if len(pages) == 1 else None,
        text=input_text or "",
    )
    normalized = ChunkExtractionResult(
        entities=[core.normalize_entity(entity) for entity in result.entities],
        relationships=[core.normalize_relationship(relationship) for relationship in result.relationships],
        ambiguities=result.ambiguities,
    )
    return core.enrich_missing_provenance(normalized, fallback_chunk)


async def process_chunked_document_call(segments: list) -> ChunkExtractionResult:
    """Run the chunked text pipeline with bounded parallelism."""

    core = _core()

    chunks = core.adaptive_chunk_segments(
        segments,
        target_chars=min(core.CHUNK_TARGET_CHARS, core.CHUNK_MAX_CHARS),
        max_chars=min(core.CHUNK_MAX_CHARS, core.CHUNK_CHAR_LIMIT),
        overlap_chars=core.CHUNK_OVERLAP_CHARS,
    )
    if not chunks:
        return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

    sem = asyncio.Semaphore(core.PARALLEL_LLM_CALLS)

    async def guarded_chunk_call(chunk) -> ChunkExtractionResult:
        async with sem:
            result = await core.llm_process_chunk(chunk)
            return core.enrich_missing_provenance(result, chunk)

    results = await asyncio.gather(*(guarded_chunk_call(chunk) for chunk in chunks))
    return ChunkExtractionResult(
        entities=[entity for result in results for entity in result.entities],
        relationships=[relationship for result in results for relationship in result.relationships],
        ambiguities=[ambiguity for result in results for ambiguity in result.ambiguities],
    )


def enrich_missing_provenance(result: ChunkExtractionResult, chunk) -> ChunkExtractionResult:
    """Backfill provenance omitted by the model using the source chunk metadata."""

    core = _core()

    entities = []
    for entity in result.entities:
        payload = entity.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        entities.append(core.Entity.model_validate(payload))

    relationships = []
    for relationship in result.relationships:
        payload = relationship.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        relationships.append(core.Relationship.model_validate(payload))

    return ChunkExtractionResult(entities=entities, relationships=relationships, ambiguities=result.ambiguities)


async def extract_payload_from_uploads(file_payloads: list) -> dict[str, Any]:
    """Run the full extraction pipeline on already materialized uploads."""

    core = _core()

    if not file_payloads:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    extracted_results: list[ChunkExtractionResult] = []
    processing_errors: list[dict[str, Any]] = []
    found_extractable_segments = False
    all_segments: list = []
    processed_visual_pages: list = []
    try:
        for uploaded_file in file_payloads:
            raw = uploaded_file.raw
            filename = uploaded_file.filename
            content_type = uploaded_file.content_type
            core.log_event(
                logging.INFO,
                f"Processing upload (bytes={len(raw)})",
                step="upload_validate",
                status="ok",
            )
            plan = core.route_uploaded_file(raw, filename, content_type)
            uploaded_file.raw = b""
            if not plan.segments and not plan.visual_pages:
                continue

            found_extractable_segments = True
            all_segments.extend(plan.segments)
            processed_visual_pages.extend(plan.visual_pages)
            filtered_segments = plan.relevant_segments or plan.segments
            deterministic_result, parser_sufficient, parser_notes = core.build_deterministic_document_facts(plan)
            llm_segments = core.prepare_segments_for_llm(
                filtered_segments,
                document_class=plan.document_class,
            )
            visual_pages_for_extraction = plan.visual_pages
            if plan.pipeline == "hybrid" and core.should_deescalate_hybrid_to_text(
                document_class=plan.document_class,
                segments=llm_segments,
                visual_pages=plan.visual_pages,
            ):
                visual_pages_for_extraction = []
                core.log_event(
                    logging.INFO,
                    f"De-escalated hybrid extraction to text-only for class={plan.document_class}",
                    step="strategy_fallback",
                    status="fallback",
                )
            if plan.decision_trace:
                core.log_event(
                    logging.INFO,
                    (
                        f"Document class selected={plan.document_class}; "
                        f"reasons={'; '.join(plan.decision_trace[:4])}"
                    ),
                    step="document_class",
                    status="ok",
                )
            if parser_notes:
                core.log_event(
                    logging.INFO,
                    f"Parser extracted structured facts with {len(parser_notes)} parser notes",
                    step="parser_first",
                    status="ok" if parser_sufficient else "partial",
                )

            if parser_sufficient and deterministic_result is not None:
                extracted_results.append(deterministic_result)
                core.log_event(
                    logging.INFO,
                    f"Skipping LLM extraction because parser sufficiency passed for class={plan.document_class}",
                    step="parser_sufficiency",
                    status="ok",
                )
                continue
            if deterministic_result is not None and not llm_segments and not visual_pages_for_extraction:
                extracted_results.append(deterministic_result)
                core.log_event(
                    logging.INFO,
                    "Skipping LLM extraction because minimization left no safe high-signal text segments",
                    step="privacy_minimization",
                    status="fallback",
                )
                continue

            if visual_pages_for_extraction:
                try:
                    result = await core.process_single_document_call(llm_segments, visual_pages_for_extraction)
                except HTTPException as exc:
                    if exc.status_code == 502 and exc.detail == "Invalid upstream response." and llm_segments:
                        core.log_event(
                            logging.INFO,
                            f"{plan.pipeline.capitalize()} extraction failed validation; falling back to chunked text analysis",
                            step="strategy_fallback",
                            status="fallback",
                        )
                        try:
                            result = await core.process_chunked_document_call(llm_segments)
                        except HTTPException as fallback_exc:
                            if fallback_exc.status_code in {429, 502, 503, 504}:
                                processing_errors.append(
                                    core.serialize_processing_error(
                                        fallback_exc, default_stage="entity_extraction"
                                    )
                                )
                                core.log_event(
                                    logging.WARNING,
                                    "Chunked text fallback also failed; returning partial multimodal result",
                                    step="partial_fallback",
                                    status="fallback",
                                    upstream_service=getattr(fallback_exc, "upstream_service", "openai"),
                                    details=str(fallback_exc.detail),
                                )
                                continue
                            raise
                    elif exc.status_code in {429, 502, 503, 504}:
                        processing_errors.append(
                            core.serialize_processing_error(exc, default_stage="entity_extraction")
                        )
                        core.log_event(
                            logging.WARNING,
                            "Continuing with partial result after multimodal upstream failure",
                            step="partial_fallback",
                            status="fallback",
                            upstream_service=getattr(exc, "upstream_service", "openai"),
                            details=str(exc.detail),
                        )
                        continue
                    else:
                        raise
            else:
                strategy, metrics = core.choose_processing_strategy(llm_segments)
                single_call_input = core.build_single_call_input(llm_segments)
                if strategy == "single_call" and core.single_call_payload_too_large(single_call_input):
                    core.log_event(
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
                        result = await core.process_single_document_call(llm_segments)
                    except HTTPException as exc:
                        if exc.status_code == 502 and exc.detail == "Invalid upstream response.":
                            core.log_event(
                                logging.INFO,
                                "Single-call extraction failed validation; falling back to chunked",
                                step="strategy_fallback",
                                status="fallback",
                            )
                            try:
                                result = await core.process_chunked_document_call(llm_segments)
                            except HTTPException as fallback_exc:
                                if fallback_exc.status_code in {429, 502, 503, 504}:
                                    processing_errors.append(
                                        core.serialize_processing_error(
                                            fallback_exc, default_stage="entity_extraction"
                                        )
                                    )
                                    core.log_event(
                                        logging.WARNING,
                                        "Chunked fallback also failed; returning partial text result",
                                        step="partial_fallback",
                                        status="fallback",
                                        upstream_service=getattr(fallback_exc, "upstream_service", "openai"),
                                        details=str(fallback_exc.detail),
                                    )
                                    continue
                                raise
                        elif exc.status_code in {429, 502, 503, 504}:
                            processing_errors.append(
                                core.serialize_processing_error(exc, default_stage="entity_extraction")
                            )
                            core.log_event(
                                logging.WARNING,
                                "Continuing with partial result after text extraction upstream failure",
                                step="partial_fallback",
                                status="fallback",
                                upstream_service=getattr(exc, "upstream_service", "openai"),
                                details=str(exc.detail),
                            )
                            continue
                        else:
                            raise
                else:
                    try:
                        result = await core.process_chunked_document_call(llm_segments)
                    except HTTPException as exc:
                        if exc.status_code in {429, 502, 503, 504}:
                            processing_errors.append(
                                core.serialize_processing_error(exc, default_stage="entity_extraction")
                            )
                            core.log_event(
                                logging.WARNING,
                                "Continuing with partial result after chunked upstream failure",
                                step="partial_fallback",
                                status="fallback",
                                upstream_service=getattr(exc, "upstream_service", "openai"),
                                details=str(exc.detail),
                            )
                            continue
                        raise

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
            extracted_results.append(result)
    finally:
        core.clear_uploaded_file_payloads(file_payloads)
        core.clear_visual_pages(processed_visual_pages)

    if not found_extractable_segments:
        raise HTTPException(status_code=400, detail="No extractable content found in uploaded files.")
    if not extracted_results and not processing_errors:
        raise HTTPException(status_code=400, detail="No processable document content found.")

    deduped_entities = (
        core.deduplicate_entities([entity for result in extracted_results for entity in result.entities])
        if extracted_results
        else []
    )
    deduped_relationships = (
        core.deduplicate_relationships(
            [relationship for result in extracted_results for relationship in result.relationships]
        )
        if extracted_results
        else []
    )
    merged_entities = core.merge_entities(deduped_entities) if deduped_entities else []
    merged_relationships = core.merge_relationships(deduped_relationships) if deduped_relationships else []
    ambiguities = [ambiguity for result in extracted_results for ambiguity in result.ambiguities] if extracted_results else []

    final_output = core.post_process_final_output(
        FinalUBOResult.model_validate(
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
        ),
        all_segments,
        ambiguities,
    )
    payload = core.build_response_payload(final_output)
    core.clear_document_segments(all_segments)
    if processing_errors:
        payload["partial"] = True
        payload["processing_errors"] = processing_errors
    return payload


async def extract(files: list[UploadFile]):
    core = _core()

    core.purge_expired_jobs()
    file_payloads: list = []
    try:
        for uploaded_file in files:
            raw = await core.read_upload_bytes(uploaded_file)
            core.validate_upload(uploaded_file, raw)
            file_payloads.append(
                core.UploadedFilePayload(
                    filename=uploaded_file.filename or "",
                    content_type=(uploaded_file.content_type or "").lower(),
                    raw=raw,
                )
            )
        payload = await core.extract_payload_from_uploads(file_payloads)
        core.log_event(logging.INFO, "Extraction completed", step="response", status="ok")
        return core.JSONResponse(payload, headers={core.REQUEST_ID_HEADER: core.request_id_ctx.get()})
    finally:
        core.clear_uploaded_file_payloads(file_payloads)
