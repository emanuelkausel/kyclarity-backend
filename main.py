"""Application entrypoint plus a narrow transitional compatibility surface.

Production wiring should import concrete modules directly. This module keeps a
small explicit export list for older tests and local tooling while exposing the
real FastAPI app without the previous module-alias hack.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
import types

from fastapi import HTTPException

import domain.deduplication as _deduplication_module
import domain.logging_utils as _logging_utils_module
import services.extraction_service as _extraction_service_module
import services.ingestion_service as _ingestion_service_module
import services.job_handlers as _job_handlers_module
import services.job_service as _job_service_module
import services.operations_service as _operations_service_module
import services.postprocess_service as _postprocess_service_module
import services.upload_service as _upload_service_module
from api.app_factory import create_app
from config.runtime import (
    HYBRID_EXTRACTION_PROMPT,
    DEBUG_ENDPOINTS_ENABLED,
    DEBUG_ENDPOINTS_TOKEN,
    JOB_RETENTION_COMPLETED_SECONDS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_VISUAL_PAGES_PER_CALL,
    MAX_VISUAL_PAGES_VISION,
    OCR_NOISE_THRESHOLD,
    OPENAI_ENABLE_PROMPT_CACHING,
    OPENAI_INCLUDE_SOURCE_METADATA,
    OPENAI_MAX_BASE64_BYTES,
    OPENAI_MAX_RETRIES,
    OPENAI_MODEL,
    OPENAI_RETRY_JITTER_SECONDS,
    OPENAI_SERVICE_TIER,
    PRIVACY_STRICT_MINIMIZATION,
    PUBLIC_ERROR_INCLUDE_DETAILS,
    RESPONSE_INCLUDE_EVIDENCE_TEXT,
    RESPONSE_INCLUDE_LEGACY_IDS,
    RESPONSE_INCLUDE_SOURCE_FILE,
    SINGLE_CALL_MAX_PAGES,
    SINGLE_CALL_MAX_RELEVANT_CHARS,
    TEXT_EXTRACTION_PROMPT,
    VISION_EXTRACTION_PROMPT,
    DocumentChunk,
    DocumentSegment,
    ExtractionJob,
    FileIngestionPlan,
    PdfInspectionResult,
    ProcessingStrategyMetrics,
    UploadedFilePayload,
    VisualDocumentPage,
)
from domain.deduplication import (
    deduplicate_entities,
    deduplicate_relationships,
    merge_entities,
    merge_relationship_pair,
    merge_relationships,
    normalize_entity,
    normalize_relationship,
)
from domain.logging_utils import build_error_response, logger
from domain.privacy import sanitize_text_for_logs, sanitize_value_for_logging
from domain.target_resolution import resolve_shareholder_target_entity, resolve_target_entity
from schemas import ChunkExtractionResult, FinalUBOResult
from services.auth_service import reset_auth_runtime_state
from services.cache_service import extract_base64_bytes_from_data_url, extraction_result_cache, normalize_cache_payload
from services.extraction_service import (
    build_json_schema,
    build_openai_input_parts,
    call_openai_structured,
    extract,
    extract_payload_from_uploads,
    process_chunked_document_call,
    process_single_document_call,
    retry_openai_call,
    select_extraction_prompt,
)
from services.ingestion_service import (
    build_visual_page_from_image,
    classify_document_structure,
    detect_input_kind,
    extract_text_from_generic_bytes,
    inspect_pdf_character,
    render_pdf_pages_to_images,
    route_uploaded_file,
)
from services.job_service import extraction_jobs, minimize_payload_for_retention, purge_expired_jobs, request_id_job_index
from services.job_worker import reset_job_worker_state
from services.job_spool_service import reset_job_spool_store
from services.openai_service import UpstreamServiceError, client, upstream_health_state
from services.runtime_state_store import reset_runtime_state_store
from services.parser_service import (
    detect_currency,
    detect_entity_jurisdiction,
    extract_registration_number,
    extract_share_capital,
    extract_shareholder_contributions,
    normalize_ownership_percent,
    parse_money_amount,
    parse_register_subject_entity,
    recover_contributions_from_extracted_evidence,
)
from services.postprocess_service import build_response_payload, post_process_final_output
from services.relationship_service import (
    build_ownership_consistency_notes,
    compute_share_percentages,
    filter_irrelevant_relationships,
    normalize_ownership_graph,
    repair_relationship_targets,
    validate_relationship_graph,
)
from services.routing_service import (
    adaptive_chunk_segments,
    build_deterministic_document_facts,
    build_single_call_input,
    choose_processing_strategy,
    dedupe_chunks,
    filter_relevant_segments,
    prepare_segments_for_llm,
    prepare_visual_pages_for_llm,
    score_segment_relevance,
    single_call_payload_too_large,
    split_plan_for_operational_classes,
    split_text_for_chunking,
)
from services.ubo_service import add_fn_ambiguity_notes, build_ubo_analysis

app = create_app()

# The explicit module graph now lives outside ``main.py``. A small amount of
# legacy test/tooling code still monkeypatches ``main`` directly, so this shim
# forwards selected assignments to the canonical owning modules instead of
# reintroducing a broad facade or module-alias hack.
_COMPATIBILITY_PROXY_TARGETS = {
    "OPENAI_MAX_RETRIES": [_extraction_service_module],
    "OPENAI_RETRY_JITTER_SECONDS": [_extraction_service_module],
    "OPENAI_MODEL": [_extraction_service_module],
    "OPENAI_SERVICE_TIER": [_extraction_service_module],
    "OPENAI_ENABLE_PROMPT_CACHING": [_extraction_service_module],
    "OPENAI_MAX_BASE64_BYTES": [_ingestion_service_module],
    "MAX_UPLOAD_SIZE_BYTES": [_upload_service_module],
    "JOB_RETENTION_COMPLETED_SECONDS": [_job_service_module],
    "PUBLIC_ERROR_INCLUDE_DETAILS": [_logging_utils_module],
    "RESPONSE_INCLUDE_EVIDENCE_TEXT": [_postprocess_service_module],
    "RESPONSE_INCLUDE_LEGACY_IDS": [_postprocess_service_module],
    "RESPONSE_INCLUDE_SOURCE_FILE": [_postprocess_service_module],
    "extract_text_from_generic_bytes": [_ingestion_service_module],
    "inspect_pdf_character": [_ingestion_service_module],
    "render_pdf_pages_to_images": [_ingestion_service_module],
    "route_uploaded_file": [_ingestion_service_module, _extraction_service_module, _operations_service_module],
    "build_deterministic_document_facts": [_extraction_service_module],
    "choose_processing_strategy": [_extraction_service_module],
    "build_single_call_input": [_extraction_service_module],
    "single_call_payload_too_large": [_extraction_service_module],
    "process_single_document_call": [_extraction_service_module, _operations_service_module],
    "process_chunked_document_call": [_extraction_service_module],
    "extract_payload_from_uploads": [_extraction_service_module, _job_handlers_module],
    "call_openai_structured": [_extraction_service_module],
    "retry_openai_call": [_extraction_service_module],
    "deduplicate_entities": [_deduplication_module, _extraction_service_module],
    "deduplicate_relationships": [_deduplication_module, _extraction_service_module],
}


class _CompatibilityModule(types.ModuleType):
    def __setattr__(self, name, value):
        if name == "process_single_document_call" and callable(value):
            target_callable = value

            async def _compat_process_single_document_call(*args, **kwargs):
                if "document_class" not in inspect.signature(target_callable).parameters:
                    kwargs.pop("document_class", None)
                return await target_callable(*args, **kwargs)

            value = _compat_process_single_document_call
        for module in _COMPATIBILITY_PROXY_TARGETS.get(name, []):
            setattr(module, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _CompatibilityModule

__all__ = [
    "ChunkExtractionResult",
    "DocumentChunk",
    "DocumentSegment",
    "ExtractionJob",
    "FileIngestionPlan",
    "FinalUBOResult",
    "DEBUG_ENDPOINTS_ENABLED",
    "DEBUG_ENDPOINTS_TOKEN",
    "HTTPException",
    "HYBRID_EXTRACTION_PROMPT",
    "JOB_RETENTION_COMPLETED_SECONDS",
    "MAX_UPLOAD_SIZE_BYTES",
    "MAX_VISUAL_PAGES_PER_CALL",
    "MAX_VISUAL_PAGES_VISION",
    "OCR_NOISE_THRESHOLD",
    "OPENAI_ENABLE_PROMPT_CACHING",
    "OPENAI_INCLUDE_SOURCE_METADATA",
    "OPENAI_MAX_BASE64_BYTES",
    "OPENAI_MAX_RETRIES",
    "OPENAI_MODEL",
    "OPENAI_RETRY_JITTER_SECONDS",
    "OPENAI_SERVICE_TIER",
    "PRIVACY_STRICT_MINIMIZATION",
    "PUBLIC_ERROR_INCLUDE_DETAILS",
    "PdfInspectionResult",
    "ProcessingStrategyMetrics",
    "RESPONSE_INCLUDE_EVIDENCE_TEXT",
    "RESPONSE_INCLUDE_LEGACY_IDS",
    "RESPONSE_INCLUDE_SOURCE_FILE",
    "SINGLE_CALL_MAX_PAGES",
    "SINGLE_CALL_MAX_RELEVANT_CHARS",
    "TEXT_EXTRACTION_PROMPT",
    "UploadedFilePayload",
    "UpstreamServiceError",
    "VISION_EXTRACTION_PROMPT",
    "VisualDocumentPage",
    "adaptive_chunk_segments",
    "add_fn_ambiguity_notes",
    "app",
    "asyncio",
    "build_deterministic_document_facts",
    "build_error_response",
    "build_json_schema",
    "build_openai_input_parts",
    "build_ownership_consistency_notes",
    "build_response_payload",
    "build_single_call_input",
    "build_ubo_analysis",
    "build_visual_page_from_image",
    "call_openai_structured",
    "choose_processing_strategy",
    "classify_document_structure",
    "client",
    "compute_share_percentages",
    "dedupe_chunks",
    "deduplicate_entities",
    "deduplicate_relationships",
    "detect_currency",
    "detect_entity_jurisdiction",
    "detect_input_kind",
    "extract",
    "extract_base64_bytes_from_data_url",
    "extract_payload_from_uploads",
    "extract_registration_number",
    "extract_share_capital",
    "extract_shareholder_contributions",
    "extract_text_from_generic_bytes",
    "extraction_jobs",
    "extraction_result_cache",
    "filter_irrelevant_relationships",
    "filter_relevant_segments",
    "inspect_pdf_character",
    "logger",
    "merge_entities",
    "merge_relationship_pair",
    "merge_relationships",
    "minimize_payload_for_retention",
    "normalize_cache_payload",
    "normalize_entity",
    "normalize_ownership_graph",
    "normalize_ownership_percent",
    "normalize_relationship",
    "parse_money_amount",
    "parse_register_subject_entity",
    "post_process_final_output",
    "prepare_segments_for_llm",
    "prepare_visual_pages_for_llm",
    "process_chunked_document_call",
    "process_single_document_call",
    "purge_expired_jobs",
    "recover_contributions_from_extracted_evidence",
    "render_pdf_pages_to_images",
    "repair_relationship_targets",
    "request_id_job_index",
    "reset_job_worker_state",
    "reset_job_spool_store",
    "reset_auth_runtime_state",
    "reset_runtime_state_store",
    "resolve_shareholder_target_entity",
    "resolve_target_entity",
    "retry_openai_call",
    "route_uploaded_file",
    "sanitize_text_for_logs",
    "sanitize_value_for_logging",
    "score_segment_relevance",
    "select_extraction_prompt",
    "single_call_payload_too_large",
    "split_plan_for_operational_classes",
    "split_text_for_chunking",
    "upstream_health_state",
    "validate_relationship_graph",
]
