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
import re
import secrets
import time
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError
from pydantic import BaseModel, ValidationError

from config.runtime import (
    AI_DOCUMENT_REVIEW_MAX_DOCUMENTS,
    AI_DOCUMENT_REVIEW_MAX_PAGES,
    AI_DOCUMENT_REVIEW_MAX_TEXT_CHARS,
    AI_DOCUMENT_REVIEW_TIMEOUT_SECONDS,
    CHUNK_CHAR_LIMIT,
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    DocumentChunk,
    ENABLE_AI_DOCUMENT_REVIEW,
    HYBRID_EXTRACTION_PROMPT,
    JOB_PROCESSING_TIMEOUT_SECONDS,
    MAX_VISUAL_PAGES_HYBRID,
    MAX_VISUAL_PAGES_PER_CALL,
    MAX_VISUAL_PAGES_PER_CALL_VISION,
    MAX_VISUAL_PAGES_VISION,
    OPENAI_ENABLE_PROMPT_CACHING,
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
from config.jurisdictions import JURISDICTIONS_CONFIG, normalize_austrian_registration_number
from domain.deduplication import (
    deduplicate_entities,
    deduplicate_relationships,
    merge_entities,
    merge_relationships,
    normalize_entity,
    normalize_relationship,
)
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    normalize_company_display_name,
    normalize_whitespace,
    transliterate_text,
)
from domain.privacy import (
    OutboundPrivacyError,
    VISION_INPUT_WITHHELD_AMBIGUITY,
    clear_document_segments,
    clear_uploaded_file_payloads,
    clear_visual_pages,
    prepare_external_model_payload,
    privacy_transform_text_for_upstream,
)
from parsers.share_capital import detect_currency, extract_money_amount_candidates
from schemas import ChunkExtractionResult, Entity, EvidenceReference, FinalUBOResult, Relationship
from services.cache_service import (
    build_extraction_cache_key,
    estimate_payload_size,
    get_cached_extraction_result,
    store_cached_extraction_result,
)
from services.ai_document_review import (
    AI_DOCUMENT_REVIEW_INSTRUCTIONS,
    AIDocumentReviewResult,
    AIReviewPrivacyError,
    UpstreamAIDocumentReview,
    aggregate_ai_reviews,
    build_ai_review_plan,
    unavailable_ai_review,
    validate_ai_review_response,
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
from services.postprocess_service import (
    build_fast_chart_partial_output,
    build_identity_response_payload,
    build_response_payload,
    maybe_public_field,
    post_process_final_output,
)
from services.document_metadata import build_document_metadata
from services.registry.reconciliation import extracted_company_from_corporate_payload, maybe_attach_registry_check
from services.routing_service import (
    adaptive_chunk_segments,
    build_deterministic_document_facts,
    build_single_call_input,
    choose_processing_strategy,
    operational_class_for_document_class,
    prepare_segments_for_llm,
    prepare_visual_pages_for_llm,
    redact_identity_lines_for_non_identity_task,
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


def _document_extraction_method(plan) -> str:
    """Describe the local source path without exposing filename metadata upstream."""

    if plan.pipeline == "text":
        return "native_text"
    if plan.pipeline == "vision":
        return "ocr_or_vision"
    if plan.pipeline == "hybrid":
        return "native_text_and_ocr"
    return "local_ingestion"


def _apply_document_context(plan, *, source_document_id: str) -> None:
    """Attach request-local document identity to all transient plan artifacts."""

    extraction_method = _document_extraction_method(plan)
    plan.source_document_id = source_document_id
    plan.extraction_method = extraction_method
    for segment in plan.segments:
        segment.source_document_id = source_document_id
        segment.extraction_method = segment.extraction_method or extraction_method
    for segment in plan.relevant_segments:
        segment.source_document_id = source_document_id
        segment.extraction_method = segment.extraction_method or extraction_method
    for visual_page in plan.visual_pages:
        visual_page.source_document_id = source_document_id


def _evidence_page_from_segments(evidence_text: str, segments: list) -> int | None:
    """Locate copied evidence on exactly one physical page, otherwise fail closed."""

    normalized_evidence = _normalize_evidence_for_binding(evidence_text)
    if not normalized_evidence:
        return None
    matched_pages = {
        segment.page
        for segment in segments
        if segment.page is not None
        and normalized_evidence in _normalize_evidence_for_binding(segment.text)
    }
    return next(iter(matched_pages)) if len(matched_pages) == 1 else None


def _normalize_evidence_for_binding(value: str | None) -> str:
    """Normalize benign OCR/layout drift without weakening semantic matching.

    The normalization is intentionally narrow: Unicode presentation variants,
    soft hyphens, line-wrapped words, whitespace and spacing before a percent
    sign may differ between OCR and a model quote. Digits, word order and role
    terms remain untouched so a nearby but different assertion cannot match.
    """

    normalized = unicodedata.normalize("NFKC", value or "")
    normalized = normalized.replace("\u00ad", "").replace("\u200b", "")
    normalized = re.sub(
        r"(?<=\w)[\-\u2010\u2011]\s*\r?\n\s*(?=\w)",
        "",
        normalized,
    )
    normalized = re.sub(r"\s*%", "%", normalized)
    return " ".join(normalized.split()).casefold()


def _evidence_is_bound_to_document(evidence_text: str, segments: list) -> bool:
    """Return whether a quoted assertion occurs in the local document text.

    Plain-text uploads do not have a physical page number. They can still bind
    model evidence to the request-local document and filename, while leaving
    ``page`` unset. Requiring a page would discard valid, exactly quoted facts
    from every page-less text input.
    """

    normalized_evidence = _normalize_evidence_for_binding(evidence_text)
    return bool(normalized_evidence) and any(
        normalized_evidence in _normalize_evidence_for_binding(segment.text)
        for segment in segments
    )


def _segments_bound_by_evidence(evidence_text: str, segments: list) -> list:
    """Return only local segments that contain the model's quoted evidence."""

    normalized_evidence = _normalize_evidence_for_binding(evidence_text)
    if not normalized_evidence:
        return []
    return [
        segment
        for segment in segments
        if normalized_evidence in _normalize_evidence_for_binding(segment.text)
    ]


def _claim_value_is_supported(value: str | None, bound_contexts: list[Any]) -> bool:
    """Require a material model value to occur in its narrow evidence context."""

    if not value:
        return True
    normalized_value = canonicalize_name(
        transliterate_text(normalize_company_display_name(str(value)))
    )
    compact_value = re.sub(r"[^a-z0-9]", "", transliterate_text(str(value)))
    for context in bound_contexts:
        context_text = context if isinstance(context, str) else getattr(context, "text", "")
        source_text = normalize_company_display_name(context_text or "")
        normalized_source = canonicalize_name(transliterate_text(source_text))
        if normalized_value and normalized_value in normalized_source:
            return True
        compact_source = re.sub(r"[^a-z0-9]", "", transliterate_text(source_text))
        if len(compact_value) >= 5 and compact_value in compact_source:
            return True
    return False


def _semantic_evidence_windows(evidence_text: str | None) -> list[str]:
    """Return bounded line/clause windows from one authenticated model quote.

    Evidence validation deliberately operates on the quoted assertion rather
    than the complete page. Adjacent lines are joined only in groups of at most
    three so a register header may bind its immediately following row without
    allowing an unrelated percentage elsewhere on the page to authenticate it.
    """

    raw = unicodedata.normalize("NFKC", evidence_text or "")
    raw = raw.replace("\u00ad", "").replace("\u200b", "")
    raw = re.sub(r"(?<=\w)[\-\u2010\u2011]\s*\r?\n\s*(?=\w)", "", raw)
    units = [
        normalize_whitespace(unit)
        for line in raw.splitlines() or [raw]
        for unit in re.split(r"(?<=[.!?;])\s+|\s*\|\s*", line)
        if normalize_whitespace(unit)
    ]
    if not units and normalize_whitespace(raw):
        units = [normalize_whitespace(raw)]
    windows: list[str] = []
    for start in range(len(units)):
        for width in range(1, min(3, len(units) - start) + 1):
            window = " ".join(units[start : start + width])
            if len(window) <= 800:
                windows.append(window)
    full_quote = normalize_whitespace(raw)
    if full_quote and len(full_quote) <= 800 and len(units) <= 3:
        windows.append(full_quote)
    return list(dict.fromkeys(windows))


def _semantic_evidence_clauses(
    evidence_text: str | None,
    *,
    deduplicate: bool = True,
) -> list[str]:
    """Return individual assertion clauses without cross-sentence borrowing.

    General field binding may legitimately use a short header-and-value window,
    but ownership and lifecycle conclusions have a higher semantic burden.  A
    marker in a neighbouring sentence about another company must never
    authenticate the requested subject merely because both sentences appeared
    in the same model quote.
    """

    raw = unicodedata.normalize("NFKC", evidence_text or "")
    raw = raw.replace("\u00ad", "").replace("\u200b", "")
    raw = re.sub(r"(?<=\w)[\-\u2010\u2011]\s*\r?\n\s*(?=\w)", "", raw)
    clauses = [
        normalize_whitespace(clause)
        for line in raw.splitlines() or [raw]
        for clause in re.split(r"(?<=[.!?;])\s+|\s*\|\s*", line)
        if normalize_whitespace(clause)
    ]
    # Public evidence is bounded to 800 characters later in the same trust
    # boundary. Validate that exact leading assertion region rather than
    # discarding a valid clause merely because trailing OCR noise is long.
    bounded_clauses = [clause[:800] for clause in clauses]
    return list(dict.fromkeys(bounded_clauses)) if deduplicate else bounded_clauses


_EXPLICIT_SUBJECT_LABEL = re.compile(
    r"^(?:company(?:\s+name)?|target(?:\s+company)?|subject|firma|firmenname|"
    r"gesellschaft|unternehmen|zielunternehmen)\s*[:\-]\s*(?P<name>.+?)\s*$",
    re.I,
)


def _is_explicit_subject_anchor(clause: str, subject_name: str) -> bool:
    """Recognize a standalone or labeled subject header, never a narrative sentence."""

    normalized_subject = canonicalize_name(subject_name)
    if not normalized_subject:
        return False
    if canonicalize_name(clause) == normalized_subject:
        return True
    labeled = _EXPLICIT_SUBJECT_LABEL.fullmatch(clause.strip())
    return bool(
        labeled
        and canonicalize_name(labeled.group("name")) == normalized_subject
    )


def _subject_bound_evidence_clauses(
    evidence_text: str | None,
    subject_name: str | None,
    *,
    local_claim_label: re.Pattern[str],
) -> list[str]:
    """Add only explicitly labeled claims adjacent to an unambiguous subject header.

    Register tables commonly put the target company on one line and a labeled
    ownership/status field on the next. Treat that two-line pair as one narrow
    assertion, while never joining general neighbouring sentences where a
    marker belonging to another company could leak across the boundary.
    """

    # Keep repetitions while deciding adjacency. Deduplicating first could
    # accidentally turn originally separated lines into a synthetic pair.
    clauses = _semantic_evidence_clauses(evidence_text, deduplicate=False)
    if not subject_name:
        return clauses
    bound = list(clauses)
    for index, clause in enumerate(clauses[:-1]):
        following = clauses[index + 1]
        if not _is_explicit_subject_anchor(clause, subject_name):
            continue
        if not local_claim_label.match(following):
            continue
        combined = f"{clause} {following}"
        if len(combined) <= 800:
            bound.append(combined)
    return list(dict.fromkeys(bound))


def _ownership_percent_is_supported(
    value: float | None,
    bound_contexts: list[Any],
    *,
    owner_name: str | None = None,
    target_name: str | None = None,
) -> bool:
    """Verify a percentage in the same local assertion as both endpoints."""

    if value is None:
        return True
    for context in bound_contexts:
        context_text = context if isinstance(context, str) else getattr(context, "text", "")
        for match in re.finditer(
            r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*(?:%|percent\b|prozent\b)",
            context_text or "",
            re.I,
        ):
            try:
                parsed = float(match.group(1).replace(",", "."))
            except ValueError:
                continue
            if abs(parsed - float(value)) > 0.05:
                continue
            if owner_name:
                # A second shareholder and percentage may appear in the same
                # OCR line. Bind the number to its comma/semicolon-delimited
                # local assertion so Alice's 60% cannot validate Bob's 40%.
                previous_boundary = max(
                    (context_text or "").rfind(delimiter, 0, match.start())
                    for delimiter in (",", ";", "|", "\n")
                )
                following_boundaries = [
                    boundary
                    for delimiter in (",", ";", "|", "\n")
                    if (boundary := (context_text or "").find(delimiter, match.end())) >= 0
                ]
                next_boundary = min(following_boundaries, default=len(context_text or ""))
                assertion_slice = (context_text or "")[previous_boundary + 1 : next_boundary]
                if not _claim_value_is_supported(owner_name, [assertion_slice]):
                    continue
                if target_name and not _claim_value_is_supported(
                    target_name,
                    [assertion_slice],
                ):
                    continue
            return True
    return False


OWNERSHIP_ASSERTION_MARKER = re.compile(
    r"\b(?:owns?|ownership|owner|shareholders?|gesellschafter(?:/in|in|innen)?|"
    r"beteilig(?:t|ung)|anteile?|gesch[aä]ftsanteile?|h[aä]lt|haelt|holds?|stake|"
    r"stammeinlage|kommanditeinlage|subscribed\s+by)\b",
    re.I,
)
OWNERSHIP_LOCAL_CLAUSE_LABEL = re.compile(
    r"^(?:shareholders?|owners?|ownership|gesellschafter(?:/in|in|innen)?|"
    r"beteiligung|anteile?|gesch[aä]ftsanteile?|stammeinlage|kommanditeinlage)\s*[:\-]"
    # A header-relative row must not name a separate target. If it does, that
    # target has to appear directly in the assertion and is evaluated as an
    # ordinary clause instead of borrowing the preceding header.
    r"(?!.*\b(?:of|in|at|for|an|von)\b).+$",
    re.I,
)


def _ownership_semantic_windows(payload: dict[str, Any], evidence_text: str) -> list[str]:
    """Return clauses that bind endpoints, role, and the asserted economics."""

    supported: list[str] = []
    for clause in _subject_bound_evidence_clauses(
        evidence_text,
        payload.get("to_entity_name"),
        local_claim_label=OWNERSHIP_LOCAL_CLAUSE_LABEL,
    ):
        if not OWNERSHIP_ASSERTION_MARKER.search(clause):
            continue
        if not _claim_value_is_supported(payload.get("from_entity_name"), [clause]):
            continue
        if not _claim_value_is_supported(payload.get("to_entity_name"), [clause]):
            continue
        ownership_percent = payload.get("ownership_percent")
        has_capital_value = any(
            payload.get(field_name) is not None
            for field_name in ("amount", "paid_amount")
        )
        # A role word alone is insufficient for an ownership/UBO edge.  The
        # model must expose the concrete percentage or capital assertion that
        # can be checked deterministically in this same clause.
        if ownership_percent is None and not has_capital_value:
            continue
        if ownership_percent is not None and not _ownership_percent_is_supported(
            ownership_percent,
            [clause],
            owner_name=payload.get("from_entity_name"),
            target_name=payload.get("to_entity_name"),
        ):
            continue
        if has_capital_value and not _economic_claims_are_supported(payload, [clause]):
            continue
        supported.append(clause)
    return supported


STATUS_MARKERS: dict[str, re.Pattern[str]] = {
    "bankruptcy": re.compile(
        r"\b(?:bankrupt(?:cy)?|konkurs(?:verfahren)?|zahlungsunf[aä]hig)\b",
        re.I,
    ),
    "insolvency": re.compile(
        r"\b(?:insolven[zt]|insolvency|konkurs|bankrupt(?:cy)?|masseverfahren|"
        r"sanierungsverfahren|zahlungsunf[aä]hig)\b",
        re.I,
    ),
    "dissolved": re.compile(
        r"\b(?:aufgel[oö]st|aufl[oö]sung|gel[oö]scht|l[oö]schung|dissolved|"
        r"liquidation|liquidiert)\b",
        re.I,
    ),
    "active": re.compile(
        r"\b(?:active|aktiv|aufrecht)\b",
        re.I,
    ),
    "restructuring": re.compile(
        r"\b(?:restructuring|sanierungsverfahren|reorganisation)\b",
        re.I,
    ),
}
STATUS_LOCAL_CLAUSE_LABEL = re.compile(
    r"^(?:status|company\s+status|firmenstatus|gesellschaftsstatus|lifecycle\s+status|"
    r"insolvenzstatus)\s*[:\-]\s*(?:active|aktiv|aufrecht|registered|bankrupt(?:cy)?|"
    r"insolven[zt]|konkurs|dissolved|aufgel[oö]st|gel[oö]scht|liquidiert|liquidation|"
    r"restructuring|sanierungsverfahren|reorganisation)\s*[.]?$",
    re.I,
)


def _status_claim_is_supported(
    status: str | None,
    evidence_text: str | None,
    *,
    subject_name: str | None = None,
) -> bool:
    """Require a locally bound lifecycle marker compatible with the status."""

    normalized_status = canonicalize_name(status or "")
    if not normalized_status:
        return True
    requires_literal_status = False
    if "bankrupt" in normalized_status:
        marker = STATUS_MARKERS["bankruptcy"]
    elif "insolven" in normalized_status or "konkurs" in normalized_status:
        marker = STATUS_MARKERS["insolvency"]
    elif "dissolv" in normalized_status or "liquid" in normalized_status or "geloescht" in normalized_status:
        marker = STATUS_MARKERS["dissolved"]
    elif "restructur" in normalized_status or "sanierung" in normalized_status:
        marker = STATUS_MARKERS["restructuring"]
    elif normalized_status in {"active", "aktiv", "registered", "aufrecht"}:
        marker = STATUS_MARKERS["active"]
    else:
        # Unknown material statuses cannot be inferred from a generic lifecycle
        # word. They must appear literally alongside a lifecycle marker and the
        # bound subject, or the model could turn "active" into "suspended".
        marker = re.compile(
            "|".join(pattern.pattern for pattern in STATUS_MARKERS.values()),
            re.I,
        )
        requires_literal_status = True
    if not subject_name:
        return bool(
            marker.search(evidence_text or "")
            and (
                not requires_literal_status
                or _claim_value_is_supported(status, [evidence_text or ""])
            )
        )
    return any(
        marker.search(clause)
        and _claim_value_is_supported(subject_name, [clause])
        and (
            not requires_literal_status
            or _claim_value_is_supported(status, [clause])
        )
        for clause in _subject_bound_evidence_clauses(
            evidence_text,
            subject_name,
            local_claim_label=STATUS_LOCAL_CLAUSE_LABEL,
        )
    )


def _economic_claims_are_supported(payload: dict[str, Any], bound_contexts: list[Any]) -> bool:
    """Verify one model-supplied economic tuple against its bound source text.

    Amount, paid amount, currency and their semantic kind form one material
    assertion. Keeping only a fabricated subset could still influence later
    capital reconciliation, so any unsupported member invalidates the tuple.
    """

    amount_values = [
        float(value)
        for field_name in ("amount", "paid_amount")
        if (value := payload.get(field_name)) is not None
    ]
    currency = str(payload.get("currency") or "").strip().upper() or None
    if not amount_values and currency is None and payload.get("amount_kind") is None:
        return True
    if payload.get("amount_kind") is not None and not amount_values:
        return False

    candidates = [
        candidate
        for context in bound_contexts
        for candidate in extract_money_amount_candidates(
            context if isinstance(context, str) else getattr(context, "text", "")
        )
    ]
    if any(
        not any(abs(float(candidate.amount) - expected) <= 0.01 for candidate in candidates)
        for expected in amount_values
    ):
        return False
    if currency is not None:
        observed_currencies = {
            str(candidate.currency).upper()
            for candidate in candidates
            if candidate.currency
        }
        observed_currencies.update(
            detected
            for context in bound_contexts
            if (
                detected := detect_currency(
                    context if isinstance(context, str) else getattr(context, "text", "")
                )
            )
        )
        if currency not in observed_currencies:
            return False
    return True


def _stamp_result_document_provenance(
    result: ChunkExtractionResult,
    *,
    source_document_id: str | None,
    source_file: str | None,
    segments: list,
    fallback_method: str,
    preserve_existing_method: bool = False,
    trust_supplied_local_pages: bool = False,
    trust_previously_stamped_local_pages: bool = False,
) -> ChunkExtractionResult:
    """Bind extracted facts to the current local document boundary.

    Source identifiers are transport metadata and must never be accepted from
    an upstream model. Existing methods can be retained only for facts already
    produced or stamped by a trusted local stage.
    """

    valid_pages = {segment.page for segment in segments if segment.page is not None}

    def resolved_page(
        evidence_text: str,
        supplied_page: int | None,
        *,
        allow_single_page_fallback: bool,
        trust_supplied_page: bool = False,
    ) -> int | None:
        if supplied_page in valid_pages:
            if trust_supplied_page:
                return supplied_page
            normalized_evidence = _normalize_evidence_for_binding(evidence_text)
            if not normalized_evidence or any(
                segment.page == supplied_page
                and normalized_evidence in _normalize_evidence_for_binding(segment.text)
                for segment in segments
            ):
                return supplied_page
        inferred_page = _evidence_page_from_segments(evidence_text, segments)
        if inferred_page is not None:
            return inferred_page
        # Composite parser evidence is not necessarily a verbatim substring.
        # A single physical page still gives an unambiguous local page binding;
        # multi-page documents remain unset unless their evidence can be found.
        return (
            next(iter(valid_pages))
            if allow_single_page_fallback and len(valid_pages) == 1
            else None
        )

    dropped_fact_kinds: list[str] = []
    stripped_fact_fields: list[str] = []

    def stamp_fact(fact: Entity | Relationship) -> Entity | Relationship | None:
        payload = fact.model_dump()
        was_locally_stamped = bool(
            trust_previously_stamped_local_pages
            and payload.get("source_document_id") == source_document_id
            and payload.get("extraction_method")
            in {
                "deterministic_parser",
                "deterministic_chart",
                "deterministic_derived",
                "native_text",
                "ocr_or_vision",
                "native_text_and_ocr",
            }
        )
        payload["source_document_id"] = source_document_id
        payload["source_file"] = source_file
        payload["extraction_method"] = (
            payload.get("extraction_method")
            if preserve_existing_method and payload.get("extraction_method")
            else fallback_method
        )
        evidence_text = payload.get("evidence_text") or ""
        # Only locally controlled parser/ingestion methods may bind composite
        # evidence to a sole page without an exact text match. LLM assertions
        # must never gain stronger provenance merely because a file has one page.
        allow_composite_page = not str(payload["extraction_method"] or "").startswith("llm_")
        payload["page"] = resolved_page(
            evidence_text,
            payload.get("page"),
            allow_single_page_fallback=allow_composite_page,
            trust_supplied_page=trust_supplied_local_pages or was_locally_stamped,
        )

        # Every model assertion must quote evidence that can be located on one
        # physical source page. Keeping an unmatched quote while rebinding it to
        # the local document would turn a model hallucination into apparently
        # verified source provenance. This includes vision/hybrid responses:
        # until the visual evidence is independently bound to a local region,
        # absence from local page text is an unverified assertion and therefore
        # fails closed here.
        requires_local_evidence_binding = str(
            payload["extraction_method"] or ""
        ).startswith("llm_")
        bound_segments = _segments_bound_by_evidence(evidence_text, segments)
        if requires_local_evidence_binding:
            fact_kind = "entity" if isinstance(fact, Entity) else "relationship"
            if not bound_segments:
                dropped_fact_kinds.append(fact_kind)
                return None
            evidence_contexts = _semantic_evidence_windows(evidence_text)
            material_claims = (
                (payload.get("name"),)
                if isinstance(fact, Entity)
                else (
                    payload.get("from_entity_name"),
                    payload.get("to_entity_name"),
                )
            )
            if not all(
                _claim_value_is_supported(claim, evidence_contexts)
                for claim in material_claims
            ):
                dropped_fact_kinds.append(fact_kind)
                return None

            if isinstance(fact, Entity):
                for field_name in (
                    "registration_number",
                    "address",
                    "registered_seat",
                    "registered_address",
                ):
                    if payload.get(field_name) and not _claim_value_is_supported(
                        payload[field_name],
                        evidence_contexts,
                    ):
                        payload[field_name] = None
                        payload["confidence"] = "low"
                        stripped_fact_fields.append(f"entity_{field_name}")
                status_details = payload.get("status_details")
                has_status_events = bool(
                    isinstance(status_details, dict)
                    and status_details.get("events")
                )
                if (
                    payload.get("status")
                    and not has_status_events
                    and not _status_claim_is_supported(
                        payload.get("status"),
                        evidence_text,
                        subject_name=payload.get("name"),
                    )
                ):
                    payload["status"] = None
                    payload["status_details"] = None
                    payload["confidence"] = "low"
                    stripped_fact_fields.append("entity_status")
            else:
                relationship_contexts = evidence_contexts
                if payload.get("relationship_type") in {"owns", "shareholder_of"}:
                    relationship_contexts = _ownership_semantic_windows(payload, evidence_text)
                    if not relationship_contexts:
                        # Names and a percentage independently present on one
                        # page are not an ownership assertion. Without one
                        # clause that binds endpoints and role, even a role-only
                        # ownership edge would be misleading and is discarded.
                        dropped_fact_kinds.append(fact_kind)
                        return None
                if not _ownership_percent_is_supported(
                    payload.get("ownership_percent"),
                    relationship_contexts,
                    owner_name=payload.get("from_entity_name"),
                ):
                    payload["ownership_percent"] = None
                    payload["ownership_basis"] = "unknown"
                    payload["confidence"] = "low"
                    stripped_fact_fields.append("relationship_ownership_percent")
                if not _economic_claims_are_supported(
                    payload,
                    relationship_contexts,
                ):
                    for field_name in ("amount", "paid_amount", "currency", "amount_kind"):
                        payload[field_name] = None
                    payload["confidence"] = "low"
                    stripped_fact_fields.append("relationship_economic_fields")

        status_event_references: list[dict[str, Any]] = []
        if isinstance(fact, Entity) and isinstance(payload.get("status_details"), dict):
            status_details = payload["status_details"]
            stamped_events: list[dict[str, Any]] = []
            for event in status_details.get("events") or []:
                if not isinstance(event, dict):
                    continue
                event_evidence = str(event.get("evidence_text") or "")
                has_event_evidence = bool(" ".join(event_evidence.split()))
                # Nested event source metadata has the same trust boundary as
                # the parent fact. A page is retained when the event's evidence
                # binds it to the document or an explicitly trusted local parser
                # supplied it; upstream page hints are never trusted on their own.
                event_page = (
                    resolved_page(
                        event_evidence,
                        event.get("page"),
                        allow_single_page_fallback=False,
                        trust_supplied_page=(
                            trust_supplied_local_pages or was_locally_stamped
                        ),
                    )
                    if has_event_evidence
                    else None
                )
                if requires_local_evidence_binding and not _evidence_is_bound_to_document(
                    event_evidence,
                    segments,
                ):
                    continue
                if requires_local_evidence_binding and not _status_claim_is_supported(
                    event.get("status"),
                    event_evidence,
                    subject_name=payload.get("name"),
                ):
                    stripped_fact_fields.append("entity_status_event")
                    continue
                stamped_event = {
                    **event,
                    "source_document_id": source_document_id,
                    "source_file": source_file,
                    "page": event_page,
                    "evidence_text": event_evidence[:800] if has_event_evidence else None,
                }
                stamped_events.append(stamped_event)
                if all(
                    stamped_event.get(field_name) not in (None, "")
                    for field_name in (
                        "source_document_id",
                        "source_file",
                        "page",
                        "evidence_text",
                    )
                ) and payload.get("extraction_method"):
                    # Status events are independent material assertions. Keep
                    # every retained event dereferenceable after the parent
                    # summary selects only one event as its top-level source.
                    status_event_references.append(
                        EvidenceReference(
                            source_document_id=stamped_event["source_document_id"],
                            source_file=stamped_event["source_file"],
                            page=stamped_event["page"],
                            evidence_text=stamped_event["evidence_text"],
                            extraction_method=payload["extraction_method"],
                            provenance_type="source",
                        ).model_dump(mode="json")
                    )
            status_details["events"] = stamped_events
            if requires_local_evidence_binding:
                if not stamped_events:
                    # Status summary fields are model assertions too. Without a
                    # bound event they cannot survive independently as truth.
                    payload["status"] = None
                    payload["status_details"] = None
                else:
                    status_details["observed_statuses"] = sorted(
                        {
                            str(event.get("status"))
                            for event in stamped_events
                            if event.get("status")
                        }
                    )
                    if payload.get("status") not in status_details["observed_statuses"]:
                        # A summary status cannot outlive the event assertion
                        # that was supposed to support it.
                        payload["status"] = None
                        payload["confidence"] = "low"
                        stripped_fact_fields.append("entity_status")
                    elif payload.get("status"):
                        selected_status_event = next(
                            (
                                event
                                for event in stamped_events
                                if event.get("status") == payload.get("status")
                                and event.get("evidence_text")
                            ),
                            None,
                        )
                        if selected_status_event is not None:
                            # A public summary status must expose the assertion
                            # that actually supplied it, never an unrelated
                            # entity-header quote from the same document.
                            evidence_text = str(selected_status_event["evidence_text"])
                            payload["evidence_text"] = evidence_text
                            payload["page"] = selected_status_event.get("page")

        references: list[dict[str, Any]] = []
        for raw_reference in payload.get("evidence_references") or []:
            reference = (
                raw_reference.model_dump(mode="json")
                if hasattr(raw_reference, "model_dump")
                else dict(raw_reference)
                if isinstance(raw_reference, dict)
                else None
            )
            if reference is None:
                continue
            reference_evidence = str(reference.get("evidence_text") or "")
            reference_method = (
                reference.get("extraction_method")
                if preserve_existing_method and reference.get("extraction_method")
                else fallback_method
            )
            reference_page = resolved_page(
                reference_evidence,
                reference.get("page"),
                allow_single_page_fallback=not str(reference_method or "").startswith("llm_"),
                trust_supplied_page=trust_supplied_local_pages or was_locally_stamped,
            )
            # A reference is useful only when its quoted evidence can be bound
            # to this document. Derived facts may omit a quote, but still use
            # the locally controlled identifiers and extraction method.
            if (
                str(reference_method or "").startswith("llm_")
                and not _evidence_is_bound_to_document(reference_evidence, segments)
            ):
                continue
            if (
                not str(reference_method or "").startswith("llm_")
                and reference_evidence
                and reference_page is None
                and valid_pages
            ):
                continue
            references.append(
                {
                    **reference,
                    "source_document_id": source_document_id,
                    "source_file": source_file,
                    "page": reference_page,
                    "evidence_text": reference_evidence[:800] or None,
                    "extraction_method": reference_method,
                }
            )
        source_assertion_keys = {
            tuple(
                reference.get(field_name)
                for field_name in (
                    "source_document_id",
                    "source_file",
                    "page",
                    "evidence_text",
                )
            )
            for reference in references
        }
        for event_reference in status_event_references:
            event_source_key = tuple(
                event_reference.get(field_name)
                for field_name in (
                    "source_document_id",
                    "source_file",
                    "page",
                    "evidence_text",
                )
            )
            if event_source_key in source_assertion_keys:
                continue
            # A parser may already have recorded the event with a more
            # specific method than the parent document fact. Keep that trusted
            # method instead of manufacturing an ambiguous second reference.
            source_assertion_keys.add(event_source_key)
            references.append(event_reference)
        if evidence_text and (
            not requires_local_evidence_binding
            or _evidence_is_bound_to_document(evidence_text, segments)
        ):
            candidate = EvidenceReference(
                source_document_id=source_document_id,
                source_file=source_file,
                page=payload.get("page"),
                evidence_text=evidence_text[:800],
                extraction_method=payload["extraction_method"],
                provenance_type="derived" if payload["extraction_method"] == "deterministic_derived" else "source",
            ).model_dump(mode="json")
            reference_key = (
                candidate.get("source_document_id"),
                candidate.get("source_file"),
                candidate.get("page"),
                candidate.get("evidence_text"),
            )
            existing_keys = {
                (
                    reference.get("source_document_id"),
                    reference.get("source_file"),
                        reference.get("page"),
                        reference.get("evidence_text"),
                    )
                for reference in references
            }
            if reference_key not in existing_keys:
                references.append(candidate)
        payload["evidence_references"] = references
        model = Entity if isinstance(fact, Entity) else Relationship
        return model.model_validate(payload)

    stamped_entities = [stamped for entity in result.entities if (stamped := stamp_fact(entity)) is not None]
    stamped_relationships = [
        stamped
        for relationship in result.relationships
        if (stamped := stamp_fact(relationship)) is not None
    ]
    provenance_ambiguities = [
        f"provenance:unbound_llm_{fact_kind}_dropped"
        for fact_kind in sorted(set(dropped_fact_kinds))
    ]
    provenance_ambiguities.extend(
        f"provenance:unsupported_llm_{field_name}_removed"
        for field_name in sorted(set(stripped_fact_fields))
    )
    return ChunkExtractionResult(
        entities=stamped_entities,
        relationships=stamped_relationships,
        ambiguities=[*result.ambiguities, *provenance_ambiguities],
    )


def _aggregate_dossier_quality(
    document_payloads: list[dict[str, Any]],
    *,
    distribution_aware: bool = False,
) -> dict[str, Any]:
    """Combine quality without treating multiple targets as ambiguity.

    Component aggregation retains the conservative legacy weakest-value rule.
    A multi-target dossier may opt into a neutral representative confidence:
    heterogeneous target confidences become ``medium`` and their exact
    distribution remains available in ``dossier.confidence_counts``.
    """

    qualities = [payload.get("quality") or {} for payload in document_payloads]
    confidence_order = {"low": 0, "medium": 1, "high": 2}
    strength_order = {"weak": 0, "moderate": 1, "strong": 2}
    coverage_order = {"minimal": 0, "partial": 1, "complete": 2}

    def aggregate_value(field: str, order: dict[str, int], default: str) -> str:
        values = [str(quality.get(field) or default) for quality in qualities]
        if distribution_aware and field == "confidence" and len(set(values)) > 1:
            return "medium"
        return min(values, key=lambda value: order.get(value, -1)) if values else default

    def aggregate_dimension(field: str) -> str | None:
        values = [
            str((quality.get("confidence_dimensions") or {}).get(field))
            for quality in qualities
            if (quality.get("confidence_dimensions") or {}).get(field) in confidence_order
        ]
        if distribution_aware and len(set(values)) > 1:
            return "medium"
        return min(values, key=lambda value: confidence_order[value]) if values else None

    overall_confidence = aggregate_value("confidence", confidence_order, "low")

    return {
        "confidence": overall_confidence,
        "degraded_mode": any(bool(quality.get("degraded_mode")) for quality in qualities),
        "degraded_reasons": sorted(
            {
                reason
                for quality in qualities
                for reason in (quality.get("degraded_reasons") or [])
                if isinstance(reason, str) and reason
            }
        ),
        "evidence_strength": aggregate_value("evidence_strength", strength_order, "weak"),
        "evidence_coverage": aggregate_value("evidence_coverage", coverage_order, "minimal"),
        "ambiguity_flags": sorted(
            {
                flag
                for quality in qualities
                for flag in (quality.get("ambiguity_flags") or [])
                if isinstance(flag, str) and flag
            }
        ),
        "confidence_dimensions": {
            "overall_confidence": overall_confidence,
            "entity_factual_confidence": aggregate_dimension("entity_factual_confidence"),
            "relationship_factual_confidence": aggregate_dimension("relationship_factual_confidence"),
            "ubo_factual_confidence": aggregate_dimension("ubo_factual_confidence"),
            # No dossier-level target is selected in a multi-target response.
            "target_resolution_confidence": "low",
            "relationship_endpoint_resolution_confidence": aggregate_dimension(
                "relationship_endpoint_resolution_confidence"
            ),
        },
        "scope": "dossier",
    }


def _classify_target_result(
    target: dict[str, Any],
    *,
    document_entries: list[dict[str, Any]] | None = None,
) -> str:
    """Classify one target without replacing its detailed quality/UBO fields."""

    graph = target.get("graph") or {}
    if graph.get("target_resolution_status") not in {None, "resolved"} or not target.get(
        "target_entity_id"
    ):
        return "failed"

    quality = target.get("quality") or {}
    ubo_analysis = target.get("ubo_analysis") or {}
    ubo_status = str(ubo_analysis.get("ubo_resolution_status") or "").strip()
    if ubo_status == "historical_only" or any(
        bool(document.get("is_historical")) for document in (document_entries or [])
    ):
        # Historical evidence can be internally coherent, but it is a review
        # result rather than a partially executed current-state extraction.
        return "review"
    if quality.get("degraded_mode") or quality.get("evidence_coverage") in {"minimal", "partial"}:
        return "partial"
    if ubo_status in {"partial", "unresolved"}:
        return "partial"
    if (
        ubo_status in {"fallback_candidate", "not_applicable"}
        or ubo_analysis.get("fallback_ubos")
    ):
        return "review"
    if quality.get("ambiguity_flags") or quality.get("confidence") in {"low", "medium"}:
        return "review"
    return "complete"


def _build_dossier_result_summary(
    *,
    targets: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    unresolved_source_document_ids: list[str],
) -> dict[str, Any]:
    """Summarize independent scopes while keeping each target authoritative."""

    counts = {"complete": 0, "partial": 0, "review": 0, "failed": 0}
    confidence_counts = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
    document_by_id = {
        str(document.get("source_document_id")): document
        for document in documents
        if document.get("source_document_id")
    }
    for target in targets:
        source_documents = [
            document_by_id[source_document_id]
            for source_document_id in target.get("source_document_ids") or []
            if source_document_id in document_by_id
        ]
        status = str(target.get("result_status") or "")
        if status not in counts:
            status = _classify_target_result(target, document_entries=source_documents)
            target["result_status"] = status
        counts[status] += 1
        confidence = str((target.get("quality") or {}).get("confidence") or "unknown")
        confidence_counts[confidence if confidence in {"high", "medium", "low"} else "unknown"] += 1

    # An unresolved document is its own review scope. A processing failure is
    # distinguished from a successfully read but ambiguous target.
    for source_document_id in unresolved_source_document_ids:
        document = document_by_id.get(source_document_id) or {}
        status = "failed" if document.get("processing_errors") else "review"
        counts[status] += 1

    populated_statuses = [status for status, count in counts.items() if count]
    if not populated_statuses:
        result_status = "empty"
    elif len(populated_statuses) == 1:
        result_status = populated_statuses[0]
    else:
        result_status = "mixed"
    return {
        "result_scope_count": sum(counts.values()),
        "result_status": result_status,
        "result_counts": counts,
        "confidence_counts": confidence_counts,
    }


def _disambiguate_duplicate_relationship_ids(
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Scope only colliding public IDs while preserving all source-local facts.

    Stable relationship IDs deliberately omit document metadata for legacy
    compatibility. When the same role is evidenced by multiple documents of
    one target, that legacy signature collides. Prefixing only those collisions
    avoids map/UI overwrites without rewriting already-unique IDs.
    """

    counts: dict[str, int] = {}
    for relationship in relationships:
        relationship_id = str(relationship.get("id") or "relationship")
        counts[relationship_id] = counts.get(relationship_id, 0) + 1

    used_ids: set[str] = set()
    occurrence_counts: dict[str, int] = {}
    disambiguated: list[dict[str, Any]] = []
    for relationship in relationships:
        payload = dict(relationship)
        base_id = str(payload.get("id") or "relationship")
        candidate_id = base_id
        if counts.get(base_id, 0) > 1:
            document_scope = str(payload.get("source_document_id") or "unknown_document")
            scoped_base = f"{document_scope}::{base_id}"
            occurrence_counts[scoped_base] = occurrence_counts.get(scoped_base, 0) + 1
            occurrence = occurrence_counts[scoped_base]
            candidate_id = scoped_base if occurrence == 1 else f"{scoped_base}::{occurrence}"
        while candidate_id in used_ids:
            occurrence_counts[candidate_id] = occurrence_counts.get(candidate_id, 1) + 1
            candidate_id = f"{candidate_id}::{occurrence_counts[candidate_id]}"
        payload["id"] = candidate_id
        used_ids.add(candidate_id)
        disambiguated.append(payload)
    return disambiguated


def _validated_registration_group_key(target_entity: dict[str, Any]) -> str | None:
    """Return a cross-document identity key only for a complete register ID.

    Exact name matches are deliberately insufficient for dossier joins. The
    registration value must also satisfy a configured jurisdiction pattern, so
    the same malformed OCR token cannot silently fuse two document graphs.
    """

    raw_value = str(target_entity.get("registration_number") or "").strip()
    if not raw_value:
        return None
    jurisdiction = str(target_entity.get("jurisdiction") or "").casefold()
    configured_profiles = list(JURISDICTIONS_CONFIG.values())
    jurisdiction_profiles = [
        profile
        for profile in configured_profiles
        if jurisdiction in {profile.code.casefold(), profile.name.casefold()}
    ]
    # An explicit jurisdiction is a constraint, not merely a ranking hint. If
    # Austria is known, accepting an HRB token as German identity evidence would
    # let contradictory OCR metadata merge otherwise independent documents.
    profiles = jurisdiction_profiles or configured_profiles
    for profile in profiles:
        if profile.code == "AT":
            canonical_value = normalize_austrian_registration_number(raw_value)
            if canonical_value is None:
                continue
        elif any(re.fullmatch(pattern, raw_value, re.I) for pattern in profile.registration_patterns):
            canonical_value = raw_value
        else:
            continue
        compact_value = "".join(character for character in canonical_value.casefold() if character.isalnum())
        return f"{profile.code.casefold()}:{compact_value}" if compact_value else None
    return None


def _align_grouped_target_aliases(
    grouped_items: list[dict[str, Any]],
) -> list[ChunkExtractionResult]:
    """Normalize renamed document targets only inside one exact-register group.

    Per-document payloads keep the source spelling. For cross-document analysis,
    however, relationships using an earlier legal name must resolve to the same
    registered company. Exact validated register identity is the sole authority
    for this alias alignment.
    """

    if not grouped_items:
        return []
    local_targets: list[dict[str, Any]] = []
    for item in grouped_items:
        payload = item["payload"]
        local_target_id = (payload.get("graph") or {}).get("target_entity_id")
        local_target = next(
            (
                entity
                for entity in payload.get("entities") or []
                if entity.get("id") == local_target_id
            ),
            None,
        )
        if local_target is not None:
            local_targets.append(local_target)
    registration_keys = {
        key
        for target in local_targets
        if (key := _validated_registration_group_key(target)) is not None
    }
    if len(registration_keys) != 1:
        return [result for item in grouped_items for result in item["results"]]
    registration_key = next(iter(registration_keys))
    canonical_target = min(
        (
            target
            for target in local_targets
            if _validated_registration_group_key(target) == registration_key
            and str(target.get("name") or "").strip()
        ),
        key=lambda target: (
            canonicalize_name(str(target.get("name") or "")),
            str(target.get("name") or "").casefold(),
            str(target.get("name") or ""),
        ),
        default=None,
    )
    canonical_target_name = str((canonical_target or {}).get("name") or "").strip()
    if not registration_key or not canonical_target_name:
        return [result for item in grouped_items for result in item["results"]]

    aligned_results: list[ChunkExtractionResult] = []
    for item in grouped_items:
        payload = item["payload"]
        local_target_id = (payload.get("graph") or {}).get("target_entity_id")
        local_target = next(
            (
                entity
                for entity in payload.get("entities") or []
                if entity.get("id") == local_target_id
            ),
            None,
        )
        if _validated_registration_group_key(local_target or {}) != registration_key:
            aligned_results.extend(item["results"])
            continue
        local_target_name = str((local_target or {}).get("name") or "").strip()
        local_target_key = canonicalize_name(local_target_name)
        for result in item["results"]:
            entities: list[dict[str, Any]] = []
            entities_by_name: dict[str, list[dict[str, Any]]] = {}
            for result_entity in result.entities:
                result_entity_payload = result_entity.model_dump(mode="json")
                entities_by_name.setdefault(
                    canonicalize_name(result_entity.name),
                    [],
                ).append(result_entity_payload)
            for entity in result.entities:
                entity_payload = entity.model_dump(mode="json")
                if (
                    entity.entity_type == "company"
                    and canonicalize_name(entity.name) == local_target_key
                    and _validated_registration_group_key(entity_payload) == registration_key
                ):
                    entity_payload["name"] = canonical_target_name
                    entity_payload["canonical_name"] = canonicalize_name(canonical_target_name)
                entities.append(entity_payload)

            relationships: list[dict[str, Any]] = []
            alignment_ambiguities = list(result.ambiguities)

            def endpoint_is_unique_registered_target(endpoint_name: str) -> bool:
                endpoint_key = canonicalize_name(endpoint_name)
                if endpoint_key != local_target_key:
                    return False
                endpoint_candidates = entities_by_name.get(endpoint_key) or []
                return bool(
                    len(endpoint_candidates) == 1
                    and _validated_registration_group_key(endpoint_candidates[0])
                    == registration_key
                )

            for relationship in result.relationships:
                relationship_payload = relationship.model_dump(mode="json")
                if endpoint_is_unique_registered_target(relationship.from_entity_name):
                    relationship_payload["from_entity_name"] = canonical_target_name
                elif canonicalize_name(relationship.from_entity_name) == local_target_key:
                    alignment_ambiguities.append(
                        "target_alias:ambiguous_same_name_source_endpoint_not_remapped"
                    )
                if endpoint_is_unique_registered_target(relationship.to_entity_name):
                    relationship_payload["to_entity_name"] = canonical_target_name
                elif canonicalize_name(relationship.to_entity_name) == local_target_key:
                    alignment_ambiguities.append(
                        "target_alias:ambiguous_same_name_target_endpoint_not_remapped"
                    )
                relationships.append(relationship_payload)
            aligned_results.append(
                ChunkExtractionResult.model_validate(
                    {
                        "entities": entities,
                        "relationships": relationships,
                        "ambiguities": sorted(set(alignment_ambiguities)),
                    }
                )
            )
    return aligned_results


def _document_bound_target_aliases(
    grouped_items: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Expose rename spellings with their request-local document boundary."""

    aliases: list[dict[str, str]] = []
    registration_keys: set[str] = set()
    for item in grouped_items:
        payload = item["payload"]
        local_target_id = (payload.get("graph") or {}).get("target_entity_id")
        local_target = next(
            (
                entity
                for entity in payload.get("entities") or []
                if entity.get("id") == local_target_id
            ),
            None,
        )
        registration_key = _validated_registration_group_key(local_target or {})
        name = str((local_target or {}).get("name") or "").strip()
        source_document_id = str(item.get("source_document_id") or "").strip()
        if not registration_key or not name or not source_document_id:
            continue
        registration_keys.add(registration_key)
        aliases.append(
            {
                "name": name,
                "source_document_id": source_document_id,
            }
        )
    if len(registration_keys) != 1 or len({canonicalize_name(alias["name"]) for alias in aliases}) < 2:
        return []
    return sorted(
        aliases,
        key=lambda alias: (
            canonicalize_name(alias["name"]),
            alias["name"].casefold(),
            alias["name"],
            alias["source_document_id"],
        ),
    )


def _build_multi_target_corporate_payload(
    *,
    document_payloads: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    target_resolution_status: str = "multiple_targets",
    corporate_source_document_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build a source-scoped dossier union with no implied global graph."""

    dossier_entities: list[dict[str, Any]] = []
    dossier_relationships: list[dict[str, Any]] = []
    scoped_target_ids: dict[tuple[str, str], str] = {}
    for item in document_payloads:
        source_document_id = item["source_document_id"]
        payload = item["payload"]
        entity_id_map: dict[str, str] = {}
        for entity in payload.get("entities") or []:
            local_id = str(entity.get("id") or "entity")
            scoped_id = f"{source_document_id}::{local_id}"
            entity_id_map[local_id] = scoped_id
            dossier_entities.append({**entity, "id": scoped_id, "scope": "document"})
        local_target_id = (payload.get("graph") or {}).get("target_entity_id")
        if local_target_id:
            scoped_target_ids[(source_document_id, local_target_id)] = entity_id_map.get(
                local_target_id,
                f"{source_document_id}::{local_target_id}",
            )
        for relationship in payload.get("relationships") or []:
            local_id = str(relationship.get("id") or "relationship")
            dossier_relationships.append(
                {
                    **relationship,
                    "id": f"{source_document_id}::{local_id}",
                    "from_entity_id": entity_id_map.get(
                        relationship.get("from_entity_id"),
                        relationship.get("from_entity_id"),
                    ),
                    "to_entity_id": entity_id_map.get(
                        relationship.get("to_entity_id"),
                        relationship.get("to_entity_id"),
                    ),
                    "scope": "document",
                }
            )

    document_payload_by_id = {
        item["source_document_id"]: item["payload"] for item in document_payloads
    }
    dossier_entity_by_id = {
        entity.get("id"): entity
        for entity in dossier_entities
        if entity.get("id")
    }
    target_candidates: list[dict[str, Any]] = []
    for target in targets:
        target_id = target.get("target_entity_id")
        target_entity = next(
            (entity for entity in target.get("entities") or [] if entity.get("id") == target_id),
            None,
        )
        if not target_entity:
            continue
        target_registration_key = _validated_registration_group_key(target_entity)
        scoped_entity_id = None
        for source_document_id in target.get("source_document_ids") or []:
            document_payload = document_payload_by_id.get(source_document_id) or {}
            document_entities = document_payload.get("entities") or []
            local_entity = next(
                (
                    entity
                    for entity in document_entities
                    if entity.get("id") == target_id
                ),
                None,
            )
            if local_entity is None and target_registration_key:
                local_entity = next(
                    (
                        entity
                        for entity in document_entities
                        if _validated_registration_group_key(entity) == target_registration_key
                    ),
                    None,
                )
            if local_entity is None and not target_registration_key:
                target_name_key = canonicalize_name(target_entity.get("name") or "")
                name_matches = [
                    entity
                    for entity in document_entities
                    if canonicalize_name(entity.get("name") or "") == target_name_key
                ]
                # A name-only fallback is safe only when it identifies exactly
                # one document entity; ambiguity must remain unresolved.
                if len(name_matches) == 1:
                    local_entity = name_matches[0]
            if local_entity is None:
                continue
            scoped_entity_id = scoped_target_ids.get(
                (source_document_id, local_entity.get("id")),
                f"{source_document_id}::{local_entity.get('id')}",
            )
            break
        if scoped_entity_id is None:
            # Never publish a candidate that cannot be dereferenced in the
            # dossier-wide entity list. The target payload itself remains
            # available for document-scoped inspection.
            continue
        dereferenced_entity = dossier_entity_by_id.get(scoped_entity_id)
        if dereferenced_entity is None:
            continue
        target_candidates.append(
            {
                "entity_id": scoped_entity_id,
                "target_entity_id": target_id,
                "target_scope_id": target.get("target_scope_id"),
                "source_document_ids": list(target.get("source_document_ids") or []),
                "name": dereferenced_entity.get("name"),
                "registration_number": dereferenced_entity.get("registration_number"),
                "confidence": dereferenced_entity.get("confidence"),
            }
        )
    target_candidates.sort(
        key=lambda candidate: (
            _validated_registration_group_key(candidate) or "",
            canonicalize_name(candidate.get("name") or ""),
            candidate.get("entity_id") or "",
        )
    )

    quality_inputs = targets or [item["payload"] for item in document_payloads]
    quality = _aggregate_dossier_quality(
        quality_inputs,
        distribution_aware=bool(targets),
    )
    if target_resolution_status == "multiple_targets":
        resolution_note = "Dossier contains multiple independent targets; use corporate_result.targets[].ubo_analysis."
        global_graph_status = "dossier_multiple_targets"
    elif target_resolution_status == "ambiguous":
        resolution_note = "Dossier contains unresolved corporate documents; no global target or UBO was selected."
        global_graph_status = "dossier_target_ambiguous"
    else:
        resolution_note = "No document-local corporate target was resolved; no global target or UBO was selected."
        global_graph_status = "dossier_target_unresolved"

    ubo_analysis = {
        "target_entity": None,
        "target_entity_id": None,
        "methodology_version": "python-ubo-engine-v2",
        "ubo_list": [],
        "ownership_ubos": [],
        "foundation_ubos": [],
        "control_ubos": [],
        "fallback_ubos": [],
        "fallback_candidates": [],
        "direct_ownership_layer_complete": False,
        "ultimate_ownership_chain_complete": False,
        "resolved_direct_ownership_percent": 0.0,
        "resolved_ultimate_ownership_percent": 0.0,
        "unresolved_upstream_entities": [],
        "ubo_resolution_status": "unresolved",
        "chains": [],
        "notes": [resolution_note],
        "unresolved_ambiguities": [],
        "ambiguous_entities": [],
        "ambiguous_edges": [],
        "unresolved_percentages": [],
        "unresolved_directions": [],
        "unsupported_regions": [],
        "weak_evidence_flags": [],
    }
    relationship_confidences = [
        (item["payload"].get("graph") or {}).get("relationship_resolution_confidence")
        for item in document_payloads
    ]
    weakest_relationship_confidence = (
        "low"
        if "low" in relationship_confidences
        else "medium"
        if "medium" in relationship_confidences
        else "high"
    )
    graph = {
        "graph_type": "dossier",
        "target_entity_id": None,
        "target_candidates": target_candidates,
        "global_graph_status": global_graph_status,
        "connected_subgraph_only": False,
        "target_resolution_status": target_resolution_status,
        "entity_resolution_confidence": "low",
        "relationship_resolution_confidence": weakest_relationship_confidence,
        "confidence_dimensions": {
            "target_resolution_confidence": "low",
            "relationship_endpoint_resolution_confidence": weakest_relationship_confidence,
            "target_entity_factual_confidence": None,
            "structural_relationship_factual_confidence": (
                quality.get("confidence_dimensions", {}).get("relationship_factual_confidence")
            ),
        },
    }
    resolved_source_document_ids = {
        source_document_id
        for target in targets
        for source_document_id in target.get("source_document_ids") or []
    }
    scoped_corporate_document_ids = (
        list(corporate_source_document_ids)
        if corporate_source_document_ids is not None
        else [item["source_document_id"] for item in document_payloads]
    )
    unresolved_source_document_ids = [
        source_document_id
        for source_document_id in scoped_corporate_document_ids
        if source_document_id not in resolved_source_document_ids
    ]
    dossier_result_summary = _build_dossier_result_summary(
        targets=targets,
        documents=documents,
        unresolved_source_document_ids=unresolved_source_document_ids,
    )
    return {
        "entities": dossier_entities,
        "relationships": dossier_relationships,
        "ubo_analysis": ubo_analysis,
        "graph": graph,
        "quality": quality,
        "confidence": quality["confidence"],
        "degraded_mode": quality["degraded_mode"],
        "evidence_strength": quality["evidence_strength"],
        "evidence_coverage": quality["evidence_coverage"],
        "ambiguity_flags": quality["ambiguity_flags"],
        "documents": documents,
        "targets": targets,
        "dossier": {
            "scope": "all_documents",
            "source_document_ids": [document["source_document_id"] for document in documents],
            "target_entity_ids": [target["target_entity_id"] for target in targets],
            "target_scope_ids": [
                scope_id
                for target in targets
                if (scope_id := target.get("target_scope_id"))
            ],
            "unresolved_source_document_ids": unresolved_source_document_ids,
            "target_count": len(targets),
            "entity_count": len(dossier_entities),
            "relationship_count": len(dossier_relationships),
            **dossier_result_summary,
        },
    }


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
    outbound_ambiguity_flags: set[str] | None = None,
    allow_prompt_caching: bool = True,
    sdk_max_retries: int | None = None,
) -> str:
    """Perform one structured Responses API call with retry/backoff and rich diagnostics."""

    upstream_service = "openai"
    try:
        # This is the final egress gate. Earlier routing/minimization improves
        # data minimization, but only this boundary can guarantee that every
        # text, vision, and hybrid transport path receives the same mandatory
        # identity treatment immediately before ``responses.create``.
        outbound_instructions = prepare_external_model_payload(
            instructions,
            ambiguity_flags=outbound_ambiguity_flags,
        )
        outbound_input_payload = prepare_external_model_payload(
            input_payload,
            ambiguity_flags=outbound_ambiguity_flags,
        )
    except OutboundPrivacyError as exc:
        log_event(
            logging.WARNING,
            "Withheld model input that could not be redacted safely",
            step="outbound_privacy_gate",
            status="blocked",
            error_type="privacy_guard",
            upstream_service=upstream_service,
            exc_info=False,
        )
        raise UpstreamServiceError(
            status_code=502,
            message="Upstream input was withheld by the privacy guard.",
            stage=step,
            upstream_service=upstream_service,
            error_kind="privacy_guard",
            details="Outbound input could not be verified as identity-safe.",
            upstream_status_code=None,
            model=OPENAI_MODEL,
            retry_attempt=0,
            failure_category=FAILURE_CATEGORY_MINIMIZATION,
            retryable=False,
            execution_mode=execution_mode,
            timeout_profile=timeout_profile,
        ) from exc
    ensure_upstream_ready(upstream_service, stage=step)
    payload_size = estimate_payload_size(outbound_input_payload)
    last_exc: Exception | None = None

    for attempt in range(max_transport_retries + 1):
        started = time.perf_counter()
        try:
            request_kwargs = {
                "model": OPENAI_MODEL,
                "service_tier": OPENAI_SERVICE_TIER,
                "temperature": 0,
                "timeout": timeout_seconds,
                "instructions": outbound_instructions,
                "input": outbound_input_payload,
                "text": {"format": build_json_schema(schema_model, schema_name)},
                # Privacy-sensitive KYC documents must not be retained by the
                # upstream API as stored response artifacts.
                "store": False,
            }
            if OPENAI_ENABLE_PROMPT_CACHING and allow_prompt_caching:
                request_kwargs["prompt_cache_key"] = f"kyclarity:{step}:{OPENAI_MODEL}"
                request_kwargs["prompt_cache_retention"] = OPENAI_PROMPT_CACHE_RETENTION
            request_client = (
                client
                if sdk_max_retries is None
                else client.with_options(max_retries=sdk_max_retries)
            )
            response = request_client.responses.create(**request_kwargs)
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
                exc_info=False,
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
                exc_info=False,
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
                message=f"OpenAI returned status {status_code}.",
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
                details={"timeout_profile": timeout_profile, "execution_mode": execution_mode},
                exc_info=False,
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
                exc_info=False,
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
            details = "Structured upstream response failed local validation."
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            log_event(
                logging.ERROR,
                "Upstream response failed local validation",
                step=step,
                status="failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=502,
                attempt=attempt + 1,
                details={"timeout_profile": timeout_profile, "execution_mode": execution_mode},
                exc_info=False,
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
        details="Unexpected upstream transport failure.",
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


async def _run_ai_document_review(
    *,
    source_document_id: str,
    segments: list[Any],
    extracted_payload: dict[str, Any],
    processing_errors: list[dict[str, Any]],
    review_ordinal: int,
) -> AIDocumentReviewResult:
    """Run at most one bounded, non-mutating second pass for one document."""

    if not ENABLE_AI_DOCUMENT_REVIEW:
        return unavailable_ai_review("disabled", source_document_id=source_document_id)
    if review_ordinal > AI_DOCUMENT_REVIEW_MAX_DOCUMENTS:
        return unavailable_ai_review(
            "job_review_budget_exhausted",
            source_document_id=source_document_id,
        )
    if processing_errors:
        return unavailable_ai_review(
            "extraction_incomplete",
            source_document_id=source_document_id,
        )

    try:
        plan = build_ai_review_plan(
            source_document_id=source_document_id,
            segments=segments,
            extracted_payload=extracted_payload,
            max_pages=AI_DOCUMENT_REVIEW_MAX_PAGES,
            max_text_chars=AI_DOCUMENT_REVIEW_MAX_TEXT_CHARS,
        )
    except AIReviewPrivacyError:
        return unavailable_ai_review(
            "privacy_guard",
            source_document_id=source_document_id,
        )
    if plan is None:
        return unavailable_ai_review(
            "no_safe_relevant_text",
            source_document_id=source_document_id,
        )

    try:
        raw = await run_in_threadpool(
            call_openai_structured,
            instructions=AI_DOCUMENT_REVIEW_INSTRUCTIONS,
            input_payload=plan.input_payload,
            schema_model=UpstreamAIDocumentReview,
            schema_name="ai_document_review_v1",
            step="ai_document_review",
            timeout_seconds=AI_DOCUMENT_REVIEW_TIMEOUT_SECONDS,
            max_transport_retries=0,
            timeout_profile="bounded_document_review",
            execution_mode="text_review",
            allow_prompt_caching=False,
            sdk_max_retries=0,
        )
        response = validate_structured_payload(
            raw,
            UpstreamAIDocumentReview,
            step="ai_document_review",
        )
        if not isinstance(response, UpstreamAIDocumentReview):
            raise ValueError("unexpected AI document review response type")
        result = validate_ai_review_response(response, plan=plan)
    except UpstreamServiceError as exc:
        reason = "privacy_guard" if exc.error_kind == "privacy_guard" else "upstream_unavailable"
        result = unavailable_ai_review(
            reason,
            source_document_id=source_document_id,
            execution_status="failed",
        )
    except (ValidationError, ValueError, json.JSONDecodeError):
        result = unavailable_ai_review(
            "invalid_upstream_response",
            source_document_id=source_document_id,
            execution_status="failed",
        )
    except Exception as exc:
        # Provider/SDK exception messages may contain response fragments.  Log
        # only the class and return an explicit non-success state.
        log_event(
            logging.WARNING,
            "Unexpected AI document review failure was downgraded.",
            step="ai_document_review",
            status="degraded",
            upstream_service="openai",
            error_type=exc.__class__.__name__,
            exc_info=False,
        )
        result = unavailable_ai_review(
            "upstream_unavailable",
            source_document_id=source_document_id,
            execution_status="failed",
        )
    return result


def _merge_outbound_ambiguity_flags(
    result: BaseModel | None,
    *,
    schema: type[BaseModel],
    ambiguity_flags: set[str],
) -> BaseModel | None:
    """Keep final-boundary degradation metadata beside the cached extraction."""

    if not ambiguity_flags or not issubclass(schema, ChunkExtractionResult):
        return result
    if result is not None and not isinstance(result, ChunkExtractionResult):
        return result
    chunk_result = result or ChunkExtractionResult()
    return chunk_result.model_copy(
        update={
            "ambiguities": sorted(
                set([*chunk_result.ambiguities, *ambiguity_flags])
            )
        }
    )


def _attach_outbound_ambiguity_flags_to_error(
    exc: UpstreamServiceError,
    *,
    schema: type[BaseModel],
    ambiguity_flags: set[str],
) -> None:
    """Retain safe degradation codes when transport or validation also fails."""

    partial_result = _merge_outbound_ambiguity_flags(
        getattr(exc, "partial_result", None),
        schema=schema,
        ambiguity_flags=ambiguity_flags,
    )
    if isinstance(partial_result, ChunkExtractionResult):
        exc.partial_result = partial_result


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
    outbound_ambiguity_flags: set[str] = set()
    if cache_scope.startswith("identity"):
        try:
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
                outbound_ambiguity_flags=outbound_ambiguity_flags,
            )
        except UpstreamServiceError as exc:
            _attach_outbound_ambiguity_flags_to_error(
                exc,
                schema=schema,
                ambiguity_flags=outbound_ambiguity_flags,
            )
            raise
        validated = validate_structured_payload(raw, schema, step=step)
        return _merge_outbound_ambiguity_flags(
            validated,
            schema=schema,
            ambiguity_flags=outbound_ambiguity_flags,
        )
    cache_key = build_extraction_cache_key(
        cache_scope=cache_scope, schema_name=schema_name, input_payload=input_payload
    )
    cached = get_cached_extraction_result(cache_key, schema)
    if cached is not None:
        return cached
    current_input = input_payload
    last_exc: Exception | None = None

    for attempt in range(max_validation_retries + 1):
        try:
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
                outbound_ambiguity_flags=outbound_ambiguity_flags,
            )
        except UpstreamServiceError as exc:
            _attach_outbound_ambiguity_flags_to_error(
                exc,
                schema=schema,
                ambiguity_flags=outbound_ambiguity_flags,
            )
            raise
        try:
            validated = validate_structured_payload(raw, schema, step=step)
            validated = _merge_outbound_ambiguity_flags(
                validated,
                schema=schema,
                ambiguity_flags=outbound_ambiguity_flags,
            )
            if validated is None:
                raise ValueError("Validated upstream response was unexpectedly empty")
            store_cached_extraction_result(cache_key, validated)
            return validated
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
            log_event(
                logging.WARNING,
                f"Structured upstream response failed local validation on attempt {attempt + 1}",
                step=f"{step}_validate",
                status="retrying" if attempt < max_validation_retries else "failed",
                error_type=type(exc).__name__,
                upstream_service="openai",
                attempt=attempt + 1,
                details={
                    "timeout_profile": timeout_profile,
                    "execution_mode": execution_mode,
                },
                exc_info=False,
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
        details="Structured upstream response failed local validation.",
        upstream_status_code=502,
        model=OPENAI_MODEL,
        retry_attempt=max_validation_retries + 1,
        failure_category=FAILURE_CATEGORY_MALFORMED_RESPONSE,
        retryable=False,
        execution_mode=execution_mode,
        timeout_profile=timeout_profile,
        partial_result=_merge_outbound_ambiguity_flags(
            None,
            schema=schema,
            ambiguity_flags=outbound_ambiguity_flags,
        ),
    ) from last_exc


async def llm_process_chunk(chunk) -> ChunkExtractionResult:
    """Run one text chunk through the extraction prompt and normalize the result."""

    user_content = (
        "Minimized document chunk metadata:\n"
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
        metadata_lines.append(f"- page: {visual_page.page if visual_page.page is not None else 'null'}")
        metadata = privacy_transform_text_for_upstream("\n".join(metadata_lines))
        content_parts.append({"type": "input_text", "text": metadata})
        content_parts.append({"type": "input_image", "image_url": visual_page.data_url})
    log_event(
        logging.INFO,
        (
            f"Prepared upstream input parts "
            f"(text_chars={len(text_input or '')}, visual_pages={len(selected_visual_pages)}, "
            "source_metadata=page_only)"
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
    source_file = next((segment.source_file for segment in segments if segment.source_file), None) or next(
        (visual_page.source_file for visual_page in visual_pages if visual_page.source_file),
        None,
    )
    source_document_id = next(
        (segment.source_document_id for segment in segments if segment.source_document_id),
        None,
    ) or next(
        (visual_page.source_document_id for visual_page in visual_pages if visual_page.source_document_id),
        None,
    )

    def finalize_model_result(
        model_result: ChunkExtractionResult,
        *,
        extraction_method: str,
    ) -> ChunkExtractionResult:
        """Normalize and locally bind model facts before any caller can observe them."""

        normalized = ChunkExtractionResult(
            entities=[normalize_entity(entity) for entity in model_result.entities],
            relationships=[normalize_relationship(relationship) for relationship in model_result.relationships],
            ambiguities=model_result.ambiguities,
        )
        return _stamp_result_document_provenance(
            normalized,
            source_document_id=source_document_id,
            source_file=source_file,
            segments=segments,
            fallback_method=extraction_method,
        )

    def error_with_safe_partial(
        exc: UpstreamServiceError,
        successful_results: list[ChunkExtractionResult],
        *,
        extraction_method: str,
    ) -> UpstreamServiceError:
        """Clone an upstream failure with only normalized, evidence-bound partial facts."""

        partial_result = (
            _merge_chunk_results(successful_results)
            if successful_results
            else getattr(exc, "partial_result", None)
        )
        if partial_result is None:
            return exc
        return UpstreamServiceError(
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
            partial_result=finalize_model_result(
                partial_result,
                extraction_method=extraction_method,
            ),
        )

    result_extraction_method = f"llm_{pipeline}"
    if not visual_pages:
        try:
            result = await execute_structured_extraction_call(
                input_text=input_text,
                visual_pages=[],
                step="llm_single",
                pipeline=pipeline,
                strategy=strategy,
                document_class=document_class,
            )
        except UpstreamServiceError as exc:
            raise error_with_safe_partial(
                exc,
                [],
                extraction_method="llm_text",
            ) from exc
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
                                try:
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
                                except UpstreamServiceError as reduced_exc:
                                    raise error_with_safe_partial(
                                        reduced_exc,
                                        batch_results,
                                        extraction_method=f"llm_{pipeline}",
                                    ) from reduced_exc
                            continue
                        if batch_results:
                            raise error_with_safe_partial(
                                exc,
                                batch_results,
                                extraction_method=f"llm_{pipeline}",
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
                    visual_partial = getattr(exc, "partial_result", None)
                    try:
                        result = await execute_structured_extraction_call(
                            input_text=input_text,
                            visual_pages=[],
                            step="llm_single",
                            pipeline="text",
                            strategy="single_call",
                            document_class=document_class,
                        )
                    except UpstreamServiceError as fallback_exc:
                        raise error_with_safe_partial(
                            fallback_exc,
                            [visual_partial] if isinstance(visual_partial, ChunkExtractionResult) else [],
                            extraction_method=f"llm_{pipeline}",
                        ) from fallback_exc
                    result_extraction_method = "llm_text"
                    break
                if isinstance(exc, UpstreamServiceError):
                    raise error_with_safe_partial(
                        exc,
                        batch_results,
                        extraction_method=f"llm_{pipeline}",
                    ) from exc
                raise

    return finalize_model_result(
        result,
        extraction_method=result_extraction_method,
    )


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

    return _stamp_result_document_provenance(
        result,
        source_document_id=chunk.source_document_id,
        source_file=chunk.source_file,
        segments=[chunk],
        fallback_method=(
            chunk.extraction_method
            if str(chunk.extraction_method or "").startswith("llm_")
            else "llm_text"
        ),
    )


def _record_degraded_outcome(
    *,
    exc: Exception,
    processing_errors: list[dict[str, Any]],
    message: str,
) -> None:
    processing_error = serialize_processing_error(exc, default_stage="entity_extraction")
    processing_errors.append(processing_error)
    # Exception messages and optional public details are never operational log
    # metadata. Only stable fields from the centralized projection cross this
    # boundary, even when public response details are enabled elsewhere.
    safe_log_details = {
        field_name: processing_error[field_name]
        for field_name in (
            "code",
            "stage",
            "type",
            "upstream_status_code",
            "retry_attempt",
            "failure_category",
            "retryable",
            "execution_mode",
            "timeout_profile",
        )
        if processing_error.get(field_name) is not None
    }
    log_event(
        logging.WARNING,
        message,
        step="partial_fallback",
        status="fallback",
        error_type=processing_error.get("type"),
        upstream_service=processing_error.get("upstream_service"),
        details=safe_log_details,
        exc_info=False,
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
    existing_reasons = {
        str(reason)
        for reason in (quality.get("degraded_reasons") or [])
        if isinstance(reason, str) and reason
    }
    new_reasons = {
        str(entry.get("failure_category") or entry.get("type") or "")
        for entry in processing_errors
        if entry.get("failure_category") or entry.get("type")
    }
    degraded_reasons = sorted(existing_reasons | new_reasons)
    has_new_errors = bool(processing_errors)
    quality["confidence"] = "low" if has_new_errors else quality.get("confidence") or "high"
    quality["degraded_mode"] = has_new_errors or bool(quality.get("degraded_mode"))
    quality["degraded_reasons"] = degraded_reasons
    quality["evidence_strength"] = (
        "weak" if has_new_errors else quality.get("evidence_strength") or "strong"
    )
    if has_new_errors:
        quality["evidence_coverage"] = (
            "minimal" if quality.get("evidence_coverage") == "minimal" else "partial"
        )
        confidence_dimensions = dict(quality.get("confidence_dimensions") or {})
        confidence_dimensions["overall_confidence"] = "low"
        quality["confidence_dimensions"] = confidence_dimensions
    else:
        quality.setdefault("evidence_coverage", "complete")
    quality["ambiguity_flags"] = sorted(set(quality.get("ambiguity_flags") or []))
    if degraded:
        quality["failure_categories"] = sorted(
            set(
                [
                    *(quality.get("failure_categories") or []),
                    *(degraded.get("failure_categories") or []),
                ]
            )
        )
    return quality


def _requires_async_job_processing(file_payloads: list[UploadedFilePayload]) -> tuple[bool, str | None]:
    """Reject known hard chart cases from the synchronous extract endpoint.

    Large organigrams and dense structure charts are currently not reliable in
    the blocking `/extract` flow. Failing fast with an explicit `/jobs`
    recommendation is more honest than predictably timing out after a long
    multimodal request.
    """

    for uploaded_file in file_payloads:
        try:
            plan = route_uploaded_file(
                uploaded_file.raw,
                uploaded_file.filename,
                uploaded_file.content_type,
            )
        except Exception:
            # Preflight is advisory. A corrupt sibling must not prevent the
            # extraction loop from preserving its unresolved document scope
            # while continuing to inspect later uploads.
            log_event(
                logging.ERROR,
                "Document routing preflight failed; deferring to isolated extraction",
                step="document_routing_preflight",
                status="failed",
            )
            continue
        if plan.document_class == "organigram_or_structure_chart":
            return True, uploaded_file.filename or None
    return False, None


async def extract_payload_from_uploads(file_payloads: list) -> dict[str, Any]:
    """Run the full extraction pipeline on already materialized uploads."""

    if not file_payloads:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    extraction_started_at = time.monotonic()

    # One request-scoped key keeps opaque entity IDs stable across the legacy
    # root, target, document, and dossier projections without persisting an
    # identity-linking secret beyond this extraction result.
    dossier_public_id_key = secrets.token_bytes(32)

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
    document_records: list[dict[str, Any]] = []
    try:
        document_iterator = iter(enumerate(file_payloads, start=1))
        while True:
            try:
                document_index, uploaded_file = next(document_iterator)
            except StopIteration:
                break

            # Every mutable accumulator is snapshotted before entering the
            # document boundary. A late failure (including final provenance
            # stamping) must not leave facts or metrics from this document in
            # a dossier that otherwise continues with valid siblings.
            source_document_id = f"document_{document_index:04d}"
            filename = uploaded_file.filename
            plan = None
            split_plans: list = []
            routed_document_class = "unresolved_corporate_document"
            routed_pipeline = "unresolved"
            document_operational_classes = ["corporate"]
            llm_segments: list = []
            review_segments_by_class: dict[str, list] = {
                "corporate": [],
                "identity": [],
                "other": [],
            }
            review_privacy_blocked = False
            visual_pages_for_extraction: list = []
            found_extractable_segments_before = found_extractable_segments
            processed_visual_page_start = len(processed_visual_pages)
            page_counts_before = dict(pages_by_operational_class)
            pipelines_before = set(pipelines_executed)
            document_record_start = len(document_records)
            result_starts = {
                "corporate": len(corporate_results),
                "identity": len(identity_results),
                "other": len(other_results),
            }
            segment_starts = {
                "corporate": len(corporate_segments),
                "identity": len(identity_segments),
                "other": len(other_segments),
            }
            processing_error_start = len(processing_errors)
            document_stage = "document_ingestion"

            try:
                raw = uploaded_file.raw
                content_type = uploaded_file.content_type
                log_event(
                    logging.INFO,
                    f"Processing upload (bytes={len(raw)})",
                    step="upload_validate",
                    status="ok",
                )
                plan = route_uploaded_file(raw, filename, content_type)
                _apply_document_context(plan, source_document_id=source_document_id)
                routed_document_class = plan.document_class
                routed_pipeline = plan.pipeline
                document_operational_classes = [
                    operational_class_for_document_class(plan.document_class)
                ]
                document_stage = "document_processing"
                uploaded_file.raw = b""
                if not plan.segments and not plan.visual_pages:
                    # Keep an explicit, source-scoped failure instead of dropping
                    # the upload. In a multi-document dossier this record prevents
                    # an apparently complete target from enabling registry lookup.
                    processing_errors.append(
                        _build_local_processing_error(
                            error_type="content_insufficiency",
                            message="No extractable content was found for this upload.",
                            stage="document_ingestion",
                            failure_category=FAILURE_CATEGORY_CONTENT,
                            execution_mode="no_upstream_call",
                        )
                    )
                    split_plans = []
                else:
                    split_plans = split_plan_for_operational_classes(plan)
                    document_operational_classes = sorted(
                        {
                            operational_class_for_document_class(split_plan.document_class)
                            for split_plan in split_plans
                        }
                        or set(document_operational_classes)
                    )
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
                    try:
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
                    except Exception:
                        # The document-level boundary owns error projection and
                        # rollback. Handling this locally would retain mutations
                        # made by an earlier operational split of the same file.
                        raise
                    if deterministic_result is not None:
                        deterministic_result = _stamp_result_document_provenance(
                            deterministic_result,
                            source_document_id=source_document_id,
                            source_file=filename or None,
                            segments=split_plan.segments,
                            fallback_method="deterministic_chart" if chart_local_result is not None else "deterministic_parser",
                            preserve_existing_method=True,
                            trust_supplied_local_pages=True,
                        )
                    mixed_sensitive_page = "mixed_sensitive_page_fail_closed" in split_plan.decision_trace
                    identity_line_redaction_required = (
                        "identity_line_redaction_required" in split_plan.decision_trace
                    )
                    llm_segments = (
                        []
                        if mixed_sensitive_page
                        else prepare_segments_for_llm(
                            filtered_segments,
                            document_class=split_plan.document_class,
                        )
                    )
                    if chart_local_result is not None and not mixed_sensitive_page:
                        llm_segments = chart_local_result.microcase_segments
                    if identity_line_redaction_required:
                        # Chart micro-cases replace the ordinary minimized segment
                        # set, so apply the privacy boundary after that selection.
                        # Otherwise a mixed chart page could reintroduce an
                        # identity-bearing line when strict minimization is off.
                        llm_segments = redact_identity_lines_for_non_identity_task(llm_segments)
                    if operational_class == "corporate":
                        if mixed_sensitive_page:
                            # A second model pass must honor the same page-level
                            # fail-closed boundary as primary extraction.
                            review_privacy_blocked = True
                        else:
                            review_segments_by_class["corporate"].extend(llm_segments)
                    visual_pages_for_extraction = (
                        []
                        if mixed_sensitive_page or identity_line_redaction_required
                        else prepare_visual_pages_for_llm(
                            visual_pages=split_plan.visual_pages,
                            segments=split_plan.segments,
                            llm_segments=llm_segments,
                            document_class=split_plan.document_class,
                        )
                    )
                    if (
                        chart_local_result is not None
                        and not mixed_sensitive_page
                        and not identity_line_redaction_required
                    ):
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

                document_results = [
                    result
                    for class_name, result_collection in {
                        "corporate": corporate_results,
                        "identity": identity_results,
                        "other": other_results,
                    }.items()
                    for result in result_collection[result_starts[class_name] :]
                ]
                if any(
                    VISION_INPUT_WITHHELD_AMBIGUITY in result.ambiguities
                    for result in document_results
                ) and not any(
                    error.get("type") == "privacy_guard"
                    for error in processing_errors[processing_error_start:]
                ):
                    # The raster stayed request-local, while independently safe
                    # text was still processed. Surface that narrower visual
                    # evidence coverage through the existing document-scoped
                    # processing contract without exposing OCR or image data.
                    privacy_error = _build_local_processing_error(
                        error_type="privacy_guard",
                        message="Upstream input was withheld by the privacy guard.",
                        stage="multimodal_guardrails",
                        failure_category=FAILURE_CATEGORY_MINIMIZATION,
                        execution_mode="multimodal",
                    )
                    privacy_error["source_document_id"] = source_document_id
                    processing_errors.append(privacy_error)

                document_stage = "document_stamping"
                # Preserve exact file boundaries before any dossier-level union is
                # built. Results are stamped a second time to cover partial upstream
                # outcomes whose transport fallback did not carry local metadata.
                class_collections = {
                    "corporate": (corporate_results, corporate_segments),
                    "identity": (identity_results, identity_segments),
                    "other": (other_results, other_segments),
                }
                record: dict[str, Any] = {
                    "source_document_id": source_document_id,
                    "source_file": filename or None,
                    "document_class": routed_document_class,
                    "pipeline": routed_pipeline,
                    "operational_classes": document_operational_classes,
                    "results": {},
                    "segments": {},
                    "review_segments": review_segments_by_class,
                    "review_privacy_blocked": review_privacy_blocked,
                    "processing_errors": processing_errors[processing_error_start:],
                }
                for class_name, (result_collection, segment_collection) in class_collections.items():
                    start = result_starts[class_name]
                    stamped_results = [
                        _stamp_result_document_provenance(
                            item,
                            source_document_id=source_document_id,
                            source_file=filename or None,
                            segments=segment_collection[segment_starts[class_name] :],
                            fallback_method=plan.extraction_method or "document_processing",
                            preserve_existing_method=True,
                            trust_previously_stamped_local_pages=True,
                        )
                        for item in result_collection[start:]
                    ]
                    result_collection[start:] = stamped_results
                    record["results"][class_name] = stamped_results
                    record["segments"][class_name] = segment_collection[segment_starts[class_name] :]
                for error in record["processing_errors"]:
                    error.setdefault("source_document_id", source_document_id)
                document_records.append(record)
            except Exception:
                if len(file_payloads) == 1:
                    # Preserve the established single-upload error contract.
                    # Isolation is meaningful when another document can still
                    # produce a partial dossier response.
                    raise

                # Roll back every mutation made since this document entered the
                # pipeline. This makes routing through provenance stamping one
                # atomic unit and prevents a failed document from contributing
                # facts, evidence, counts, or registry eligibility.
                if plan is not None:
                    clear_document_segments(getattr(plan, "segments", []) or [])
                    clear_document_segments(getattr(plan, "relevant_segments", []) or [])
                    clear_visual_pages(getattr(plan, "visual_pages", []) or [])
                clear_document_segments(llm_segments)
                clear_visual_pages(visual_pages_for_extraction)

                result_collections = {
                    "corporate": corporate_results,
                    "identity": identity_results,
                    "other": other_results,
                }
                segment_collections = {
                    "corporate": corporate_segments,
                    "identity": identity_segments,
                    "other": other_segments,
                }
                for class_name in result_collections:
                    failed_segments = segment_collections[class_name][
                        segment_starts[class_name] :
                    ]
                    clear_document_segments(failed_segments)
                    del result_collections[class_name][result_starts[class_name] :]
                    del segment_collections[class_name][segment_starts[class_name] :]

                failed_visual_pages = processed_visual_pages[
                    processed_visual_page_start:
                ]
                clear_visual_pages(failed_visual_pages)
                del processed_visual_pages[processed_visual_page_start:]
                del processing_errors[processing_error_start:]
                del document_records[document_record_start:]
                found_extractable_segments = found_extractable_segments_before
                pages_by_operational_class.clear()
                pages_by_operational_class.update(page_counts_before)
                pipelines_executed.clear()
                pipelines_executed.update(pipelines_before)

                # Preserve a successfully routed class, while unknown routing
                # failures default to unresolved corporate material. In either
                # case the source-scoped error keeps automatic registry work and
                # global target/UBO assertions fail closed.
                error = _build_local_processing_error(
                    error_type="local_processing_failure",
                    message="Local document processing failed for this upload.",
                    stage=document_stage,
                    failure_category=FAILURE_CATEGORY_PREPROCESSING,
                    execution_mode="local_document_isolation",
                )
                error["source_document_id"] = source_document_id
                processing_errors.append(error)
                document_records.append(
                    {
                        "source_document_id": source_document_id,
                        "source_file": filename or None,
                        "document_class": routed_document_class,
                        "pipeline": routed_pipeline,
                        "operational_classes": document_operational_classes,
                        "results": {
                            "corporate": [],
                            "identity": [],
                            "other": [],
                        },
                        "segments": {
                            "corporate": [],
                            "identity": [],
                            "other": [],
                        },
                        "review_segments": {
                            "corporate": [],
                            "identity": [],
                            "other": [],
                        },
                        "review_privacy_blocked": True,
                        "processing_errors": [error],
                    }
                )
                pipelines_executed.update(document_operational_classes)
                if plan is not None:
                    # Routing metadata describes the attempted document even
                    # though every factual accumulator above was rolled back.
                    # Retaining only these page counts lets the closed mixed
                    # contract prove that a failed identity/other sibling was
                    # genuinely involved instead of inventing a second class.
                    failed_class_plans = split_plans or [plan]
                    for failed_plan in failed_class_plans:
                        failed_class = operational_class_for_document_class(
                            failed_plan.document_class
                        )
                        failed_page_count = len(
                            {
                                segment.page
                                for segment in failed_plan.segments
                                if segment.page is not None
                            }
                        ) or len(
                            {
                                visual_page.page
                                for visual_page in failed_plan.visual_pages
                                if visual_page.page is not None
                            }
                        )
                        pages_by_operational_class[failed_class] += failed_page_count
                uploaded_file.raw = b""
                log_event(
                    logging.ERROR,
                    "Document processing failed; rolled back upload and continued",
                    step=document_stage,
                    status="failed",
                )
                continue
    finally:
        clear_uploaded_file_payloads(file_payloads)
        clear_visual_pages(processed_visual_pages)

    if not found_extractable_segments:
        raise HTTPException(status_code=400, detail="No extractable content found in uploaded files.")
    if not corporate_results and not other_results and not identity_results and not processing_errors:
        raise HTTPException(status_code=400, detail="No processable document content found.")

    def build_graph_section(
        results: list[ChunkExtractionResult],
        segments: list,
        *,
        include_provenance: bool = False,
        historical: bool | None = None,
        historical_source_document_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        if not results:
            return None
        stage_started = time.perf_counter()
        raw_entities = [entity for result in results for entity in result.entities]
        raw_relationships = [
            relationship for result in results for relationship in result.relationships
        ]
        deduped_entities = deduplicate_entities(raw_entities)
        deduped_relationships = deduplicate_relationships(raw_relationships)
        dedupe_duration_ms = round((time.perf_counter() - stage_started) * 1000, 2)
        merge_started = time.perf_counter()
        merged_entities = merge_entities(deduped_entities) if deduped_entities else []
        merged_relationships = merge_relationships(deduped_relationships) if deduped_relationships else []
        merge_duration_ms = round((time.perf_counter() - merge_started) * 1000, 2)
        ambiguities = [ambiguity for result in results for ambiguity in result.ambiguities]
        initial_output = FinalUBOResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in merged_entities],
                # Mixed historical/current groups must retain assertion-level
                # source boundaries until post-processing builds the separate
                # current UBO graph. The ordinary path keeps its established
                # eager merge for performance and compatibility.
                "relationships": [
                    relationship.model_dump(mode="json")
                    for relationship in (
                        raw_relationships
                        if historical_source_document_ids
                        else merged_relationships
                    )
                ],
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
            final_output = post_process_final_output(
                initial_output,
                segments,
                ambiguities,
                historical=historical,
                historical_source_document_ids=historical_source_document_ids,
            )
        finalize_duration_ms = round((time.perf_counter() - finalize_started) * 1000, 2)
        response_started = time.perf_counter()
        payload = build_response_payload(
            final_output,
            include_provenance=include_provenance,
            public_id_key=dossier_public_id_key,
        )
        payload["relationships"] = _disambiguate_duplicate_relationship_ids(
            payload.get("relationships") or []
        )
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

    def build_failed_graph_section() -> dict[str, Any]:
        """Build a typed, fail-closed component for a routed class with no facts.

        A document-local processing failure still has a known operational
        class.  Representing that single class as ``mixed`` would invent a
        second result class and violate the public response contract.  This
        empty graph carries no inferred entity, relationship, target, or UBO;
        the source-scoped processing error added below supplies the degraded
        state.
        """

        empty_result = FinalUBOResult.model_validate(
            {
                "entities": [],
                "relationships": [],
                "ubo_analysis": {
                    "target_entity": None,
                    "methodology_version": "python-ubo-engine-v2",
                    "ubo_list": [],
                    "ownership_ubos": [],
                    "foundation_ubos": [],
                    "control_ubos": [],
                    "fallback_ubos": [],
                    "chains": [],
                    "notes": ["Document processing failed before any reliable graph fact was produced."],
                    "unresolved_ambiguities": ["document_processing_incomplete"],
                },
            }
        )
        return build_response_payload(empty_result, public_id_key=dossier_public_id_key)

    corporate_payload: dict[str, Any] | None = None
    other_payload: dict[str, Any] | None = None
    identity_payload: dict[str, Any] | None = None
    document_payload_items: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    corporate_source_document_ids: list[str] = []
    target_groups: dict[str, list[dict[str, Any]]] = {}
    corporate_review_ordinal = 0
    for record in document_records:
        record_results = record["results"].get("corporate") or []
        record_segments = record["segments"].get("corporate") or []
        if "corporate" in record.get("operational_classes", []):
            corporate_source_document_ids.append(record["source_document_id"])
        record_payload = build_graph_section(
            record_results,
            record_segments,
            include_provenance=True,
            historical=record["document_class"] == "formation_deed",
        )
        record_errors = record["processing_errors"]
        record_component_payloads = [record_payload] if record_payload is not None else []
        record_identity_results = record["results"].get("identity") or []
        if record_identity_results:
            record_identity_entities = merge_entities(
                deduplicate_entities(
                    [
                        entity
                        for result in record_identity_results
                        for entity in result.entities
                    ]
                )
            )
            record_identity_payload = build_identity_response_payload(
                record_identity_entities,
                [
                    ambiguity
                    for result in record_identity_results
                    for ambiguity in result.ambiguities
                ],
                supporting_texts=[
                    segment.text
                    for segment in (record["segments"].get("identity") or [])
                    if segment.text
                ],
                public_id_key=dossier_public_id_key,
            )
            record_component_payloads.append(record_identity_payload)
        record_other_results = record["results"].get("other") or []
        if record_other_results:
            record_other_payload = build_graph_section(
                record_other_results,
                record["segments"].get("other") or [],
                include_provenance=True,
                historical=False,
            )
            if record_other_payload is not None:
                record_component_payloads.append(record_other_payload)
        if len(record_component_payloads) > 1:
            base_record_quality = _aggregate_dossier_quality(record_component_payloads)
        elif record_component_payloads:
            base_record_quality = record_component_payloads[0].get("quality")
        else:
            base_record_quality = None
        record_quality = _merge_quality_flags(
            base_record_quality,
            degraded=_build_degraded_summary(record_errors) if record_errors else None,
            processing_errors=record_errors,
        )
        if record_payload is not None:
            # Per-document and later dossier aggregation must reflect failures
            # at this exact source boundary, not only a final global summary.
            corporate_record_quality = _merge_quality_flags(
                record_payload.get("quality"),
                degraded=_build_degraded_summary(record_errors) if record_errors else None,
                processing_errors=record_errors,
            )
            record_payload["quality"] = corporate_record_quality
            record_payload["confidence"] = corporate_record_quality["confidence"]
            record_payload["degraded_mode"] = corporate_record_quality["degraded_mode"]
            record_payload["evidence_strength"] = corporate_record_quality["evidence_strength"]
            record_payload["evidence_coverage"] = corporate_record_quality["evidence_coverage"]
            record_payload["ambiguity_flags"] = corporate_record_quality["ambiguity_flags"]
        metadata_segments = [
            segment
            for segment_collection in record.get("segments", {}).values()
            for segment in segment_collection
        ]
        document_metadata = build_document_metadata(
            document_class=record["document_class"],
            segments=metadata_segments,
            source_file=record.get("source_file"),
        )
        document_entry = {
            "source_document_id": record["source_document_id"],
            "source_file": maybe_public_field(
                "source_file",
                Path(record["source_file"]).name if record.get("source_file") else None,
            ),
            "document_class": record["document_class"],
            **document_metadata,
            "pipeline": record["pipeline"],
            "target_entity_ids": [],
            "target_scope_ids": [],
            "quality": record_quality,
            "processing_errors": record_errors,
        }
        ai_document_review: AIDocumentReviewResult | None = None
        if "corporate" in record.get("operational_classes", []):
            corporate_review_ordinal += 1
            if record_payload is None:
                ai_document_review = unavailable_ai_review(
                    "extraction_incomplete",
                    source_document_id=record["source_document_id"],
                )
            elif record.get("review_privacy_blocked"):
                ai_document_review = unavailable_ai_review(
                    "privacy_guard",
                    source_document_id=record["source_document_id"],
                )
            if ai_document_review is not None:
                document_entry["ai_document_review"] = ai_document_review.model_dump(mode="json")
        documents.append(document_entry)
        if record_payload is None:
            continue
        item = {
            "source_document_id": record["source_document_id"],
            "results": record_results,
            "segments": record_segments,
            "payload": record_payload,
            "document_entry": document_entry,
            "ai_document_review": ai_document_review,
            "review_segments": record.get("review_segments", {}).get("corporate") or [],
            "review_ordinal": corporate_review_ordinal,
        }
        document_payload_items.append(item)
        graph = record_payload.get("graph") or {}
        target_id = graph.get("target_entity_id")
        if graph.get("target_resolution_status") != "resolved" or not target_id:
            continue
        target_entity = next(
            (entity for entity in record_payload.get("entities") or [] if entity.get("id") == target_id),
            None,
        )
        if target_entity is None:
            continue
        registration_key = _validated_registration_group_key(target_entity)
        # Exact register identity is the only automatic cross-document grouping
        # signal. Name-only matches remain independent to avoid dossier leakage.
        group_key = f"registration:{registration_key}" if registration_key else f"document:{record['source_document_id']}"
        target_groups.setdefault(group_key, []).append(item)

    targets: list[dict[str, Any]] = []
    target_group_payloads: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for group_key in sorted(target_groups):
        grouped_items = target_groups[group_key]
        grouped_results = _align_grouped_target_aliases(grouped_items)
        grouped_segments = [segment for item in grouped_items for segment in item["segments"]]
        group_payload = (
            grouped_items[0]["payload"]
            if len(grouped_items) == 1
            else build_graph_section(
                grouped_results,
                grouped_segments,
                include_provenance=True,
                historical=all(
                    item["document_entry"]["document_class"] == "formation_deed"
                    for item in grouped_items
                ),
                historical_source_document_ids=(
                    {
                        item["source_document_id"]
                        for item in grouped_items
                        if item["document_entry"]["document_class"] == "formation_deed"
                    }
                    if any(
                        item["document_entry"]["document_class"] != "formation_deed"
                        for item in grouped_items
                    )
                    else None
                ),
            )
        )
        if group_payload is None:
            continue
        target_id = (group_payload.get("graph") or {}).get("target_entity_id")
        if not target_id:
            continue
        source_document_ids = [item["source_document_id"] for item in grouped_items]
        primary_local_target_id = (
            (grouped_items[0]["payload"].get("graph") or {}).get("target_entity_id")
            or target_id
        )
        # This ID is dossier-unique and directly dereferenceable in the scoped
        # top-level entity union, even when the grouped target uses an alias ID.
        target_scope_id = f"{source_document_ids[0]}::{primary_local_target_id}"
        for item in grouped_items:
            item["document_entry"]["target_entity_ids"].append(target_id)
            item["document_entry"]["target_scope_ids"].append(target_scope_id)
            # Each second pass stays document-local. Sending the merged target
            # payload here would disclose sibling-document facts to a model call
            # that has no corresponding sibling pages and could create false
            # mismatch findings. Target presentation aggregates the independent,
            # source-bound document reviews below.
        registry_subject = extracted_company_from_corporate_payload(group_payload, require_resolved_target=True)
        target_errors = [
            error
            for item in grouped_items
            for error in item["document_entry"].get("processing_errors") or []
        ]
        target_quality = _merge_quality_flags(
            group_payload.get("quality"),
            degraded=_build_degraded_summary(target_errors) if target_errors else None,
            processing_errors=target_errors,
        )
        target_aliases = _document_bound_target_aliases(grouped_items)
        target_entry = {
            "target_entity_id": target_id,
            "target_scope_id": target_scope_id,
            "source_document_ids": source_document_ids,
            "entities": group_payload.get("entities") or [],
            "relationships": group_payload.get("relationships") or [],
            "graph": group_payload.get("graph") or {},
            "ubo_analysis": group_payload.get("ubo_analysis") or {},
            "quality": target_quality,
            "registry_subject": registry_subject.model_dump(mode="json") if registry_subject is not None else None,
        }
        target_entry["result_status"] = _classify_target_result(
            target_entry,
            document_entries=[item["document_entry"] for item in grouped_items],
        )
        if target_aliases:
            target_entry["aliases"] = target_aliases
        targets.append(target_entry)
        target_group_payloads.append((group_payload, grouped_items))

    pending_review_items = [
        item
        for item in document_payload_items
        if item.get("ai_document_review") is None
    ]
    if pending_review_items:
        remaining_job_seconds = (
            JOB_PROCESSING_TIMEOUT_SECONDS
            - (time.monotonic() - extraction_started_at)
            - 20.0
        )
        if ENABLE_AI_DOCUMENT_REVIEW and remaining_job_seconds < AI_DOCUMENT_REVIEW_TIMEOUT_SECONDS + 5.0:
            pending_results = [
                unavailable_ai_review(
                    "job_review_budget_exhausted",
                    source_document_id=item["source_document_id"],
                )
                for item in pending_review_items
            ]
        else:
            # Calls are independent and capped by AI_DOCUMENT_REVIEW_MAX_DOCUMENTS.
            # Starting them together bounds wall-clock latency to one SDK timeout
            # window instead of multiplying it by the dossier document count.
            pending_results = await asyncio.gather(
                *(
                    _run_ai_document_review(
                        source_document_id=item["source_document_id"],
                        segments=item["review_segments"],
                        extracted_payload={
                            **item.get("review_extracted_payload", item["payload"]),
                            "document_class": item["document_entry"]["document_class"],
                            "issued_at": item["document_entry"].get("issued_at"),
                            "as_of_date": item["document_entry"].get("as_of_date"),
                            "registration_date": item["document_entry"].get("registration_date"),
                            "is_historical": item["document_entry"].get("is_historical", False),
                            "freshness_status": item["document_entry"].get("freshness_status"),
                        },
                        processing_errors=item["document_entry"].get("processing_errors") or [],
                        review_ordinal=item["review_ordinal"],
                    )
                    for item in pending_review_items
                )
            )
        for item, review in zip(pending_review_items, pending_results, strict=True):
            item["ai_document_review"] = review
            item["document_entry"]["ai_document_review"] = review.model_dump(mode="json")

    # The extraction completeness status remains deterministic and deliberately
    # orthogonal to a non-authoritative model audit. Review findings are exposed
    # separately and never mutate graph facts or UBO conclusions.
    for target_entry, (_group_payload, grouped_items) in zip(
        targets,
        target_group_payloads,
        strict=True,
    ):
        target_reviews = [
            item["ai_document_review"]
            for item in grouped_items
            if isinstance(item.get("ai_document_review"), AIDocumentReviewResult)
        ]
        if target_reviews:
            target_entry["ai_document_review"] = aggregate_ai_reviews(target_reviews).model_dump(mode="json")

    resolved_corporate_document_ids = {
        item["source_document_id"]
        for _, grouped_items in target_group_payloads
        for item in grouped_items
    }
    unresolved_corporate_document_ids = [
        source_document_id
        for source_document_id in corporate_source_document_ids
        if source_document_id not in resolved_corporate_document_ids
    ]
    has_unresolved_corporate_documents = bool(unresolved_corporate_document_ids)

    if len(targets) == 1 and not has_unresolved_corporate_documents:
        # The legacy single-target projection keeps unscoped entity IDs. Reuse
        # that public ID as the additive scope key so it remains directly
        # dereferenceable; document prefixes are necessary only in a dossier
        # union where independent targets can otherwise collide.
        legacy_target_id = targets[0]["target_entity_id"]
        targets[0]["target_scope_id"] = legacy_target_id
        for item in target_group_payloads[0][1]:
            item["document_entry"]["target_scope_ids"] = [legacy_target_id]
        _public_target_payload, grouped_items = target_group_payloads[0]
        # Rebuild the legacy projection with its existing provenance flags while
        # the additive target entry exposes bounded, document-scoped evidence.
        corporate_payload = build_graph_section(
            _align_grouped_target_aliases(grouped_items),
            [segment for item in grouped_items for segment in item["segments"]],
            historical=all(
                item["document_entry"]["document_class"] == "formation_deed"
                for item in grouped_items
            ),
            historical_source_document_ids=(
                {
                    item["source_document_id"]
                    for item in grouped_items
                    if item["document_entry"]["document_class"] == "formation_deed"
                }
                if any(
                    item["document_entry"]["document_class"] != "formation_deed"
                    for item in grouped_items
                )
                else None
            ),
        )
        if corporate_payload is not None:
            corporate_payload["documents"] = documents
            corporate_payload["targets"] = targets
            unresolved_source_document_ids: list[str] = []
            corporate_payload["dossier"] = {
                "scope": "all_documents",
                "source_document_ids": [document["source_document_id"] for document in documents],
                "target_entity_ids": [targets[0]["target_entity_id"]],
                "target_scope_ids": [targets[0]["target_scope_id"]],
                "unresolved_source_document_ids": unresolved_source_document_ids,
                "target_count": 1,
                "entity_count": len(corporate_payload.get("entities") or []),
                "relationship_count": len(corporate_payload.get("relationships") or []),
                **_build_dossier_result_summary(
                    targets=targets,
                    documents=documents,
                    unresolved_source_document_ids=unresolved_source_document_ids,
                ),
            }
    elif len(corporate_source_document_ids) > 1:
        if len(targets) > 1:
            dossier_target_status = "multiple_targets"
        elif len(targets) == 1:
            dossier_target_status = "ambiguous"
        else:
            dossier_target_status = "unresolved"
        corporate_payload = _build_multi_target_corporate_payload(
            document_payloads=document_payload_items,
            documents=documents,
            targets=targets,
            target_resolution_status=dossier_target_status,
            corporate_source_document_ids=corporate_source_document_ids,
        )
    else:
        # With one corporate document, a document-local unresolved graph is
        # safe to expose. Multiple documents are handled above and are never
        # globally recomputed into an accidental target winner.
        corporate_payload = (
            build_graph_section(
                document_payload_items[0]["results"],
                document_payload_items[0]["segments"],
                historical=(
                    document_payload_items[0]["document_entry"]["document_class"]
                    == "formation_deed"
                ),
            )
            if document_payload_items
            else build_graph_section(corporate_results, corporate_segments)
        )
        if corporate_payload is not None:
            corporate_payload["documents"] = documents
            corporate_payload["targets"] = []
            corporate_payload["dossier"] = {
                "scope": "all_documents",
                "source_document_ids": [document["source_document_id"] for document in documents],
                "target_entity_ids": [],
                "target_scope_ids": [],
                "unresolved_source_document_ids": unresolved_corporate_document_ids,
                "target_count": 0,
                "entity_count": len(corporate_payload.get("entities") or []),
                "relationship_count": len(corporate_payload.get("relationships") or []),
                **_build_dossier_result_summary(
                    targets=[],
                    documents=documents,
                    unresolved_source_document_ids=unresolved_corporate_document_ids,
                ),
            }
    if corporate_payload is None and corporate_source_document_ids:
        # A corporate upload that failed before producing graph facts remains a
        # first-class unresolved dossier component. Otherwise a successful
        # identity/other sibling would incorrectly turn the response into an
        # identity-only result and hide the failed corporate scope entirely.
        corporate_payload = _build_multi_target_corporate_payload(
            document_payloads=document_payload_items,
            documents=documents,
            targets=[],
            target_resolution_status="unresolved",
            corporate_source_document_ids=corporate_source_document_ids,
        )
    other_payload = build_graph_section(other_results, other_segments, historical=False)
    if identity_results:
        identity_entities = merge_entities(
            deduplicate_entities([entity for result in identity_results for entity in result.entities])
        )
        identity_notes = [ambiguity for result in identity_results for ambiguity in result.ambiguities]
        identity_payload = build_identity_response_payload(
            identity_entities,
            identity_notes,
            supporting_texts=[segment.text for segment in identity_segments if segment.text],
            public_id_key=dossier_public_id_key,
        )

    involved_operational_classes = {
        class_name
        for record in document_records
        for class_name in record.get("operational_classes", [])
        if class_name in {"corporate", "identity", "other"}
    }
    if (
        processing_errors
        and corporate_payload is None
        and identity_payload is None
        and other_payload is None
        and len(involved_operational_classes) == 1
    ):
        # Preserve the real routed class even when its only document failed.
        # The component is deliberately empty; no fallback target or UBO may
        # be inferred merely to satisfy the response envelope.
        failed_class = next(iter(involved_operational_classes))
        if failed_class == "identity":
            identity_payload = build_identity_response_payload(
                [],
                [],
                supporting_texts=[],
                public_id_key=dossier_public_id_key,
            )
        elif failed_class == "other":
            other_payload = build_failed_graph_section()

    for record in document_records:
        for review_segments in (record.get("review_segments") or {}).values():
            clear_document_segments(review_segments)
    clear_document_segments(corporate_segments)
    clear_document_segments(other_segments)
    clear_document_segments(identity_segments)

    if (
        corporate_payload
        and not identity_payload
        and not other_payload
    ):
        # Eligibility is evaluated independently inside each resolved target;
        # an unrelated failed document must not suppress a safe target check.
        if corporate_payload.get("targets"):
            corporate_payload = await maybe_attach_registry_check(corporate_payload)
        payload = {
            **corporate_payload,
            "document_result_type": "corporate",
            "corporate_result": corporate_payload,
        }
    elif (
        other_payload
        and not identity_payload
        and not corporate_payload
    ):
        payload = {
            **other_payload,
            "document_result_type": "other",
            "other_result": other_payload,
        }
    elif (
        identity_payload
        and not corporate_payload
        and not other_payload
    ):
        payload = {
            "document_result_type": "identity",
            "identity_result": identity_payload,
        }
    else:
        if corporate_payload and corporate_payload.get("targets"):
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
    if len(involved_operational_classes) > 1 and "routing" not in payload:
        # A failed sibling pipeline remains observable as scoped degraded
        # metadata, but it does not manufacture a second substantive result
        # component merely to justify the ``mixed`` discriminator.
        payload["routing"] = {
            "pipelines_executed": sorted(pipelines_executed),
            "pages_by_class": pages_by_operational_class,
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
        component_payloads = [
            component
            for component in (corporate_payload, identity_payload, other_payload)
            if isinstance(component, dict) and component.get("quality")
        ]
        base_quality = payload.get("quality")
        if payload.get("document_result_type") == "mixed" and component_payloads:
            base_quality = _aggregate_dossier_quality(component_payloads)
            base_quality["scope"] = "mixed"
        payload["quality"] = _merge_quality_flags(
            base_quality,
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
        # JSONResponse bypasses FastAPI's response-model serializer. Project
        # through the closed DTO here so no unknown OCR, prompt, or provider
        # field can survive the actual synchronous outbound boundary.
        from api.response_schemas import project_public_extraction_result

        public_payload = project_public_extraction_result(payload)
        log_event(logging.INFO, "Extraction completed", step="response", status="ok")
        return JSONResponse(public_payload, headers={REQUEST_ID_HEADER: request_id_ctx.get()})
    finally:
        clear_uploaded_file_payloads(file_payloads)
