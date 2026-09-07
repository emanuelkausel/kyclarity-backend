"""Extraction strategy and parser-first routing helpers.

The functions in this module decide which segments are worth sending to the
LLM, when chunking is necessary, and when deterministic parser-first output is
already strong enough. Routing heuristics now import their dependencies
directly so strategy selection no longer depends on the backend facade.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys

from config.runtime import (
    CHUNK_CHAR_LIMIT,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    COMPLEXITY_THRESHOLD,
    OCR_NOISE_THRESHOLD,
    PRIVACY_STRICT_MINIMIZATION,
    ProcessingStrategyMetrics,
    SINGLE_CALL_MAX_PAGES,
    SINGLE_CALL_MAX_RELEVANT_CHARS,
    SINGLE_CALL_MAX_SEGMENTS,
    STRICT_LLM_MAX_CHARS,
    STRICT_LLM_MAX_SEGMENTS,
    DocumentChunk,
    DocumentSegment,
    FileIngestionPlan,
)
from domain.deduplication import (
    choose_preferred_value,
    deduplicate_entities,
    deduplicate_relationships,
    merge_entities,
    merge_relationships,
)
from domain.logging_utils import log_event
from domain.normalization import normalize_whitespace
from domain.privacy import privacy_transform_text_for_upstream
from parsers.corporate_sections import (
    parse_formation_deed_ownerships,
    parse_liechtenstein_ownerships,
    parse_liechtenstein_role_assignments,
)
from services.ingestion_service import build_visual_page_tiles, collect_document_text
from services.parser_service import (
    build_parser_entity,
    build_parser_relationship,
    extract_ownership_row_hints,
    extract_shareholder_contributions,
    find_matching_austrian_person_registry_number,
    has_register_ownership_markers,
    infer_entity_type_from_name,
    normalize_ownership_percent,
    parse_austrian_person_registry_entries,
    parse_company_status_details,
    parse_identity_document_entities,
    parse_register_address,
    parse_register_role_assignments,
    parse_register_subject_entity,
    parse_registered_seat,
)
from services.relationship_service import extract_partnership_role_relationships
from schemas import ChunkExtractionResult, Entity


REGISTER_ROLE_RELATIONSHIP_TYPES = {
    "managing_director": "managing_director_of",
    "insolvency_administrator": "insolvency_administrator_of",
    "deputy_insolvency_administrator": "deputy_insolvency_administrator_of",
    "auditor": "auditor_of",
}


OWNERSHIP_DOCUMENT_CLASSES = {
    "corporate_register_excerpt",
    "corporate_support_document",
    "formation_deed",
    "shareholder_list",
    "share_capital_table",
    "partnership_register",
    "foundation_or_trust_document",
    "organigram_or_structure_chart",
}
SUBJECT_ADDRESS_DOCUMENT_CLASSES = {
    "corporate_register_excerpt",
    "corporate_support_document",
    "formation_deed",
    "shareholder_list",
    "share_capital_table",
    "partnership_register",
    "foundation_or_trust_document",
    "organigram_or_structure_chart",
}
IDENTITY_MARKER_PATTERN = re.compile(
    r"\b(pass[-\s]?nr|passport\s+no|passport|identity card|personalausweis|mrz|p<[a-z]{3})\b",
    re.I,
)
RESIDENCY_MARKER_PATTERN = re.compile(
    r"\b(meldebestaetigung|meldebestatigung|wohnadresse|residence permit|residency|residence registration|address registration)\b",
    re.I,
)
SUBJECT_MARKER_PATTERN = re.compile(
    r"\b(firma|name der gesellschaft|firma der gesellschaft lautet|rechtsform|commercial register|register excerpt)\b",
    re.I,
)
ADDRESS_MARKER_PATTERN = re.compile(
    r"\b(geschaeftsanschrift|geschäftsanschrift|anschrift|adresse|address|sitz)\b",
    re.I,
)
MANAGEMENT_MARKER_PATTERN = re.compile(
    r"\b(geschaeftsfuehrer|geschäftsführer|managing director|director|administrateur)\b",
    re.I,
)
FOUNDATION_MARKER_PATTERN = re.compile(
    r"\b(foundation|trust|trustee|settlor|beneficiary|stiftung|privatstiftung)\b",
    re.I,
)
SECTION_LABEL_PATTERN = re.compile(
    r"\b("
    r"firma|rechtsform|geschaeftsanschrift|geschäftsanschrift|geschaeftsfuehrer/?in|geschäftsführer/?in|"
    r"gesellschafter/?in|stammkapital|kapital|capital social|share capital|"
    r"unbeschraenkt haftende/r gesellschafter/in|unbeschränkt haftende/r gesellschafter/in|"
    r"kommanditist/in|residence permit|passport no|pass-nr"
    r")\b",
    re.I,
)

OPERATIONAL_CLASS_CORPORATE = "corporate"
OPERATIONAL_CLASS_IDENTITY = "identity"
OPERATIONAL_CLASS_OTHER = "other"


def llm_task_for_document_class(document_class: str) -> str:
    if document_class == "identity_document":
        return "identity"
    if document_class in OWNERSHIP_DOCUMENT_CLASSES:
        return "ownership"
    if document_class in SUBJECT_ADDRESS_DOCUMENT_CLASSES:
        return "subject_address"
    return "generic"


def operational_class_for_document_class(document_class: str) -> str:
    if document_class == "identity_document":
        return OPERATIONAL_CLASS_IDENTITY
    if document_class in OWNERSHIP_DOCUMENT_CLASSES or document_class in SUBJECT_ADDRESS_DOCUMENT_CLASSES:
        return OPERATIONAL_CLASS_CORPORATE
    return OPERATIONAL_CLASS_OTHER


def _privacy_strict_minimization_enabled() -> bool:
    main_module = sys.modules.get("main")
    return getattr(main_module, "PRIVACY_STRICT_MINIMIZATION", PRIVACY_STRICT_MINIMIZATION)


def classify_line_signals(text: str) -> set[str]:
    signals: set[str] = set()
    compact = normalize_whitespace(text)
    lowered = compact.lower()
    if not compact:
        return signals
    if IDENTITY_MARKER_PATTERN.search(compact):
        signals.add("identity")
    if RESIDENCY_MARKER_PATTERN.search(compact):
        signals.add("residency")
    if SUBJECT_MARKER_PATTERN.search(compact):
        signals.add("subject")
    if ADDRESS_MARKER_PATTERN.search(compact):
        signals.add("address")
    if MANAGEMENT_MARKER_PATTERN.search(compact):
        signals.add("management")
    if FOUNDATION_MARKER_PATTERN.search(compact):
        signals.add("foundation")
    if has_register_ownership_markers(compact) or extract_ownership_row_hints(compact):
        signals.add("ownership")
    if re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*%", compact) or re.search(r"\b(?:eur|usd|chf|gbp|€)\b", lowered):
        signals.add("ownership")
    if "kommanditist" in lowered or "komplement" in lowered or "haftende" in lowered:
        signals.add("ownership")
    return signals


def classify_operational_bucket_from_signals(signals: set[str], fallback_bucket: str) -> str:
    # Address words occur routinely on identity documents. They are not a
    # corporate signal unless the page is already in a corporate context;
    # stronger register/ownership/management markers remain authoritative.
    strong_corporate_signals = {"ownership", "subject", "management", "foundation"}
    has_identity = "identity" in signals
    has_residency = "residency" in signals
    has_strong_corporate = bool(signals & strong_corporate_signals)
    has_contextual_address = "address" in signals and fallback_bucket == OPERATIONAL_CLASS_CORPORATE
    if has_identity and has_strong_corporate:
        return OPERATIONAL_CLASS_OTHER
    if has_identity or (has_residency and not has_strong_corporate):
        return OPERATIONAL_CLASS_IDENTITY
    if has_strong_corporate or (has_contextual_address and not has_residency):
        return OPERATIONAL_CLASS_CORPORATE
    return fallback_bucket


def classify_segment_operational_bucket(segment: DocumentSegment, *, fallback_bucket: str) -> str:
    return classify_operational_bucket_from_signals(
        classify_line_signals(segment.text),
        fallback_bucket=fallback_bucket,
    )


def _has_dominant_structured_corporate_context(segments: list[DocumentSegment]) -> bool:
    """Distinguish an incidental ID mention from a genuinely mixed short page.

    Notarial introductions can mention a passport before a complete register
    extract. Treat that page as corporate only when multiple independent
    section families establish a dominant structured register context. The ID
    line is still excluded from upstream text and the raw page image is never
    forwarded.
    """

    strong_signals: set[str] = set()
    corporate_line_count = 0
    identity_line_count = 0
    for segment in segments:
        for line in segment.text.splitlines():
            signals = classify_line_signals(line)
            if "identity" in signals:
                identity_line_count += 1
            line_corporate_signals = signals & {
                "ownership",
                "subject",
                "management",
                "foundation",
            }
            if line_corporate_signals:
                corporate_line_count += 1
                strong_signals.update(line_corporate_signals)

    return (
        identity_line_count == 1
        and "subject" in strong_signals
        and len(strong_signals) >= 3
        and corporate_line_count >= 3
    )


def document_class_for_operational_bucket(bucket: str, *, original_document_class: str) -> str:
    if bucket == OPERATIONAL_CLASS_IDENTITY:
        return "identity_document"
    if bucket == OPERATIONAL_CLASS_CORPORATE:
        if operational_class_for_document_class(original_document_class) == OPERATIONAL_CLASS_CORPORATE:
            return original_document_class
        return "corporate_support_document"
    return "generic_unstructured_document"


def split_plan_for_operational_classes(plan: FileIngestionPlan) -> list[FileIngestionPlan]:
    """Split mixed uploads into class-separated subplans before extraction.

    The split happens before payload building so identity/residency content can
    no longer silently widen corporate ownership prompts.
    """

    if not plan.segments:
        return [plan]

    fallback_bucket = operational_class_for_document_class(plan.document_class)
    page_segments: dict[int | None, list[DocumentSegment]] = {}
    for segment in plan.segments:
        page_segments.setdefault(segment.page, []).append(segment)

    page_buckets: dict[int | None, str] = {}
    page_signals_by_page: dict[int | None, set[str]] = {}
    dominant_corporate_pages: set[int | None] = set()
    for page, bucket_segments in page_segments.items():
        page_signals: set[str] = set()
        for segment in bucket_segments:
            page_signals.update(classify_line_signals(segment.text))
        page_signals_by_page[page] = page_signals
        if (
            fallback_bucket == OPERATIONAL_CLASS_CORPORATE
            and "identity" in page_signals
            and _has_dominant_structured_corporate_context(bucket_segments)
        ):
            dominant_corporate_pages.add(page)
            page_buckets[page] = OPERATIONAL_CLASS_CORPORATE
        else:
            page_buckets[page] = classify_operational_bucket_from_signals(
                page_signals,
                fallback_bucket=fallback_bucket,
            )

    buckets_present = set(page_buckets.values())
    if (
        len(buckets_present) == 1
        and next(iter(buckets_present)) == fallback_bucket
        and not dominant_corporate_pages
    ):
        return [plan]

    split_plans: list[FileIngestionPlan] = []
    for bucket in (OPERATIONAL_CLASS_CORPORATE, OPERATIONAL_CLASS_IDENTITY, OPERATIONAL_CLASS_OTHER):
        selected_pages = {page for page, page_bucket in page_buckets.items() if page_bucket == bucket}
        if not selected_pages:
            continue
        bucket_segments = [segment for segment in plan.segments if segment.page in selected_pages]
        bucket_relevant_segments = [segment for segment in plan.relevant_segments if segment.page in selected_pages]
        bucket_visual_pages = [visual_page for visual_page in plan.visual_pages if visual_page.page in selected_pages]
        if not bucket_segments and not bucket_visual_pages:
            continue
        has_mixed_sensitive_page = any(
            "identity" in page_signals_by_page[page]
            and bool(page_signals_by_page[page] & {"ownership", "subject", "management", "foundation"})
            and page not in dominant_corporate_pages
            for page in selected_pages
        )
        requires_identity_line_redaction = any(
            page in dominant_corporate_pages for page in selected_pages
        )
        split_plans.append(
            FileIngestionPlan(
                pipeline=plan.pipeline,
                segments=bucket_segments,
                visual_pages=bucket_visual_pages,
                relevant_segments=bucket_relevant_segments or bucket_segments,
                strategy_hint=plan.strategy_hint,
                document_class=document_class_for_operational_bucket(
                    bucket,
                    original_document_class=plan.document_class,
                ),
                decision_trace=[
                    *plan.decision_trace,
                    f"operational_split={bucket}",
                    f"selected_pages={sorted(page for page in selected_pages if page is not None)}",
                    *(["mixed_sensitive_page_fail_closed"] if has_mixed_sensitive_page else []),
                    *(
                        ["identity_line_redaction_required"]
                        if requires_identity_line_redaction
                        else []
                    ),
                ],
                source_document_id=plan.source_document_id,
                extraction_method=plan.extraction_method,
            )
        )

    log_event(
        logging.INFO,
        (
            f"Split mixed upload into operational classes "
            f"(corporate_pages={sum(1 for bucket in page_buckets.values() if bucket == OPERATIONAL_CLASS_CORPORATE)}, "
            f"identity_pages={sum(1 for bucket in page_buckets.values() if bucket == OPERATIONAL_CLASS_IDENTITY)}, "
            f"other_pages={sum(1 for bucket in page_buckets.values() if bucket == OPERATIONAL_CLASS_OTHER)})"
        ),
        step="document_class_split",
        status="ok",
    )
    return split_plans or [plan]


def line_allowed_for_task(signals: set[str], task: str) -> bool:
    if task == "identity":
        return "identity" in signals
    if "identity" in signals and task != "identity":
        return False
    if "residency" in signals and task in {"ownership", "subject_address"} and not (signals & {"subject", "address"}):
        return False
    if task == "ownership":
        return bool(signals & {"ownership", "subject", "address", "management", "foundation"})
    if task == "subject_address":
        return bool(signals & {"subject", "address", "management", "foundation"})
    if task == "generic":
        return "identity" not in signals and "residency" not in signals
    return False


def build_relevant_line_snippets(lines: list[str], *, task: str) -> list[str]:
    if not lines:
        return []
    selected_indices: set[int] = set()
    for index, line in enumerate(lines):
        signals = classify_line_signals(line)
        if not line_allowed_for_task(signals, task):
            continue
        selected_indices.add(index)
        if index > 0:
            previous = lines[index - 1]
            previous_signals = classify_line_signals(previous)
            previous_is_safe_context = not (previous_signals & {"identity", "residency"})
            if previous_is_safe_context and (
                line_allowed_for_task(previous_signals, task)
                or SECTION_LABEL_PATTERN.search(previous)
                or task in {"ownership", "subject_address"}
            ):
                selected_indices.add(index - 1)
        if index + 1 < len(lines):
            next_line = lines[index + 1]
            next_signals = classify_line_signals(next_line)
            next_is_safe_context = not (next_signals & {"identity", "residency"})
            if next_is_safe_context and (
                line_allowed_for_task(next_signals, task) or SECTION_LABEL_PATTERN.search(line)
            ):
                selected_indices.add(index + 1)
    if not selected_indices and task == "generic":
        return lines[: min(len(lines), 6)]
    return [lines[index] for index in sorted(selected_indices)]


def minimize_segment_for_llm(segment: DocumentSegment, *, task: str) -> DocumentSegment | None:
    lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
    if not lines:
        return None
    selected_lines = build_relevant_line_snippets(lines, task=task)
    if not selected_lines:
        compact = normalize_whitespace(segment.text)
        if not compact:
            return None
        if task == "identity":
            if not IDENTITY_MARKER_PATTERN.search(compact):
                return None
            selected_text = compact[:1200]
        elif task in {"ownership", "subject_address"}:
            return None
        else:
            selected_text = compact[:900]
    else:
        selected_text = "\n".join(selected_lines)
    selected_text = privacy_transform_text_for_upstream(selected_text)
    if not selected_text.strip():
        return None
    return DocumentSegment(
        source_file=segment.source_file,
        page=segment.page,
        text=selected_text[:1600].strip(),
        source_document_id=segment.source_document_id,
        extraction_method=segment.extraction_method,
    )


def redact_identity_lines_for_non_identity_task(
    segments: list[DocumentSegment],
) -> list[DocumentSegment]:
    """Remove identity-bearing lines even when broad minimization is disabled.

    ``PRIVACY_STRICT_MINIMIZATION`` controls payload breadth, but it must not
    turn an explicit mixed-page privacy boundary off. The caller uses this only
    for corporate pages that routing marked as requiring identity redaction.
    """

    redacted: list[DocumentSegment] = []
    for segment in segments:
        safe_lines = [
            line
            for line in segment.text.splitlines()
            if "identity" not in classify_line_signals(line)
        ]
        safe_text = "\n".join(line for line in safe_lines if normalize_whitespace(line)).strip()
        if not safe_text:
            continue
        redacted.append(
            DocumentSegment(
                source_file=segment.source_file,
                page=segment.page,
                text=safe_text,
                source_document_id=segment.source_document_id,
                extraction_method=segment.extraction_method,
            )
        )
    return redacted


def score_segment_relevance(segment) -> int:
    """Cheap relevance scoring used to avoid wasting model calls on obvious noise."""

    text = normalize_whitespace(segment.text).lower()
    if not text:
        return 0

    keyword_groups = {
        "ownership": (
            "owner", "ownership", "shareholder", "shares", "beneficial", "ubo", "holding", "owned by",
            "beneficial owner", "capital", "quota", "equity", "stake", "parent company", "subsidiary",
            "anteil", "beteiligung", "gesellschafter", "hält", "haelt", "participation", "detient", "détient",
        ),
        "control": (
            "director", "manager", "managing", "control", "trustee", "settlor", "beneficiary", "board",
            "geschäftsführer", "geschaeftsfuehrer", "vorstand", "aufsichtsrat", "administrateur",
            "bénéficiaire", "beneficiaire",
        ),
        "identity": ("passport", "id", "identity", "birth", "nationality", "address", "residence"),
        "registration": (
            "register", "registration", "incorporated", "company", "gmbh", "ltd", "inc", "llc", "ag", "kg",
            "ohg", "verein", "anstalt", "s.à r.l.", "sa", "spf", "fondation",
        ),
    }
    score = 0
    for words in keyword_groups.values():
        if any(re.search(r"\b" + re.escape(word) + r"\b", text, re.I) for word in words):
            score += 2

    if re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*%", text):
        score += 3
    if re.search(r"\b(owns?|controls?|director(?:s)?|shareholder(?:s)?|stake|equity|capital|quota|anteil|beteiligung|gesellschafter|detient|détient)\b", text):
        score += 3
    if re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*(percent|%)\b", text):
        score += 2
    if extract_ownership_row_hints(segment.text):
        score += 4
    if has_register_ownership_markers(segment.text):
        score += 4
    if re.search(r"\b(?:eur|usd|chf|gbp|€)\b", text) and re.search(r"\d[.\s,'’]\d{3}", text):
        score += 2
    if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", segment.text):
        score += 1
    if len(text) < 80:
        score -= 1
    return score


def filter_relevant_segments(segments: list) -> list:
    """Keep relevant segments conservatively; fall back to all segments on uncertainty."""

    relevant = [segment for segment in segments if score_segment_relevance(segment) > 0]
    if not relevant:
        log_event(logging.INFO, "Segment pre-filter kept all segments", step="segment_filter", status="fallback")
        return segments
    log_event(
        logging.INFO,
        f"Segment pre-filter kept {len(relevant)} of {len(segments)} segments",
        step="segment_filter",
        status="ok",
    )
    return relevant


def estimate_ocr_noise(segments: list) -> float:
    text = "\n".join(segment.text for segment in segments if segment.text).strip()
    if not text:
        return 0.0
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tokens = re.findall(r"\b\S+\b", text)
    short_lines = sum(1 for line in lines if len(line) < 24)
    broken_tokens = sum(1 for token in tokens if len(token) <= 2 or re.search(r"[A-Za-z]\d|\d[A-Za-z]", token))
    symbol_bursts = len(re.findall(r"[^\w\s]{2,}", text))
    non_alnum_chars = sum(1 for char in text if not char.isalnum() and not char.isspace())
    line_ratio = short_lines / max(len(lines), 1)
    broken_ratio = broken_tokens / max(len(tokens), 1)
    symbol_ratio = symbol_bursts / max(len(lines), 1)
    noise_ratio = non_alnum_chars / max(len(text), 1)
    return min(1.0, (line_ratio * 0.35) + (broken_ratio * 0.35) + (symbol_ratio * 0.2) + (noise_ratio * 0.1))


def has_table_or_list_heaviness(segments: list) -> bool:
    lines = [line.strip() for segment in segments for line in segment.text.splitlines() if line.strip()]
    if not lines:
        return False
    table_like = sum(1 for line in lines if line.count("|") >= 2 or re.search(r"\S+\s{3,}\S+", line))
    list_like = sum(1 for line in lines if re.match(r"^([-*•]|\d+[.)]|[a-zA-Z][.)])\s+", line))
    heading_like = sum(1 for line in lines if re.match(r"^[A-Z][A-Z0-9\s/&-]{6,}$", line))
    dense_colons = sum(1 for line in lines if line.count(":") >= 2)
    heavy_lines = table_like + list_like + heading_like + dense_colons
    return (heavy_lines / max(len(lines), 1)) >= 0.18


def estimate_document_complexity(segments: list) -> float:
    if not segments:
        return 0.0
    normalized_lines = [
        normalize_whitespace(line).lower()
        for segment in segments
        for line in segment.text.splitlines()
        if line.strip() and len(normalize_whitespace(line)) >= 40
    ]
    repeated_lines = len(normalized_lines) - len(set(normalized_lines))
    repeated_ratio = repeated_lines / max(len(normalized_lines), 1)
    multi_page = len({segment.page for segment in segments if segment.page is not None})
    section_breaks = sum(segment.text.count("\n\n") for segment in segments)
    complexity = (
        (1.5 if has_table_or_list_heaviness(segments) else 0.0)
        + min(2.0, section_breaks / 8.0)
        + min(1.5, repeated_ratio * 4.0)
        + min(2.0, multi_page / 3.0)
        + min(1.5, len(segments) / 6.0)
    )
    return round(complexity, 2)


def collect_processing_strategy_metrics(segments: list):
    relevant_char_count = sum(len(segment.text) for segment in segments)
    page_count = len({segment.page for segment in segments if segment.page is not None})
    return ProcessingStrategyMetrics(
        relevant_char_count=relevant_char_count,
        page_count=page_count,
        segment_count=len(segments),
        ocr_noise_score=round(estimate_ocr_noise(segments), 3),
        complexity_score=estimate_document_complexity(segments),
    )


def choose_processing_strategy(segments: list) -> tuple[str, object]:
    """Choose single-call versus chunked processing without involving another model."""

    metrics = collect_processing_strategy_metrics(segments)
    has_high_value_ownership = any(
        extract_ownership_row_hints(segment.text) or has_register_ownership_markers(segment.text)
        for segment in segments
    )
    table_heavy = has_table_or_list_heaviness(segments)
    chunked_reasons = [
        metrics.relevant_char_count > SINGLE_CALL_MAX_RELEVANT_CHARS,
        metrics.page_count > SINGLE_CALL_MAX_PAGES,
        metrics.segment_count > SINGLE_CALL_MAX_SEGMENTS,
        metrics.ocr_noise_score >= OCR_NOISE_THRESHOLD,
        metrics.complexity_score >= COMPLEXITY_THRESHOLD,
        table_heavy,
    ]
    if (
        has_high_value_ownership
        and metrics.relevant_char_count <= min(SINGLE_CALL_MAX_RELEVANT_CHARS, 5500)
        and metrics.page_count <= 3
        and metrics.ocr_noise_score < OCR_NOISE_THRESHOLD
    ):
        chunked_reasons[-1] = False
    strategy = "chunked" if any(chunked_reasons) else "single_call"
    log_event(
        logging.INFO,
        (
            f"Strategy selected={strategy} "
            f"(relevant_chars={metrics.relevant_char_count}, pages={metrics.page_count}, "
            f"segments={metrics.segment_count}, complexity={metrics.complexity_score}, "
            f"ocr_noise={metrics.ocr_noise_score})"
        ),
        step="strategy_choice",
        status="ok",
    )
    return strategy, metrics


def build_segment_block(segment) -> str:
    # Filenames can contain customer or subject identifiers. Page numbers are
    # sufficient for upstream ordering; document identity stays request-local.
    marker_parts = [f"page={segment.page}" if segment.page is not None else "page=null"]
    return f"[{' '.join(marker_parts)}]\n{segment.text.strip()}"


def build_single_call_input(segments: list, *, document_class: str | None = None) -> str:
    pages = sorted({segment.page for segment in segments if segment.page is not None})
    page_span = f"{pages[0]}-{pages[-1]}" if pages else "null"
    combined_blocks = "\n\n".join(build_segment_block(segment) for segment in segments if segment.text.strip())
    metadata_lines = [
        "Selected minimized document snippets:",
        f"- page_span: {page_span}",
        f"- segment_count: {len(segments)}",
    ]
    if document_class:
        metadata_lines.append(f"- document_class: {document_class}")
    return privacy_transform_text_for_upstream(
        "\n".join(metadata_lines) + "\n\nRelevant content only:\n" + combined_blocks
    )


def prepare_segments_for_llm(
    segments: list,
    *,
    document_class: str,
) -> list:
    """Define the privacy boundary for text forwarded to the LLM."""

    if not segments:
        return []
    if not _privacy_strict_minimization_enabled():
        return segments

    task = llm_task_for_document_class(document_class)
    minimized_segments = [
        minimized
        for segment in segments
        if (minimized := minimize_segment_for_llm(segment, task=task)) is not None
    ]
    ranked = sorted(
        minimized_segments,
        key=lambda segment: (
            score_segment_relevance(segment),
            has_register_ownership_markers(segment.text),
            bool(extract_ownership_row_hints(segment.text)),
            -(segment.page or 0),
        ),
        reverse=True,
    )
    structured = document_class in OWNERSHIP_DOCUMENT_CLASSES
    max_segments = STRICT_LLM_MAX_SEGMENTS if structured else max(STRICT_LLM_MAX_SEGMENTS, 6)
    max_chars = STRICT_LLM_MAX_CHARS if structured else max(STRICT_LLM_MAX_CHARS, 9000)

    selected: list = []
    total_chars = 0
    for segment in ranked:
        segment_score = score_segment_relevance(segment)
        if structured and segment_score <= 0:
            continue
        segment_chars = len(segment.text or "")
        if selected and (len(selected) >= max_segments or total_chars + segment_chars > max_chars):
            continue
        selected.append(segment)
        total_chars += segment_chars

    minimized = selected or ranked[:1]
    chars_sent = sum(len(segment.text or "") for segment in minimized)
    if document_class in OWNERSHIP_DOCUMENT_CLASSES and chars_sent < 240 and ranked:
        expanded: list = []
        expanded_chars = 0
        for segment in ranked:
            expanded.append(segment)
            expanded_chars += len(segment.text or "")
            if len(expanded) >= min(3, len(ranked)) or expanded_chars >= min(max_chars, 900):
                break
        if len(expanded) > len(minimized):
            minimized = expanded
            log_event(
                logging.INFO,
                (
                    f"Expanded low-signal minimized payload for class={document_class} "
                    f"(segments_sent={len(minimized)}, chars_sent={sum(len(segment.text or '') for segment in minimized)})"
                ),
                step="privacy_minimization",
                status="fallback",
            )
    pages_in = len({segment.page for segment in segments if segment.page is not None})
    pages_sent = len({segment.page for segment in minimized if segment.page is not None})
    chars_in = sum(len(segment.text or "") for segment in segments)
    chars_sent = sum(len(segment.text or "") for segment in minimized)
    log_event(
        logging.INFO,
        (
            f"Minimized LLM text payload for task={task} class={document_class} "
            f"(segments_in={len(segments)}, segments_sent={len(minimized)}, "
            f"pages_in={pages_in}, pages_sent={pages_sent}, chars_in={chars_in}, chars_sent={chars_sent})"
        ),
        step="privacy_minimization",
        status="ok",
        payload_size=chars_sent,
    )
    return minimized


def prepare_visual_pages_for_llm(
    *,
    visual_pages: list,
    segments: list,
    llm_segments: list,
    document_class: str,
) -> list:
    if not visual_pages:
        return []
    if not _privacy_strict_minimization_enabled():
        return visual_pages

    task = llm_task_for_document_class(document_class)
    eligible_pages = {
        segment.page
        for segment in (llm_segments or segments)
        if segment.page is not None
    }
    allowed: list = []
    for visual_page in visual_pages:
        if eligible_pages and visual_page.page not in eligible_pages:
            continue
        matching_segment = next((segment for segment in segments if segment.page == visual_page.page), None)
        if matching_segment is not None:
            signals = classify_line_signals(matching_segment.text)
            if task != "identity" and "identity" in signals:
                continue
            if task in {"ownership", "subject_address"} and "residency" in signals and not (signals & {"subject", "address"}):
                continue
        allowed.append(visual_page)
    # In strict mode an empty allowlist is a privacy decision, not a reason to
    # restore a raw visual page that routing deliberately excluded.
    selected_pages = allowed
    chart_like = document_class == "organigram_or_structure_chart" or any(
        bool(re.search(r"organigram|group structure|struktur|ownership structure", getattr(segment, "text", ""), re.I))
        for segment in segments
    )
    if chart_like:
        page_scores: dict[int | None, tuple[int, int, int]] = {}
        for visual_page in selected_pages:
            matching_segment = next((segment for segment in segments if segment.page == visual_page.page), None)
            segment_text = matching_segment.text if matching_segment is not None else ""
            ownership_hint_count = len(extract_ownership_row_hints(segment_text))
            percent_count = len(re.findall(r"\d{1,3}(?:[.,]\d+)?\s*%", segment_text))
            signals = classify_line_signals(segment_text)
            page_scores[visual_page.page] = (
                ownership_hint_count * 4 + percent_count * 2 + int("ownership" in signals) * 3,
                percent_count,
                0 if visual_page.page is None else -visual_page.page,
            )
        ranked_source_pages = sorted(
            selected_pages,
            key=lambda visual_page: page_scores.get(visual_page.page, (0, 0, 0)),
            reverse=True,
        )
        # For dense multi-page charts we keep all pages in OCR/text aggregation,
        # but only forward the strongest visual page upstream. This preserves
        # coverage while preventing the async worker from solving the whole
        # organigram multimodally page by page.
        source_pages_for_tiling = ranked_source_pages[:1] if len(ranked_source_pages) > 1 else ranked_source_pages
        tiled_pages: list = []
        for visual_page in source_pages_for_tiling:
            # Dense charts time out most often when each tile still contains too
            # much of the original page. A 3x2 split keeps labels legible while
            # reducing the amount of structure each multimodal call must solve.
            tiled_pages.extend(build_visual_page_tiles(visual_page, rows=3, cols=2, overlap_ratio=0.06))
        if tiled_pages:
            selected_pages = tiled_pages[:max(len(source_pages_for_tiling) * 6, 6)]
            log_event(
                logging.INFO,
                (
                    f"Tiled organigram visual payload into narrower regions "
                    f"(pages_in={len(allowed or visual_pages[:1])}, source_pages_used={len(source_pages_for_tiling)}, tiles_out={len(selected_pages)})"
                ),
                step="privacy_minimization_visual",
                status="fallback",
            )
    log_event(
        logging.INFO,
        (
            f"Minimized visual payload for task={task} class={document_class} "
            f"(pages_in={len(visual_pages)}, pages_sent={len(selected_pages)})"
        ),
        step="privacy_minimization_visual",
        status="ok",
    )
    return selected_pages


def should_deescalate_hybrid_to_text(
    *,
    document_class: str,
    segments: list,
    visual_pages: list,
) -> bool:
    """Prefer text-only extraction when structured text already carries the key evidence."""

    if not segments or not visual_pages:
        return False
    if document_class not in {
        "corporate_register_excerpt",
        "formation_deed",
        "shareholder_list",
        "share_capital_table",
        "partnership_register",
    }:
        return False
    full_text = collect_document_text(segments)
    ownership_segments = [
        segment
        for segment in segments
        if has_register_ownership_markers(segment.text) or bool(extract_ownership_row_hints(segment.text))
    ]
    return (
        len(ownership_segments) >= 1
        and len(segments) <= STRICT_LLM_MAX_SEGMENTS
        and len(full_text) <= STRICT_LLM_MAX_CHARS
    )


def single_call_payload_too_large(input_text: str) -> bool:
    return len(input_text) > min(CHUNK_CHAR_LIMIT, SINGLE_CALL_MAX_RELEVANT_CHARS + 1500)


def compute_overlap(text: str, base_overlap_chars: int) -> int:
    overlap = max(120, min(base_overlap_chars, 180))
    tail = text[-300:]
    if not tail:
        return overlap
    if extract_ownership_row_hints(tail) or len(re.findall(r"\d{1,3}(?:[.,]\d+)?\s*%", tail)) >= 2:
        return min(overlap + 100, 280)
    if not re.search(r"[.!?]\s+[A-Z(\"\[]", tail) or re.search(r"[:;]\s*$", tail):
        return min(overlap + 80, 260)
    if tail.count("|") >= 2 or re.search(r"\n[-*]\s", tail):
        return min(overlap + 60, 240)
    return overlap


def split_text_for_chunking(text: str) -> list[str]:
    """Split on readable boundaries while protecting ownership-heavy blocks."""

    blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not blocks:
        return [text.strip()]
    grouped: list[str] = []
    current_group: list[str] = []
    current_has_ownership = False
    for block in blocks:
        block_has_ownership = bool(extract_ownership_row_hints(block)) or len(
            re.findall(r"\d{1,3}(?:[.,]\d+)?\s*%", block)
        ) >= 2
        if current_group and not (current_has_ownership or block_has_ownership):
            grouped.append("\n\n".join(current_group).strip())
            current_group = [block]
            current_has_ownership = block_has_ownership
            continue
        if current_group and current_has_ownership and len("\n\n".join(current_group + [block])) > 2200:
            grouped.append("\n\n".join(current_group).strip())
            current_group = [block]
            current_has_ownership = block_has_ownership
            continue
        current_group.append(block)
        current_has_ownership = current_has_ownership or block_has_ownership

    if current_group:
        grouped.append("\n\n".join(current_group).strip())
    return grouped


def dedupe_chunks(chunks: list) -> list:
    seen: set[str] = set()
    deduped: list = []
    for chunk in chunks:
        normalized = normalize_whitespace(chunk.text).lower()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        deduped.append(chunk)
    if len(deduped) != len(chunks):
        log_event(
            logging.INFO,
            f"Suppressed {len(chunks) - len(deduped)} duplicate chunks",
            step="chunk_dedupe",
            status="ok",
        )
    return deduped


def adaptive_chunk_segments(
    segments: list,
    *,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
) -> list:
    """Create chunks that balance coherence, provenance, and token efficiency."""

    total_chars = sum(len(segment.text or "") for segment in segments)
    if (
        segments
        and total_chars <= int(target_chars * 1.2)
        and any(has_register_ownership_markers(segment.text) or extract_ownership_row_hints(segment.text) for segment in segments)
    ):
        chunk_text = "\n\n".join(build_segment_block(segment) for segment in segments if segment.text.strip()).strip()
        if chunk_text:
            chunk = DocumentChunk(
                source_file=segments[0].source_file,
                page=segments[0].page,
                text=chunk_text,
                source_document_id=segments[0].source_document_id,
                extraction_method=segments[0].extraction_method,
            )
            log_event(logging.INFO, "Created 1 ownership-preserving chunk", step="chunk_text", status="ok")
            return [chunk]

    chunks: list = []
    current_parts: list[str] = []
    current_len = 0
    current_source: str | None = None
    current_page: int | None = None

    def flush() -> None:
        nonlocal current_parts, current_len, current_source, current_page
        if not current_parts:
            return
        chunk_text = "\n\n".join(part for part in current_parts if part.strip()).strip()
        if not chunk_text:
            current_parts = []
            current_len = 0
            return
        chunks.append(
            DocumentChunk(
                source_file=current_source,
                page=current_page,
                text=chunk_text,
                source_document_id=segments[0].source_document_id if segments else None,
                extraction_method=segments[0].extraction_method if segments else None,
            )
        )
        overlap_len = compute_overlap(chunk_text, overlap_chars)
        overlap_text = chunk_text[-overlap_len:].strip() if overlap_len > 0 else ""
        current_parts = [overlap_text] if overlap_text else []
        current_len = len(overlap_text)
        current_source = None
        current_page = None

    for segment in segments:
        blocks = split_text_for_chunking(segment.text)
        for block in blocks:
            if not block:
                continue
            block_text = build_segment_block(
                DocumentSegment(
                    source_file=segment.source_file,
                    page=segment.page,
                    text=block,
                    source_document_id=segment.source_document_id,
                    extraction_method=segment.extraction_method,
                )
            )
            block_len = len(block_text)
            if current_parts and current_len + block_len > max_chars:
                flush()
            current_parts.append(block_text)
            current_len += block_len
            current_source = current_source or segment.source_file
            current_page = current_page if current_page is not None else segment.page
            if current_len >= target_chars:
                flush()
    flush()
    return dedupe_chunks(chunks)


def parse_register_legend_relationships(segments: list, subject_entity) -> list:
    if subject_entity is None:
        return []
    relationships: list = []
    label_map = {
        "general partner": "general_partner_of",
        "komplementär": "general_partner_of",
        "komplementaer": "general_partner_of",
        "limited partner": "limited_partner_of",
        "kommanditist": "limited_partner_of",
        "managing director": "managing_director_of",
        "geschäftsführer": "managing_director_of",
    }
    for segment in segments:
        compact = normalize_whitespace(segment.text).lower()
        for label, relationship_type in label_map.items():
            if label in compact:
                relationships.append(
                    build_parser_relationship(
                        from_name=label,
                        to_name=subject_entity.name,
                        relationship_type=relationship_type,
                        evidence_text=segment.text,
                        source_file=segment.source_file,
                        page=segment.page,
                        confidence="low",
                    )
                )
    return relationships


def build_deterministic_document_facts(plan) -> tuple[object | None, bool, list[str]]:
    """Extract parser-first facts for structured register-style documents."""

    if not plan.segments:
        return None, False, []

    parser_first_classes = {
        "corporate_register_excerpt",
        "formation_deed",
        "shareholder_list",
        "share_capital_table",
        "partnership_register",
        "identity_document",
    }
    if plan.document_class not in parser_first_classes:
        return None, False, []

    if plan.document_class == "identity_document":
        identity_entities = parse_identity_document_entities(plan.segments)
        if not identity_entities:
            return None, False, ["parser_identity: no deterministic holder/document facts recovered"]
        deduped_entities = merge_entities(deduplicate_entities(identity_entities))
        return (
            ChunkExtractionResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in deduped_entities],
                    "relationships": [],
                    "ambiguities": [],
                }
            ),
            True,
            [],
        )

    entities: list = []
    relationships: list = []
    ambiguities: list[str] = []
    subject_entity = parse_register_subject_entity(plan.segments)
    if subject_entity is not None:
        entities.append(subject_entity)
    else:
        ambiguities.append("parser_register: subject entity could not be resolved deterministically")

    if subject_entity is not None:
        subject_document_id = getattr(subject_entity, "source_document_id", None)
        if subject_document_id:
            subject_segments = [
                segment
                for segment in plan.segments
                if getattr(segment, "source_document_id", None) == subject_document_id
            ]
        elif subject_entity.source_file:
            subject_segments = [
                segment for segment in plan.segments if segment.source_file == subject_entity.source_file
            ]
        else:
            subject_segments = list(plan.segments)
        subject_segments = subject_segments or list(plan.segments)

        seat_details = parse_registered_seat(
            subject_segments,
            subject_name=subject_entity.name,
        )
        status_events = parse_company_status_details(
            subject_segments,
            subject_name=subject_entity.name,
        )
        if seat_details or status_events:
            subject_payload = subject_entity.model_dump()
            evidence_references = list(subject_payload.get("evidence_references") or [])
            if seat_details:
                subject_payload["registered_seat"] = seat_details["seat"]
                evidence_references.append(
                    {
                        "source_document_id": seat_details["source_document_id"],
                        "source_file": seat_details["source_file"],
                        "page": seat_details["page"],
                        "evidence_text": seat_details["evidence_text"],
                        "extraction_method": "deterministic_parser",
                        "provenance_type": "registered_seat_section",
                    }
                )
            if status_events:
                status_priority = (
                    "bankruptcy",
                    "restructuring_without_self_administration",
                    "dissolved",
                )
                observed_statuses = sorted(
                    {event["status"] for event in status_events if event.get("status")}
                )
                subject_payload["status"] = next(
                    (
                        status
                        for status in status_priority
                        if any(event["status"] == status for event in status_events)
                    ),
                    status_events[0]["status"],
                )
                subject_payload["status_details"] = {
                    "events": status_events,
                    "observed_statuses": observed_statuses,
                    "status_conflict": False,
                    "status_resolution": (
                        "explicit_precedence"
                        if len(observed_statuses) > 1
                        else "single_explicit_status"
                    ),
                }
                evidence_references.extend(
                    {
                        "source_document_id": event["source_document_id"],
                        "source_file": event["source_file"],
                        "page": event["page"],
                        "evidence_text": event["evidence_text"],
                        "extraction_method": "deterministic_parser",
                        "provenance_type": "company_status_statement",
                    }
                    for event in status_events
                )
            subject_payload["evidence_references"] = evidence_references
            subject_entity = Entity.model_validate(subject_payload)
            entities[0] = subject_entity

        if seat_details:
            seat_entity = build_parser_entity(
                name=seat_details["seat"],
                evidence_text=seat_details["evidence_text"],
                source_file=seat_details["source_file"],
                source_document_id=seat_details["source_document_id"],
                page=seat_details["page"],
                entity_type="address",
                address=seat_details["seat"],
                jurisdiction=subject_entity.jurisdiction,
                confidence=seat_details["confidence"],
            )
            entities.append(seat_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=subject_entity.name,
                    to_name=seat_entity.name,
                    relationship_type="registered_seat",
                    evidence_text=seat_details["evidence_text"],
                    source_file=seat_details["source_file"],
                    source_document_id=seat_details["source_document_id"],
                    page=seat_details["page"],
                    confidence=seat_details["confidence"],
                )
            )

        address, address_evidence, address_page = parse_register_address(subject_segments)
        if address and address_evidence:
            address_segment = next(
                (segment for segment in subject_segments if segment.page == address_page),
                subject_segments[0] if subject_segments else None,
            )
            address_document_id = getattr(address_segment, "source_document_id", None)
            address_source_file = getattr(address_segment, "source_file", None) or subject_entity.source_file
            subject_payload = subject_entity.model_dump()
            subject_payload["address"] = address
            subject_payload["registered_address"] = address
            subject_payload["evidence_text"] = choose_preferred_value(subject_payload.get("evidence_text"), address_evidence)
            subject_payload["evidence_references"] = [
                *(subject_payload.get("evidence_references") or []),
                {
                    "source_document_id": address_document_id,
                    "source_file": address_source_file,
                    "page": address_page,
                    "evidence_text": address_evidence[:800],
                    "extraction_method": "deterministic_parser",
                    "provenance_type": "registered_address_section",
                },
            ]
            subject_entity = Entity.model_validate(subject_payload)
            entities[0] = subject_entity
            address_entity = build_parser_entity(
                name=address,
                evidence_text=address_evidence,
                source_file=address_source_file,
                source_document_id=address_document_id,
                page=address_page,
                entity_type="address",
                address=address,
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(address_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=subject_entity.name,
                    to_name=address_entity.name,
                    relationship_type="registered_at",
                    evidence_text=address_evidence,
                    source_file=address_source_file,
                    source_document_id=address_document_id,
                    page=address_page,
                )
            )

        is_liechtenstein_subject = (subject_entity.jurisdiction or "").casefold() in {"li", "liechtenstein"}
        if is_liechtenstein_subject:
            role_assignments = [
                {
                    "name": assignment.name,
                    "entity_type": assignment.entity_type,
                    "relationship_type": assignment.relationship_type,
                    "evidence_text": assignment.evidence_text,
                    "source_file": assignment.source_file,
                    "source_document_id": assignment.source_document_id,
                    "page": assignment.page,
                    "confidence": assignment.confidence,
                }
                for assignment in parse_liechtenstein_role_assignments(subject_segments)
            ]
        else:
            role_assignments = [
                {
                    **assignment,
                    "entity_type": (
                        infer_entity_type_from_name(assignment["name"])
                        if assignment["role"] == "auditor"
                        else "person"
                    ),
                    "relationship_type": REGISTER_ROLE_RELATIONSHIP_TYPES[assignment["role"]],
                }
                for assignment in parse_register_role_assignments(subject_segments)
            ]

        for assignment in role_assignments:
            role_entity = build_parser_entity(
                name=assignment["name"],
                evidence_text=assignment["evidence_text"],
                source_file=assignment["source_file"],
                source_document_id=assignment["source_document_id"],
                page=assignment["page"],
                entity_type=assignment["entity_type"],
                jurisdiction=subject_entity.jurisdiction,
                confidence=assignment["confidence"],
            )
            entities.append(role_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=role_entity.name,
                    to_name=subject_entity.name,
                    relationship_type=assignment["relationship_type"],
                    evidence_text=assignment["evidence_text"],
                    source_file=assignment["source_file"],
                    source_document_id=assignment["source_document_id"],
                    page=assignment["page"],
                    confidence=assignment["confidence"],
                )
            )

    special_ownerships = []
    liechtenstein_ownership_ambiguities: list[str] = []
    if subject_entity is not None:
        liechtenstein_ownerships = parse_liechtenstein_ownerships(
            subject_segments,
            ambiguities=liechtenstein_ownership_ambiguities,
        )
        ambiguities.extend(liechtenstein_ownership_ambiguities)
        formation_ownerships = (
            parse_formation_deed_ownerships(
                subject_segments,
                subject_name=subject_entity.name,
            )
            if plan.document_class == "formation_deed"
            else []
        )
        special_ownerships = [
            *formation_ownerships,
            *liechtenstein_ownerships,
        ]
    if special_ownerships:
        # These facts already passed their document-specific section and
        # capital reconciliation checks. Prefer them over the broad fallback
        # parser so the same economic holding cannot surface twice.
        contributions = [
            {
                "name": assignment.name,
                "amount": float(assignment.amount) if assignment.amount is not None else None,
                "paid_amount": (
                    float(assignment.paid_amount)
                    if assignment.paid_amount is not None
                    else None
                ),
                "currency": assignment.currency,
                "ownership_percent": (
                    float(assignment.ownership_percent)
                    if assignment.ownership_percent is not None
                    else None
                ),
                "evidence_text": assignment.evidence_text,
                "source_file": assignment.source_file,
                "source_document_id": assignment.source_document_id,
                "page": assignment.page,
                "confidence": assignment.confidence,
                "provenance_type": assignment.provenance_type,
            }
            for assignment in special_ownerships
        ]
    elif plan.document_class == "formation_deed":
        # A formation deed needs a bounded operative ownership clause. The
        # generic proximity parser can otherwise bind an unrelated actor to a
        # later capital sentence and incorrectly suppress candidate recovery.
        contributions = []
    elif not liechtenstein_ownership_ambiguities:
        contributions = extract_shareholder_contributions(plan.segments)
    else:
        # A recognized but inconsistent LI table must not fall through to the
        # generic positional parser, which could swap paid and total capital.
        contributions = []
    if subject_entity is not None and contributions and plan.document_class != "partnership_register":
        for contribution in contributions:
            owner_name = normalize_whitespace(contribution.get("name") or "")
            if not owner_name:
                continue
            contribution_source_file = contribution.get("source_file") or subject_entity.source_file
            contribution_page = contribution.get("page")
            contribution_segment = next(
                (
                    segment
                    for segment in subject_segments
                    if segment.source_file == contribution_source_file and segment.page == contribution_page
                ),
                subject_segments[0] if subject_segments else None,
            )
            contribution_document_id = contribution.get("source_document_id") or getattr(
                contribution_segment,
                "source_document_id",
                None,
            )
            contribution_method = (
                contribution.get("extraction_method")
                or getattr(contribution_segment, "extraction_method", None)
                or "deterministic_parser"
            )
            contribution_confidence = contribution.get("confidence") or (
                "medium"
                if contribution.get("source_kind") in {"ocr_grid_candidate", "fallback_candidate_selection"}
                else "high"
            )
            owner_entity = build_parser_entity(
                name=owner_name,
                evidence_text=contribution.get("evidence_text") or owner_name,
                source_file=contribution_source_file,
                source_document_id=contribution_document_id,
                page=contribution_page,
                entity_type=infer_entity_type_from_name(owner_name),
                registration_number=contribution.get("registration_number"),
                jurisdiction=subject_entity.jurisdiction,
                confidence=contribution_confidence,
                extraction_method=contribution_method,
            )
            entities.append(owner_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=owner_entity.name,
                    to_name=subject_entity.name,
                    relationship_type="shareholder_of",
                    evidence_text=contribution.get("evidence_text") or owner_name,
                    source_file=contribution_source_file,
                    source_document_id=contribution_document_id,
                    page=contribution_page,
                    ownership_percent=normalize_ownership_percent(contribution.get("ownership_percent")),
                    amount=contribution.get("amount"),
                    paid_amount=contribution.get("paid_amount"),
                    currency=contribution.get("currency"),
                    amount_kind="subscribed_capital" if contribution.get("amount") is not None else None,
                    confidence=contribution_confidence,
                    extraction_method=contribution_method,
                    provenance_type=contribution.get("provenance_type") or "deterministic_parser",
                )
            )

    if plan.document_class == "partnership_register" and subject_entity is not None:
        partnership_relationships, partnership_notes = extract_partnership_role_relationships(plan.segments, entities, relationships)
        registry_entries = parse_austrian_person_registry_entries(subject_segments)
        known_entity_names = {normalize_whitespace(entity.name).casefold() for entity in entities}
        for relationship in partnership_relationships:
            normalized_source_name = normalize_whitespace(relationship.from_entity_name).casefold()
            registration_number = (
                find_matching_austrian_person_registry_number(
                    relationship.from_entity_name,
                    source_document_id=relationship.source_document_id,
                    source_file=relationship.source_file,
                    registry_entries=registry_entries,
                )
                if relationship.relationship_type == "general_partner_of"
                else None
            )
            if normalized_source_name in known_entity_names:
                # A role actor can already have been materialized by another
                # deterministic section. Enrich only a missing identifier;
                # never overwrite a separately sourced registration number.
                if registration_number is not None:
                    for index, entity in enumerate(entities):
                        if (
                            normalize_whitespace(entity.name).casefold()
                            == normalized_source_name
                            and entity.registration_number is None
                        ):
                            entities[index] = entity.model_copy(
                                update={"registration_number": registration_number}
                            )
                continue
            entities.append(
                build_parser_entity(
                    name=relationship.from_entity_name,
                    evidence_text=relationship.evidence_text,
                    source_file=relationship.source_file,
                    source_document_id=relationship.source_document_id,
                    page=relationship.page,
                    entity_type=infer_entity_type_from_name(relationship.from_entity_name),
                    registration_number=registration_number,
                    jurisdiction=subject_entity.jurisdiction,
                    confidence=relationship.confidence,
                    extraction_method=relationship.extraction_method,
                )
            )
            known_entity_names.add(normalized_source_name)
        relationships.extend(partnership_relationships)
        ambiguities.extend(f"parser_partnership: {note}" for note in partnership_notes)

    if plan.document_class == "organigram_or_structure_chart" and subject_entity is not None:
        relationships.extend(parse_register_legend_relationships(plan.segments, subject_entity))

    has_subject = subject_entity is not None
    has_structured_relationships = any(
        relationship.relationship_type
        in {
            "shareholder_of",
            "managing_director_of",
            "insolvency_administrator_of",
            "deputy_insolvency_administrator_of",
            "auditor_of",
            "authorized_representative_of",
            "general_partner_of",
            "limited_partner_of",
            "registered_at",
            "registered_seat",
        }
        for relationship in relationships
    )
    has_formation_ownership = any(
        relationship.relationship_type in {"owns", "shareholder_of"}
        for relationship in relationships
    )
    if plan.document_class == "formation_deed":
        # A seat or registration edge establishes the deed's subject but not
        # its ownership state. Keep candidate extraction enabled unless the
        # deterministic deed parser recovered at least one explicit holder.
        sufficient = has_subject and has_formation_ownership
    else:
        sufficient = has_subject and has_structured_relationships
    if has_subject and plan.document_class == "formation_deed" and not has_formation_ownership:
        ambiguities.append(
            "parser_formation: subject entity found but no explicit ownership extracted"
        )
    elif has_subject and not has_structured_relationships:
        ambiguities.append("parser_register: subject entity found but no high-confidence structured relationships extracted")

    deduped_entities = merge_entities(deduplicate_entities(entities)) if entities else []
    deduped_relationships = merge_relationships(deduplicate_relationships(relationships)) if relationships else []
    return (
        ChunkExtractionResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in deduped_entities],
                "relationships": [relationship.model_dump(mode="json") for relationship in deduped_relationships],
                "ambiguities": sorted(set(ambiguities)),
            }
        ),
        sufficient,
        sorted(set(ambiguities)),
    )
