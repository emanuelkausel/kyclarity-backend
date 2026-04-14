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

from config.runtime import (
    CHUNK_CHAR_LIMIT,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    COMPLEXITY_THRESHOLD,
    OCR_NOISE_THRESHOLD,
    OPENAI_INCLUDE_SOURCE_METADATA,
    PRIVACY_STRICT_MINIMIZATION,
    ProcessingStrategyMetrics,
    SINGLE_CALL_MAX_PAGES,
    SINGLE_CALL_MAX_RELEVANT_CHARS,
    SINGLE_CALL_MAX_SEGMENTS,
    STRICT_LLM_MAX_CHARS,
    STRICT_LLM_MAX_SEGMENTS,
    DocumentChunk,
    DocumentSegment,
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
from services.ingestion_service import collect_document_text
from services.parser_service import (
    build_parser_entity,
    build_parser_relationship,
    extract_ownership_row_hints,
    extract_shareholder_contributions,
    has_register_ownership_markers,
    infer_entity_type_from_name,
    normalize_ownership_percent,
    parse_identity_document_entities,
    parse_management_names,
    parse_register_address,
    parse_register_subject_entity,
)
from services.relationship_service import extract_partnership_role_relationships
from schemas import ChunkExtractionResult, Entity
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
    marker_parts = []
    if OPENAI_INCLUDE_SOURCE_METADATA and segment.source_file:
        marker_parts.append(f"source_file={segment.source_file}")
    marker_parts.append(f"page={segment.page}" if segment.page is not None else "page=null")
    return f"[{' '.join(marker_parts)}]\n{segment.text.strip()}"


def build_single_call_input(segments: list) -> str:
    pages = sorted({segment.page for segment in segments if segment.page is not None})
    page_span = f"{pages[0]}-{pages[-1]}" if pages else "null"
    combined_blocks = "\n\n".join(build_segment_block(segment) for segment in segments if segment.text.strip())
    metadata_lines = [
        "Document file metadata:",
        f"- page_span: {page_span}",
        f"- segment_count: {len(segments)}",
    ]
    if OPENAI_INCLUDE_SOURCE_METADATA:
        source_files = sorted({segment.source_file for segment in segments if segment.source_file})
        metadata_lines.insert(1, f"- source_files: {', '.join(source_files) if source_files else 'null'}")
    return privacy_transform_text_for_upstream(
        "\n".join(metadata_lines) + "\n\nDocument content:\n" + combined_blocks
    )


def prepare_segments_for_llm(
    segments: list,
    *,
    document_class: str,
) -> list:
    """Define the privacy boundary for text forwarded to the LLM."""

    if not segments:
        return []
    if not PRIVACY_STRICT_MINIMIZATION:
        return segments

    structured_classes = {
        "corporate_register_excerpt",
        "shareholder_list",
        "share_capital_table",
        "partnership_register",
        "foundation_or_trust_document",
    }
    ranked = sorted(
        segments,
        key=lambda segment: (
            score_segment_relevance(segment),
            has_register_ownership_markers(segment.text),
            bool(extract_ownership_row_hints(segment.text)),
            -(segment.page or 0),
        ),
        reverse=True,
    )
    max_segments = STRICT_LLM_MAX_SEGMENTS if document_class in structured_classes else max(STRICT_LLM_MAX_SEGMENTS, 6)
    max_chars = STRICT_LLM_MAX_CHARS if document_class in structured_classes else max(STRICT_LLM_MAX_CHARS, 9000)

    selected: list = []
    total_chars = 0
    for segment in ranked:
        segment_score = score_segment_relevance(segment)
        if document_class in structured_classes and segment_score <= 0:
            continue
        segment_chars = len(segment.text or "")
        if selected and (len(selected) >= max_segments or total_chars + segment_chars > max_chars):
            continue
        selected.append(segment)
        total_chars += segment_chars

    return selected or segments[:1]


def should_deescalate_hybrid_to_text(
    *,
    document_class: str,
    segments: list,
    visual_pages: list,
) -> bool:
    """Prefer text-only extraction when structured text already carries the key evidence."""

    if not segments or not visual_pages:
        return False
    if document_class not in {"corporate_register_excerpt", "shareholder_list", "share_capital_table", "partnership_register"}:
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
        chunks.append(DocumentChunk(source_file=current_source, page=current_page, text=chunk_text))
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
                DocumentSegment(source_file=segment.source_file, page=segment.page, text=block)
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
        address, address_evidence, address_page = parse_register_address(plan.segments)
        if address and address_evidence:
            subject_payload = subject_entity.model_dump()
            subject_payload["address"] = address
            subject_payload["evidence_text"] = choose_preferred_value(subject_payload.get("evidence_text"), address_evidence)
            subject_entity = Entity.model_validate(subject_payload)
            entities[0] = subject_entity
            address_entity = build_parser_entity(
                name=address,
                evidence_text=address_evidence,
                source_file=subject_entity.source_file,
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
                    source_file=subject_entity.source_file,
                    page=address_page,
                )
            )

        for manager_name, evidence_text, page in parse_management_names(plan.segments):
            manager_entity = build_parser_entity(
                name=manager_name,
                evidence_text=evidence_text,
                source_file=subject_entity.source_file,
                page=page,
                entity_type="person",
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(manager_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=manager_entity.name,
                    to_name=subject_entity.name,
                    relationship_type="managing_director_of",
                    evidence_text=evidence_text,
                    source_file=subject_entity.source_file,
                    page=page,
                )
            )

    contributions = extract_shareholder_contributions(plan.segments)
    if subject_entity is not None and contributions and plan.document_class != "partnership_register":
        for contribution in contributions:
            owner_name = normalize_whitespace(contribution.get("name") or "")
            if not owner_name:
                continue
            owner_entity = build_parser_entity(
                name=owner_name,
                evidence_text=contribution.get("evidence_text") or owner_name,
                source_file=subject_entity.source_file,
                page=contribution.get("page"),
                entity_type=infer_entity_type_from_name(owner_name),
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(owner_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=owner_entity.name,
                    to_name=subject_entity.name,
                    relationship_type="shareholder_of",
                    evidence_text=contribution.get("evidence_text") or owner_name,
                    source_file=subject_entity.source_file,
                    page=contribution.get("page"),
                    ownership_percent=normalize_ownership_percent(contribution.get("ownership_percent")),
                )
            )

    if plan.document_class == "partnership_register" and subject_entity is not None:
        partnership_relationships, partnership_notes = extract_partnership_role_relationships(plan.segments, entities, relationships)
        relationships.extend(partnership_relationships)
        ambiguities.extend(f"parser_partnership: {note}" for note in partnership_notes)

    if plan.document_class == "organigram_or_structure_chart" and subject_entity is not None:
        relationships.extend(parse_register_legend_relationships(plan.segments, subject_entity))

    has_subject = subject_entity is not None
    has_structured_relationships = any(
        relationship.relationship_type in {"shareholder_of", "managing_director_of", "general_partner_of", "limited_partner_of", "registered_at"}
        for relationship in relationships
    )
    sufficient = has_subject and has_structured_relationships
    if has_subject and not has_structured_relationships:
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
