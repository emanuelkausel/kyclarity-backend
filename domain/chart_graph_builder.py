"""Deterministic chart candidate extraction and cross-page graph assembly."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from config.jurisdictions import detect_legal_form
from config.runtime import DocumentSegment
from domain.chart_candidates import (
    ChartEdgeCandidate,
    ChartEntityCandidate,
    ChartPageCandidates,
    ChartPercentageCandidate,
    ChartRegionRef,
    ChartRoleCandidate,
)
from domain.chart_resolution import merge_chart_entities, normalize_chart_snippet, resolve_chart_entity_name
from domain.normalization import canonicalize_name, normalize_whitespace
from schemas import ChunkExtractionResult, Entity, Relationship
from services.parser_service import build_parser_entity, build_parser_relationship, infer_entity_type_from_name, normalize_ownership_percent

COMPANY_LINE_PATTERN = re.compile(
    r"\b(?:gmbh(?:\s*&\s*co\s*kg)?|ag|kg|og|ohg|s\.?\s*a\.?\s*r\.?\s*l\.?|sarl|scsp|privatstiftung|stiftung)\b",
    re.I,
)
PERSON_HINT_PATTERN = re.compile(r"\b(?:gf|geschäftsführer|geschaeftsfuehrer|director|g[eé]rant)\b", re.I)
PERCENT_PATTERN = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*%")
PERSON_NAME_PATTERN = re.compile(r"\b([A-ZÄÖÜ][a-zäöüß.-]+(?:\s+[A-ZÄÖÜ][a-zäöüß.-]+){1,3})\b")
OWNER_TARGET_PATTERN = re.compile(
    r"(?P<left>[A-ZÄÖÜ0-9][^%|]{2,120}?)\s+(?P<percent>\d{1,3}(?:[.,]\d+)?)\s*%\s+(?P<right>[A-ZÄÖÜ0-9][^|]{2,140})",
    re.I,
)
SPLIT_OWNERSHIP_PATTERN = re.compile(
    r"(?P<p1>\d{1,3}(?:[.,]\d+)?)\s*%\s+(?P<owner1>[A-ZÄÖÜ0-9][^/]{1,120})\s*/\s*(?P<p2>\d{1,3}(?:[.,]\d+)?)\s*%\s+(?P<owner2>.+)",
    re.I,
)
CHART_NOISE_PATTERN = re.compile(
    r"\b(?:fn|firmenbuch|hrb|hra|uid|stnr|rcs|handelsregister|projekt|partner|weitere|gr[üu]ndung|"
    r"rathausstr|straße|str\.|platz|gebäude)\b",
    re.I,
)


def _is_chart_mixed_ocr_block(value: str) -> bool:
    """Reject dense OCR blends before they become entities or role endpoints.

    Real chart nodes are usually short names. When a line mixes legal forms with
    addresses, registry references, percentages, or role labels, materializing
    it as an entity causes target-resolution drift and bogus role edges.
    """

    normalized = normalize_whitespace(value)
    if not normalized:
        return True
    if len(normalized) > 120:
        return True
    if normalized.count("|") >= 2:
        return True
    if "%" in normalized:
        return True
    if PERSON_HINT_PATTERN.search(normalized):
        return True
    return bool(CHART_NOISE_PATTERN.search(normalized))


def _looks_like_chart_entity_name(value: str, entity_type: str | None = None) -> bool:
    """Keep chart entity materialization conservative under OCR noise."""

    normalized = normalize_whitespace(value)
    if not normalized:
        return False
    inferred_type = entity_type or infer_entity_type_from_name(normalized)
    if inferred_type not in {"company", "foundation", "trust"}:
        return False
    if not COMPANY_LINE_PATTERN.search(normalized):
        return False
    return not _is_chart_mixed_ocr_block(normalized)


def _looks_like_person_name(value: str) -> bool:
    """Role extraction only accepts plain personal names, never company blobs."""

    normalized = normalize_whitespace(value)
    if len(normalized.split()) < 2:
        return False
    if COMPANY_LINE_PATTERN.search(normalized):
        return False
    if any(char.isdigit() for char in normalized):
        return False
    if any(token in normalized.lower() for token in {"partner", "projekt", "rathausstr", "straße", "str."}):
        return False
    return True


@dataclass
class ChartAssemblyResult:
    chunk_result: ChunkExtractionResult
    microcase_segments: list[DocumentSegment]
    microcase_regions: list[ChartRegionRef]
    observability: dict[str, int]


def _snippet(lines: list[str], page: int | None, line_index: int, radius: int = 1) -> ChartRegionRef:
    start = max(0, line_index - radius)
    end = min(len(lines), line_index + radius + 1)
    return ChartRegionRef(
        page=page,
        line_start=start,
        line_end=end - 1,
        snippet=normalize_chart_snippet("\n".join(lines[start:end])),
    )


def extract_page_chart_candidates(segments: list[DocumentSegment]) -> list[ChartPageCandidates]:
    """Extract page-local chart candidates without any multimodal model call."""

    grouped: dict[int | None, list[str]] = defaultdict(list)
    for segment in segments:
        grouped[segment.page].extend(line for line in segment.text.splitlines() if normalize_whitespace(line))

    pages: list[ChartPageCandidates] = []
    for page, raw_lines in sorted(grouped.items(), key=lambda item: (item[0] is None, item[0] or 0)):
        lines = [normalize_whitespace(line) for line in raw_lines if normalize_whitespace(line)]
        page_candidates = ChartPageCandidates(page=page)
        seen_entities: set[tuple[str, str]] = set()
        recent_company_lines: list[str] = []
        for index, line in enumerate(lines):
            region = _snippet(lines, page, index)
            if COMPANY_LINE_PATTERN.search(line):
                entity_type = infer_entity_type_from_name(line)
                if _looks_like_chart_entity_name(line, entity_type):
                    key = (entity_type, canonicalize_name(line))
                    if key not in seen_entities:
                        seen_entities.add(key)
                        page_candidates.entities.append(
                            ChartEntityCandidate(
                                name=line,
                                entity_type=entity_type,
                                page=page,
                                confidence="high",
                                provenance_type="source",
                                region=region,
                            )
                        )
                    recent_company_lines.append(line)
                    recent_company_lines = recent_company_lines[-3:]
                else:
                    page_candidates.weak_evidence_flags.append(region.snippet)
            elif PERSON_HINT_PATTERN.search(line):
                person_matches = [
                    normalize_whitespace(match)
                    for match in PERSON_NAME_PATTERN.findall(line)
                    if _looks_like_person_name(match)
                ]
                target_name = recent_company_lines[-1] if recent_company_lines else None
                if person_matches and target_name and _looks_like_chart_entity_name(target_name):
                    for person_name in person_matches:
                        page_candidates.roles.append(
                            ChartRoleCandidate(
                                person_name=person_name,
                                target_name=target_name,
                                relationship_type="managing_director_of",
                                page=page,
                                confidence="medium",
                                provenance_type="deterministic_inference",
                                region=region,
                            )
                        )
                else:
                    page_candidates.weak_evidence_flags.append(f"chart:role_line:{region.snippet}")

            split_match = SPLIT_OWNERSHIP_PATTERN.search(line)
            if split_match and recent_company_lines:
                target_name = recent_company_lines[-1]
                for owner_group, percent_group in (("owner1", "p1"), ("owner2", "p2")):
                    owner_name = normalize_whitespace(split_match.group(owner_group))
                    percent = normalize_ownership_percent(split_match.group(percent_group))
                    if owner_name and percent is not None:
                        page_candidates.edges.append(
                            ChartEdgeCandidate(
                                from_name=owner_name,
                                to_name=target_name,
                                relationship_type="owns",
                                ownership_percent=percent,
                                ownership_basis="unknown",
                                page=page,
                                confidence="medium",
                                provenance_type="source",
                                direction_resolved=False,
                                region=region,
                            )
                        )
                page_candidates.unresolved_directions.append(region.snippet)
                page_candidates.microcase_regions.append(region)
                continue

            owner_target_match = OWNER_TARGET_PATTERN.search(line)
            if owner_target_match:
                left_name = normalize_whitespace(owner_target_match.group("left"))
                right_name = normalize_whitespace(owner_target_match.group("right"))
                percent = normalize_ownership_percent(owner_target_match.group("percent"))
                if COMPANY_LINE_PATTERN.search(left_name) and COMPANY_LINE_PATTERN.search(right_name) and percent is not None:
                    page_candidates.ambiguous_edges.append(region.snippet)
                    page_candidates.unresolved_directions.append(region.snippet)
                    page_candidates.unresolved_percentages.append(region.snippet)
                    page_candidates.microcase_regions.append(region)
                    continue

            if PERCENT_PATTERN.search(line):
                percent_match = PERCENT_PATTERN.search(line)
                percent = normalize_ownership_percent(percent_match.group(1)) if percent_match else None
                page_candidates.percentages.append(
                    ChartPercentageCandidate(
                        value=percent,
                        page=page,
                        confidence="medium" if percent is not None else "low",
                        provenance_type="source",
                        region=region,
                    )
                )
                page_candidates.unresolved_percentages.append(region.snippet)
                page_candidates.microcase_regions.append(region)
        pages.append(page_candidates)
    return pages


def build_chart_candidate_graph(page_candidates: list[ChartPageCandidates], source_file: str | None = None) -> ChartAssemblyResult:
    """Assemble a conservative cross-page chart graph from local candidates."""

    entity_payloads: list[Entity] = []
    all_ambiguities: list[str] = []
    ambiguous_entities: list[str] = []
    ambiguous_edges: list[str] = []
    unresolved_percentages: list[str] = []
    unresolved_directions: list[str] = []
    unsupported_regions: list[str] = []
    weak_evidence_flags: list[str] = []
    raw_edges: list[ChartEdgeCandidate] = []
    raw_roles: list[ChartRoleCandidate] = []
    microcase_segments: list[DocumentSegment] = []
    selected_microcase_regions: list[ChartRegionRef] = []
    seen_microcases: set[str] = set()

    for page in page_candidates:
        for entity in page.entities:
            parser_entity = build_parser_entity(
                name=entity.name,
                evidence_text=entity.region.snippet or entity.name,
                source_file=source_file,
                page=entity.page,
                entity_type=entity.entity_type,
            )
            entity_payloads.append(parser_entity.model_copy(update={"confidence": entity.confidence}))
        raw_edges.extend(page.edges)
        raw_roles.extend(page.roles)
        ambiguous_entities.extend(page.ambiguous_entities)
        ambiguous_edges.extend(page.ambiguous_edges)
        unresolved_percentages.extend(page.unresolved_percentages)
        unresolved_directions.extend(page.unresolved_directions)
        unsupported_regions.extend(page.unsupported_regions)
        weak_evidence_flags.extend(page.weak_evidence_flags)
        for region in page.microcase_regions:
            digest = f"{region.page}:{region.line_start}:{region.line_end}:{region.snippet}"
            if digest in seen_microcases or not region.snippet:
                continue
            seen_microcases.add(digest)
            microcase_segments.append(
                DocumentSegment(
                    source_file=source_file,
                    page=region.page,
                    text=region.snippet,
                )
            )
            selected_microcase_regions.append(region)

    merged_entities = merge_chart_entities(entity_payloads) if entity_payloads else []
    relationships: list[Relationship] = []
    edge_notes: list[str] = []
    for edge in raw_edges:
        from_resolution = resolve_chart_entity_name(edge.from_name or "", merged_entities)
        to_resolution = resolve_chart_entity_name(edge.to_name or "", merged_entities)
        if from_resolution.resolved_name is None or to_resolution.resolved_name is None:
            ambiguous_edges.append(edge.region.snippet)
            continue
        if canonicalize_name(from_resolution.resolved_name) == canonicalize_name(to_resolution.resolved_name):
            weak_evidence_flags.append(edge.region.snippet)
            continue
        relationships.append(
            build_parser_relationship(
                from_name=from_resolution.resolved_name,
                to_name=to_resolution.resolved_name,
                relationship_type=edge.relationship_type,
                evidence_text=edge.region.snippet,
                source_file=source_file,
                page=edge.page,
                ownership_percent=edge.ownership_percent,
                confidence=edge.confidence,
            )
        )
        if not edge.direction_resolved:
            edge_notes.append(
                f"chart_unresolved_direction:{edge.region.snippet}"
            )

    # Role edges are only materialized when both endpoints resolve cleanly.
    # This keeps chart-style proximity clues from turning into synthetic
    # corporate control links unless the page-local evidence is strong enough.
    for role in raw_roles:
        person_resolution = resolve_chart_entity_name(role.person_name, merged_entities)
        target_resolution = resolve_chart_entity_name(role.target_name or "", merged_entities)
        if person_resolution.resolved_name is None or target_resolution.resolved_name is None:
            weak_evidence_flags.append(role.region.snippet)
            continue
        if COMPANY_LINE_PATTERN.search(person_resolution.resolved_name):
            weak_evidence_flags.append(role.region.snippet)
            continue
        relationships.append(
            build_parser_relationship(
                from_name=person_resolution.resolved_name,
                to_name=target_resolution.resolved_name,
                relationship_type=role.relationship_type,
                evidence_text=role.region.snippet,
                source_file=source_file,
                page=role.page,
                confidence=role.confidence,
            )
        )

    for snippet in ambiguous_entities:
        all_ambiguities.append(f"chart_ambiguous_entity:{snippet}")
    for snippet in ambiguous_edges:
        all_ambiguities.append(f"chart_ambiguous_edge:{snippet}")
    for snippet in unresolved_percentages:
        all_ambiguities.append(f"chart_unresolved_percentage:{snippet}")
    for snippet in unresolved_directions:
        all_ambiguities.append(f"chart_unresolved_direction:{snippet}")
    for snippet in unsupported_regions:
        all_ambiguities.append(f"chart_unsupported_region:{snippet}")
    for snippet in weak_evidence_flags:
        all_ambiguities.append(f"chart_weak_evidence:{snippet}")
    all_ambiguities.extend(edge_notes)

    chunk_result = ChunkExtractionResult(
        entities=merged_entities,
        relationships=relationships,
        ambiguities=sorted(set(all_ambiguities)),
    )
    return ChartAssemblyResult(
        chunk_result=chunk_result,
        microcase_segments=microcase_segments[:3],
        microcase_regions=selected_microcase_regions[:3],
        observability={
            "chart_pages_detected": len(page_candidates),
            "chart_candidates_extracted": len(entity_payloads) + len(raw_edges) + len(raw_roles),
            "ambiguous_edge_count": len(set(ambiguous_edges)),
            "unresolved_percentage_count": len(set(unresolved_percentages)),
            "llm_microcase_count": min(len(microcase_segments), 3),
        },
    )
