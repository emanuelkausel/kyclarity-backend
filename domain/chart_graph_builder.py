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
from domain.chart_layout import ChartCluster, ChartPageLayout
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
REGISTER_ID_PATTERN = re.compile(r"\b(?:FN|HRB|HRA|RCS)\s*[:.]?\s*([A-Z0-9/-]+)\b", re.I)
JURISDICTION_PATTERN = re.compile(r"\b(?:Wien|Austria|Österreich|Germany|Deutschland|Luxembourg|München|Berlin)\b", re.I)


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


def _region_ref_from_cluster(cluster: ChartCluster, *, snippet: str | None = None, region_type: str | None = None) -> ChartRegionRef:
    return ChartRegionRef(
        page=cluster.page,
        line_start=0,
        line_end=0,
        snippet=normalize_chart_snippet(snippet or cluster.text),
        cluster_id=cluster.cluster_id,
        bbox=(
            cluster.bbox.left,
            cluster.bbox.top,
            cluster.bbox.right,
            cluster.bbox.bottom,
        ),
        region_type=region_type or cluster.cluster_type,
    )


def _extract_cluster_registration_number(text: str) -> str | None:
    match = REGISTER_ID_PATTERN.search(normalize_whitespace(text))
    if not match:
        return None
    prefix = normalize_whitespace(match.group(0).split()[0])
    return f"{prefix} {match.group(1)}".strip()


def _extract_cluster_aliases(text: str) -> tuple[str, ...]:
    aliases: list[str] = []
    for pattern in (r"\((?:vormals|ehemals)\s+(.+?)\)", r"(?:vormals|ehemals)\s+([^|]+)"):
        match = re.search(pattern, text, re.I)
        if match:
            alias = normalize_whitespace(match.group(1))
            if alias and alias not in aliases:
                aliases.append(alias)
    return tuple(aliases)


def _extract_cluster_jurisdiction(text: str) -> str | None:
    match = JURISDICTION_PATTERN.search(normalize_whitespace(text))
    if not match:
        return None
    token = match.group(0).lower()
    if token in {"wien", "österreich", "austria"}:
        return "Austria"
    if token in {"deutschland", "germany", "münchen", "berlin"}:
        return "Germany"
    if token == "luxembourg":
        return "Luxembourg"
    return None


def _connector_strength_between(layout: ChartPageLayout, source_cluster_id: str, target_cluster_id: str) -> float:
    for connector in layout.connectors:
        if {connector.source_cluster_id, connector.target_cluster_id} == {source_cluster_id, target_cluster_id}:
            return connector.strength
    return 0.0


def _distance_between_clusters(source: ChartCluster, target: ChartCluster) -> float:
    return abs(source.bbox.center_x - target.bbox.center_x) + abs(source.bbox.center_y - target.bbox.center_y)


def extract_layout_chart_candidates(
    layout_pages: list[ChartPageLayout],
    fallback_segments: list[DocumentSegment] | None = None,
) -> list[ChartPageCandidates]:
    """Extract candidates from chart-aware OCR regions instead of flat text blobs."""

    pages: list[ChartPageCandidates] = []
    fallback_by_page: dict[int | None, str] = {
        segment.page: normalize_whitespace(segment.text)
        for segment in (fallback_segments or [])
        if normalize_whitespace(segment.text)
    }

    for layout in layout_pages:
        page_candidates = ChartPageCandidates(page=layout.page, local_subgraph_count=len(layout.clusters))
        entity_clusters = [cluster for cluster in layout.clusters if cluster.cluster_type == "entity"]
        if not entity_clusters and fallback_by_page.get(layout.page):
            pages.extend(extract_page_chart_candidates([DocumentSegment(source_file="", page=layout.page, text=fallback_by_page[layout.page])]))
            continue

        for cluster in entity_clusters:
            cluster_text = cluster.text
            entity_lines = [
                region.text
                for region in cluster.regions
                if region.region_type == "entity" and _looks_like_chart_entity_name(region.text)
            ]
            if not entity_lines:
                continue
            canonical_line = max(entity_lines, key=lambda value: (1 if detect_legal_form(value) else 0, len(value)))
            page_candidates.entities.append(
                ChartEntityCandidate(
                    name=canonical_line,
                    entity_type=infer_entity_type_from_name(canonical_line),
                    page=layout.page,
                    confidence="high",
                    provenance_type="layout_cluster",
                    region=_region_ref_from_cluster(cluster, snippet=cluster_text, region_type="entity"),
                    registration_number=_extract_cluster_registration_number(cluster_text),
                    jurisdiction=_extract_cluster_jurisdiction(cluster_text),
                    aliases=_extract_cluster_aliases(cluster_text),
                )
            )

        for cluster in layout.clusters:
            cluster_text = cluster.text
            region_ref = _region_ref_from_cluster(cluster, snippet=cluster_text, region_type=cluster.cluster_type)
            if cluster.cluster_type == "role":
                target_cluster = None
                target_distance = 10.0
                for entity_cluster in entity_clusters:
                    distance = _distance_between_clusters(cluster, entity_cluster)
                    if distance < target_distance:
                        target_cluster = entity_cluster
                        target_distance = distance
                person_matches = [
                    normalize_whitespace(match)
                    for match in PERSON_NAME_PATTERN.findall(cluster_text)
                    if _looks_like_person_name(match)
                ]
                target_name = None
                if target_cluster is not None:
                    entity_lines = [
                        region.text
                        for region in target_cluster.regions
                        if region.region_type == "entity" and _looks_like_chart_entity_name(region.text)
                    ]
                    if entity_lines:
                        target_name = entity_lines[0]
                if person_matches and target_name:
                    for person_name in person_matches:
                        page_candidates.roles.append(
                            ChartRoleCandidate(
                                person_name=person_name,
                                target_name=target_name,
                                relationship_type="managing_director_of",
                                page=layout.page,
                                confidence="medium",
                                provenance_type="layout_cluster",
                                region=region_ref,
                                role_label=cluster_text,
                            )
                        )
                else:
                    page_candidates.weak_evidence_flags.append(region_ref.snippet)
            elif cluster.cluster_type == "percentage":
                percent_match = PERCENT_PATTERN.search(cluster_text)
                percent = normalize_ownership_percent(percent_match.group(0)) if percent_match else None
                page_candidates.percentages.append(
                    ChartPercentageCandidate(
                        value=percent,
                        page=layout.page,
                        confidence="medium" if percent is not None else "low",
                        provenance_type="layout_cluster",
                        region=region_ref,
                        label=cluster_text,
                    )
                )
                candidate_pairs: list[tuple[float, ChartCluster, ChartCluster]] = []
                for source_index, first_cluster in enumerate(entity_clusters):
                    for second_cluster in entity_clusters[source_index + 1 :]:
                        if first_cluster.cluster_id == second_cluster.cluster_id:
                            continue
                        source_cluster, target_cluster = sorted(
                            [first_cluster, second_cluster],
                            key=lambda cluster_item: (
                                cluster_item.bbox.center_y,
                                cluster_item.bbox.center_x,
                            ),
                        )
                        vertical_between = (
                            min(source_cluster.bbox.center_y, target_cluster.bbox.center_y)
                            <= cluster.bbox.center_y
                            <= max(source_cluster.bbox.center_y, target_cluster.bbox.center_y)
                        )
                        horizontal_between = (
                            min(source_cluster.bbox.center_x, target_cluster.bbox.center_x)
                            <= cluster.bbox.center_x
                            <= max(source_cluster.bbox.center_x, target_cluster.bbox.center_x)
                        )
                        connector_strength = _connector_strength_between(layout, source_cluster.cluster_id, target_cluster.cluster_id)
                        if not vertical_between and not horizontal_between and connector_strength <= 0:
                            continue
                        alignment_bonus = 0.25 if vertical_between or horizontal_between else 0.0
                        score = connector_strength + alignment_bonus - _distance_between_clusters(source_cluster, target_cluster)
                        candidate_pairs.append((score, source_cluster, target_cluster))
                if not candidate_pairs:
                    page_candidates.unresolved_percentages.append(region_ref.snippet)
                    page_candidates.microcase_regions.append(region_ref)
                    continue
                candidate_pairs.sort(key=lambda item: item[0], reverse=True)
                best_score, source_cluster, target_cluster = candidate_pairs[0]
                best_connector_strength = _connector_strength_between(
                    layout,
                    source_cluster.cluster_id,
                    target_cluster.cluster_id,
                )
                if len(candidate_pairs) > 1 and abs(best_score - candidate_pairs[1][0]) < 0.08:
                    page_candidates.ambiguous_edges.append(region_ref.snippet)
                    page_candidates.unresolved_directions.append(region_ref.snippet)
                    page_candidates.unresolved_percentages.append(region_ref.snippet)
                    page_candidates.microcase_regions.append(region_ref)
                    continue
                source_name = next(
                    (
                        region.text
                        for region in source_cluster.regions
                        if region.region_type == "entity" and _looks_like_chart_entity_name(region.text)
                    ),
                    None,
                )
                target_name = next(
                    (
                        region.text
                        for region in target_cluster.regions
                        if region.region_type == "entity" and _looks_like_chart_entity_name(region.text)
                    ),
                    None,
                )
                if not source_name or not target_name or percent is None:
                    page_candidates.unresolved_percentages.append(region_ref.snippet)
                    page_candidates.microcase_regions.append(region_ref)
                    continue
                direction_resolved = False
                if source_cluster.bbox.center_y < target_cluster.bbox.center_y and best_connector_strength > 0.25:
                    direction_resolved = True
                page_candidates.edges.append(
                    ChartEdgeCandidate(
                        from_name=source_name,
                        to_name=target_name,
                        relationship_type="owns",
                        ownership_percent=percent,
                        ownership_basis="unknown",
                        page=layout.page,
                        confidence="medium" if direction_resolved else "low",
                        provenance_type="layout_reconstruction",
                        direction_resolved=direction_resolved,
                        region=region_ref,
                        source_cluster_id=source_cluster.cluster_id,
                        target_cluster_id=target_cluster.cluster_id,
                    )
                )
                if not direction_resolved:
                    page_candidates.unresolved_directions.append(region_ref.snippet)
            elif cluster.cluster_type == "alias_history":
                page_candidates.weak_evidence_flags.append(region_ref.snippet)
        pages.append(page_candidates)
    return pages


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
            entity_payloads.append(
                parser_entity.model_copy(
                    update={
                        "confidence": entity.confidence,
                        "registration_number": entity.registration_number,
                        "jurisdiction": entity.jurisdiction or parser_entity.jurisdiction,
                    }
                )
            )
            for alias in entity.aliases:
                if _looks_like_chart_entity_name(alias, entity.entity_type):
                    entity_payloads.append(
                        build_parser_entity(
                            name=alias,
                            evidence_text=entity.region.snippet or alias,
                            source_file=source_file,
                            page=entity.page,
                            entity_type=entity.entity_type,
                        ).model_copy(
                            update={
                                "confidence": "low",
                                "registration_number": entity.registration_number,
                                "jurisdiction": entity.jurisdiction,
                            }
                        )
                    )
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
            "local_subgraph_count": sum(page.local_subgraph_count for page in page_candidates),
        },
    )
