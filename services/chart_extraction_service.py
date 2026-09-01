"""Dedicated local extraction path for chart-heavy ownership documents.

This service keeps hard organigram cases on a deterministic, page-local path
for as long as possible. Only unresolved micro-regions are forwarded further
upstream as compact text snippets instead of whole chart pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from collections import defaultdict

from config.runtime import DocumentSegment, FileIngestionPlan, VisualDocumentPage
from domain.chart_graph_builder import build_chart_candidate_graph, extract_layout_chart_candidates, extract_page_chart_candidates
from domain.chart_layout import decompose_chart_visual_pages
from schemas import ChunkExtractionResult
from services.ingestion_service import build_visual_page_region_crop


@dataclass
class LocalChartExtractionResult:
    chunk_result: ChunkExtractionResult
    parser_sufficient: bool
    parser_notes: list[str] = field(default_factory=list)
    microcase_segments: list[DocumentSegment] = field(default_factory=list)
    microcase_visual_pages: list[VisualDocumentPage] = field(default_factory=list)
    observability: dict[str, int] = field(default_factory=dict)
    skip_upstream_fallback: bool = False
    degraded_reason: str | None = None


@dataclass(frozen=True)
class ChartRoutingDecision:
    is_chart_heavy_document: bool
    reasons: tuple[str, ...]
    signals: dict[str, int]


def assess_chart_routing(plan: FileIngestionPlan) -> ChartRoutingDecision:
    """Route only strong chart signals into the local organigram builder.

    The chart builder is intentionally narrow so register-style and text-first
    documents keep their cheaper parser-first behavior unchanged.
    """

    if plan.document_class == "organigram_or_structure_chart":
        return ChartRoutingDecision(
            is_chart_heavy_document=True,
            reasons=("document_class=organigram_or_structure_chart",),
            signals={"document_class_match": 1},
        )
    if plan.document_class != "generic_unstructured_document":
        return ChartRoutingDecision(is_chart_heavy_document=False, reasons=("structured_non_chart_document",), signals={})
    relevant = plan.relevant_segments or plan.segments
    relevant_char_count = sum(len(segment.text) for segment in relevant)
    layout_pages = decompose_chart_visual_pages(plan.visual_pages) if plan.visual_pages else []
    layout_chart_signals = sum(page.chart_signal_count for page in layout_pages)
    layout_text_signals = sum(page.text_signal_count for page in layout_pages)
    quadrants_used = sum(page.quadrants_used for page in layout_pages)
    # A flattened OCR page can contain several chart nodes and percentage
    # connectors in one segment. Evaluate its additive text signals rather than
    # requiring multiple segments, which are a pagination artifact rather than
    # evidence about whether the document is a chart.
    if not relevant and not layout_pages:
        return ChartRoutingDecision(is_chart_heavy_document=False, reasons=("insufficient_signal",), signals={})
    chart_hits = sum(
        1
        for segment in relevant
        if "%" in segment.text and any(token in segment.text.lower() for token in ("gmbh", "ag", "holding", "scsp"))
    )
    repeated_legal_forms = sum(segment.text.lower().count("gmbh") + segment.text.lower().count(" ag") for segment in relevant)
    # Text-only chart heuristics are intended for compact OCR/layout summaries.
    # Long prose/list documents stay on the normal chunking path even when they
    # repeat percentages and legal forms many times.
    text_chart_signal_allowed = relevant_char_count <= 12_000
    is_chart_heavy = bool(
        (text_chart_signal_allowed and chart_hits >= 2)
        or (text_chart_signal_allowed and chart_hits >= 1 and repeated_legal_forms >= 2)
        or layout_chart_signals >= 8
        or (layout_chart_signals >= 5 and quadrants_used >= 3 and layout_chart_signals > layout_text_signals)
    )
    reasons: list[str] = []
    if chart_hits >= 2:
        reasons.append("dense_percentage_clusters")
    if layout_chart_signals >= 8:
        reasons.append("layout_chart_regions_detected")
    if quadrants_used >= 3 and layout_chart_signals > layout_text_signals:
        reasons.append("high_spatial_dispersion_of_chart_regions")
    if repeated_legal_forms >= 6:
        reasons.append("repeated_legal_forms")
    if not reasons and is_chart_heavy:
        reasons.append("fallback_chart_signal_threshold")
    return ChartRoutingDecision(
        is_chart_heavy_document=is_chart_heavy,
        reasons=tuple(reasons),
        signals={
            "chart_hits": chart_hits,
            "layout_chart_signals": layout_chart_signals,
            "layout_text_signals": layout_text_signals,
            "quadrants_used": quadrants_used,
            "repeated_legal_forms": repeated_legal_forms,
            "relevant_char_count": relevant_char_count,
        },
    )


def should_use_local_chart_builder(plan: FileIngestionPlan) -> bool:
    return assess_chart_routing(plan).is_chart_heavy_document


def build_local_chart_extraction(plan: FileIngestionPlan) -> LocalChartExtractionResult | None:
    """Assemble a local deterministic chart graph from OCR/text segments."""

    routing = assess_chart_routing(plan)
    if not routing.is_chart_heavy_document:
        return None
    relevant_segments = plan.relevant_segments or plan.segments
    if not relevant_segments and not plan.visual_pages:
        return None

    layout_pages = decompose_chart_visual_pages(plan.visual_pages) if plan.visual_pages else []
    page_candidates = extract_layout_chart_candidates(layout_pages, relevant_segments) if layout_pages else extract_page_chart_candidates(relevant_segments)
    if (
        relevant_segments
        and (
            not page_candidates
            or not any(page.entities or page.edges or page.roles for page in page_candidates)
        )
    ):
        page_candidates = extract_page_chart_candidates(relevant_segments)
    if not page_candidates:
        return None

    source_file = next((segment.source_file for segment in relevant_segments if segment.source_file), None)
    assembly = build_chart_candidate_graph(page_candidates, source_file=source_file)
    # Ambiguous chart snippets are still useful when they produce compact
    # micro-cases for later fallback. Dropping them here would silently discard
    # the only deterministic evidence we kept from a dense organigram page.
    if (
        not assembly.chunk_result.entities
        and not assembly.chunk_result.relationships
        and not assembly.chunk_result.ambiguities
        and not assembly.microcase_segments
    ):
        return None

    page_line_counts: dict[int | None, int] = defaultdict(int)
    for page_candidate in page_candidates:
        max_line_index = 0
        for region_list in (
            [entity.region for entity in page_candidate.entities]
            + [edge.region for edge in page_candidate.edges]
            + [role.region for role in page_candidate.roles]
            + page_candidate.microcase_regions
        ):
            max_line_index = max(max_line_index, region_list.line_end + 1)
        page_line_counts[page_candidate.page] = max_line_index
    visual_pages_by_page = {visual_page.page: visual_page for visual_page in plan.visual_pages}
    microcase_visual_pages: list[VisualDocumentPage] = []
    chart_pages_detected = assembly.observability.get("chart_pages_detected", 0)
    chart_candidates_extracted = assembly.observability.get("chart_candidates_extracted", 0)
    unresolved_count = (
        assembly.observability.get("ambiguous_edge_count", 0)
        + assembly.observability.get("unresolved_percentage_count", 0)
    )
    max_microcases = 1 if chart_pages_detected >= 4 or chart_candidates_extracted >= 24 else 2
    for region in assembly.microcase_regions[:max_microcases]:
        visual_page = visual_pages_by_page.get(region.page)
        if visual_page is None:
            continue
        cropped = build_visual_page_region_crop(
            visual_page,
            line_start=region.line_start,
            line_end=region.line_end,
            total_lines=page_line_counts.get(region.page, 0),
        )
        if cropped is not None:
            microcase_visual_pages.append(cropped)

    unresolved_markers = [
        ambiguity
        for ambiguity in assembly.chunk_result.ambiguities
        if ambiguity.startswith(("chart_", "chart:"))
    ]
    skip_upstream_fallback = (
        chart_pages_detected >= 5
        or chart_candidates_extracted >= 30
        or unresolved_count >= 8
    )
    parser_sufficient = skip_upstream_fallback or (not unresolved_markers and not assembly.microcase_segments)
    parser_notes = [
        "chart_builder:local_graph_assembly"
    ]
    degraded_reason: str | None = None
    if skip_upstream_fallback:
        degraded_reason = "chart_builder:local_partial_timeout_avoidance"
        parser_notes.append(degraded_reason)
        chunk_result = ChunkExtractionResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in assembly.chunk_result.entities],
                "relationships": [relationship.model_dump(mode="json") for relationship in assembly.chunk_result.relationships],
                "ambiguities": [*assembly.chunk_result.ambiguities, degraded_reason],
            }
        )
    else:
        chunk_result = assembly.chunk_result
    if not skip_upstream_fallback and assembly.microcase_segments:
        parser_notes.append("chart_builder:microcase_fallback_required")
    return LocalChartExtractionResult(
        chunk_result=chunk_result,
        parser_sufficient=parser_sufficient,
        parser_notes=parser_notes,
        microcase_segments=assembly.microcase_segments[:max_microcases],
        microcase_visual_pages=microcase_visual_pages[:max_microcases],
        observability=assembly.observability,
        skip_upstream_fallback=skip_upstream_fallback,
        degraded_reason=degraded_reason,
    )
