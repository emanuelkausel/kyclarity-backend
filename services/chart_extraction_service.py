"""Dedicated local extraction path for chart-heavy ownership documents.

This service keeps hard organigram cases on a deterministic, page-local path
for as long as possible. Only unresolved micro-regions are forwarded further
upstream as compact text snippets instead of whole chart pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from collections import defaultdict

from config.runtime import DocumentSegment, FileIngestionPlan, VisualDocumentPage
from domain.chart_graph_builder import build_chart_candidate_graph, extract_page_chart_candidates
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


def should_use_local_chart_builder(plan: FileIngestionPlan) -> bool:
    """Route only strong chart signals into the local organigram builder.

    The chart builder is intentionally narrow so register-style and text-first
    documents keep their cheaper parser-first behavior unchanged.
    """

    if plan.document_class == "organigram_or_structure_chart":
        return True
    if plan.document_class != "generic_unstructured_document":
        return False
    relevant = plan.relevant_segments or plan.segments
    if len(relevant) < 2:
        return False
    chart_hits = sum(
        1
        for segment in relevant
        if "%" in segment.text and any(token in segment.text.lower() for token in ("gmbh", "ag", "holding", "scsp"))
    )
    return chart_hits >= 2


def build_local_chart_extraction(plan: FileIngestionPlan) -> LocalChartExtractionResult | None:
    """Assemble a local deterministic chart graph from OCR/text segments."""

    if not should_use_local_chart_builder(plan):
        return None
    relevant_segments = plan.relevant_segments or plan.segments
    if not relevant_segments:
        return None

    page_candidates = extract_page_chart_candidates(relevant_segments)
    if not page_candidates:
        return None

    source_file = next((segment.source_file for segment in relevant_segments if segment.source_file), None)
    assembly = build_chart_candidate_graph(page_candidates, source_file=source_file)
    if not assembly.chunk_result.entities and not assembly.chunk_result.relationships:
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
    for region in assembly.microcase_regions[:2]:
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
    parser_sufficient = not unresolved_markers and not assembly.microcase_segments
    parser_notes = [
        "chart_builder:local_graph_assembly"
    ]
    if assembly.microcase_segments:
        parser_notes.append("chart_builder:microcase_fallback_required")
    return LocalChartExtractionResult(
        chunk_result=assembly.chunk_result,
        parser_sufficient=parser_sufficient,
        parser_notes=parser_notes,
        microcase_segments=assembly.microcase_segments,
        microcase_visual_pages=microcase_visual_pages[:2],
        observability=assembly.observability,
    )
