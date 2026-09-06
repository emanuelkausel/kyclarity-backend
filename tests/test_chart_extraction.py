from __future__ import annotations

import asyncio
import base64
import io
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw
from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload, VisualDocumentPage
from domain.chart_graph_builder import build_chart_candidate_graph, extract_page_chart_candidates
from domain.chart_graph_builder import extract_layout_chart_candidates
from domain.chart_layout import ChartBBox, ChartCluster, ChartConnectorCandidate, ChartPageLayout, ChartTextRegion
from services.chart_extraction_service import assess_chart_routing, build_local_chart_extraction, should_use_local_chart_builder
from services.extraction_service import extract_payload_from_uploads
from services.postprocess_service import build_response_payload


def sample_chart_plan(*, document_class: str = "organigram_or_structure_chart", segments: list[DocumentSegment]) -> FileIngestionPlan:
    image = Image.new("RGB", (400, 900), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return FileIngestionPlan(
        pipeline="hybrid",
        segments=segments,
        visual_pages=[
            VisualDocumentPage(
                source_file="chart.pdf",
                page=1,
                mime_type="image/png",
                data_url=f"data:image/png;base64,{encoded}",
            )
        ],
        relevant_segments=segments,
        strategy_hint="chart",
        document_class=document_class,
        decision_trace=["chart-like layout detected"],
    )


class ChartExtractionTests(unittest.TestCase):
    def test_assess_chart_routing_uses_layout_and_chart_signals_additively(self):
        generic_chart_plan = sample_chart_plan(
            document_class="generic_unstructured_document",
            segments=[DocumentSegment(source_file="chart.pdf", page=1, text="Acme GmbH\n75% Owner AG\nBeta Projekt GmbH")],
        )
        register_plan = sample_chart_plan(
            document_class="corporate_register_excerpt",
            segments=[DocumentSegment(source_file="register.pdf", page=1, text="Firmenbuchnummer FN 12345")],
        )

        chart_decision = assess_chart_routing(generic_chart_plan)
        register_decision = assess_chart_routing(register_plan)

        self.assertTrue(chart_decision.is_chart_heavy_document)
        self.assertFalse(register_decision.is_chart_heavy_document)
        self.assertIn("chart_hits", chart_decision.signals)

    def test_extract_layout_chart_candidates_builds_local_graph_candidates_from_geometry(self):
        top_cluster = ChartCluster(
            page=1,
            cluster_id="c1",
            bbox=ChartBBox(0.20, 0.10, 0.45, 0.18),
            regions=[ChartTextRegion(page=1, text="IMFARR Beteiligungs GmbH", bbox=ChartBBox(0.20, 0.10, 0.45, 0.18), region_type="entity", block_id="b1")],
            cluster_type="entity",
        )
        percent_cluster = ChartCluster(
            page=1,
            cluster_id="c2",
            bbox=ChartBBox(0.28, 0.30, 0.38, 0.34),
            regions=[ChartTextRegion(page=1, text="74,5%", bbox=ChartBBox(0.28, 0.30, 0.38, 0.34), region_type="percentage", block_id="b2")],
            cluster_type="percentage",
        )
        bottom_cluster = ChartCluster(
            page=1,
            cluster_id="c3",
            bbox=ChartBBox(0.18, 0.48, 0.52, 0.58),
            regions=[ChartTextRegion(page=1, text="MONTIBUS Projektentwicklungs GmbH", bbox=ChartBBox(0.18, 0.48, 0.52, 0.58), region_type="entity", block_id="b3")],
            cluster_type="entity",
        )
        layout = ChartPageLayout(
            page=1,
            regions=[*top_cluster.regions, *percent_cluster.regions, *bottom_cluster.regions],
            clusters=[top_cluster, percent_cluster, bottom_cluster],
            connectors=[ChartConnectorCandidate(page=1, source_cluster_id="c1", target_cluster_id="c3", orientation="vertical", strength=0.82)],
            chart_signal_count=6,
            text_signal_count=0,
            quadrants_used=3,
        )

        pages = extract_layout_chart_candidates([layout])

        self.assertEqual(len(pages), 1)
        self.assertEqual([entity.name for entity in pages[0].entities], ["IMFARR Beteiligungs GmbH", "MONTIBUS Projektentwicklungs GmbH"])
        self.assertEqual(len(pages[0].edges), 1)
        self.assertEqual(pages[0].edges[0].ownership_percent, 74.5)

    def test_extract_layout_chart_candidates_keeps_role_labels_out_of_entities(self):
        entity_cluster = ChartCluster(
            page=1,
            cluster_id="entity",
            bbox=ChartBBox(0.20, 0.10, 0.45, 0.18),
            regions=[ChartTextRegion(page=1, text="ACF Privatstiftung", bbox=ChartBBox(0.20, 0.10, 0.45, 0.18), region_type="entity", block_id="b1")],
            cluster_type="entity",
        )
        role_cluster = ChartCluster(
            page=1,
            cluster_id="role",
            bbox=ChartBBox(0.22, 0.20, 0.50, 0.28),
            regions=[ChartTextRegion(page=1, text="GF Nazli Farrokhnia", bbox=ChartBBox(0.22, 0.20, 0.50, 0.28), region_type="role", block_id="b2")],
            cluster_type="role",
        )
        layout = ChartPageLayout(
            page=1,
            regions=[*entity_cluster.regions, *role_cluster.regions],
            clusters=[entity_cluster, role_cluster],
            connectors=[],
            chart_signal_count=2,
            text_signal_count=0,
            quadrants_used=1,
        )

        pages = extract_layout_chart_candidates([layout])

        self.assertEqual([entity.name for entity in pages[0].entities], ["ACF Privatstiftung"])
        self.assertEqual(len(pages[0].roles), 1)
        self.assertEqual(pages[0].roles[0].person_name, "Nazli Farrokhnia")

    def test_extract_page_chart_candidates_keeps_roles_percentages_and_unresolved_regions(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text=(
                    "IMFARR Beteiligungs GmbH\n"
                    "75% IMFARR / 25% SN Bet. Holding AG\n"
                    "GF Ernst Gassner\n"
                    "50% ALARA Co\n"
                ),
            )
        ]

        pages = extract_page_chart_candidates(segments)

        self.assertEqual(len(pages), 1)
        self.assertTrue(pages[0].entities)
        self.assertTrue(pages[0].roles)
        self.assertTrue(pages[0].percentages)
        self.assertTrue(pages[0].unresolved_percentages)

    def test_build_chart_candidate_graph_preserves_ambiguous_direction_without_final_edge(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text="Acme Holding GmbH 75% Beta Projekt GmbH",
            )
        ]

        assembly = build_chart_candidate_graph(extract_page_chart_candidates(segments), source_file="chart.pdf")

        self.assertFalse(assembly.chunk_result.relationships)
        self.assertTrue(any(item.startswith("chart_ambiguous_edge:") for item in assembly.chunk_result.ambiguities))
        self.assertTrue(assembly.microcase_segments)

    def test_extract_page_chart_candidates_drops_mixed_ocr_company_blobs(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text=(
                    "Leipzig 416 GmbH\n"
                    "Rathausstr. 20/1, Wien | FN 488389w Käthe-Kollwitz-Straße 5, 04109 Leipzig "
                    "Rathausstr. 20/1, Wien | FN 502002p 50% Partner SN Beteiligungen Holding AG Weitere LUX\n"
                ),
            )
        ]

        pages = extract_page_chart_candidates(segments)

        self.assertEqual([entity.name for entity in pages[0].entities], ["Leipzig 416 GmbH"])
        self.assertTrue(any("FN 488389w" in item for item in pages[0].weak_evidence_flags))

    def test_build_chart_candidate_graph_skips_role_edges_from_company_like_role_sources(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text=(
                    "Leipzig 416 GmbH\n"
                    "GF: SN Beteiligungen Holding AG\n"
                ),
            )
        ]

        assembly = build_chart_candidate_graph(extract_page_chart_candidates(segments), source_file="chart.pdf")

        self.assertFalse(
            any(relationship.relationship_type == "managing_director_of" for relationship in assembly.chunk_result.relationships)
        )
        self.assertTrue(any(item.startswith("chart_weak_evidence:") for item in assembly.chunk_result.ambiguities))

    def test_local_chart_extraction_merges_aliases_without_collapsing_distinct_companies(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text=(
                    "NFL Capital Partners S.à r.l.\n"
                    "75% IMFARR / 25% SN Bet. Holding AG\n"
                ),
            ),
            DocumentSegment(
                source_file="chart.pdf",
                page=2,
                text=(
                    "SN Beteiligungen Holding AG\n"
                    "YN Beteiligungen Holding AG\n"
                    "IMFARR Beteiligungs GmbH\n"
                ),
            ),
        ]

        result = build_local_chart_extraction(sample_chart_plan(segments=segments))

        self.assertIsNotNone(result)
        entity_names = sorted(entity.name for entity in result.chunk_result.entities)
        self.assertIn("SN Beteiligungen Holding AG", entity_names)
        self.assertIn("YN Beteiligungen Holding AG", entity_names)
        self.assertNotIn("SN Bet. Holding AG", entity_names)

    def test_local_chart_extraction_builds_small_visual_microcase_crops(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text="Acme Holding GmbH 75% Beta Projekt GmbH",
            )
        ]

        result = build_local_chart_extraction(sample_chart_plan(segments=segments))

        self.assertIsNotNone(result)
        self.assertTrue(result.microcase_visual_pages)
        self.assertLessEqual(len(result.microcase_visual_pages), 2)
        self.assertTrue(all(page.data_url.startswith("data:image/") for page in result.microcase_visual_pages))

    def test_local_chart_extraction_skips_upstream_fallback_for_dense_multi_page_chart(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=page,
                text=(
                    "IMFARR Beteiligungs GmbH\n"
                    "NFL Capital Partners S.à r.l.\n"
                    "Acme Projekt GmbH\n"
                    "75% IMFARR / 25% SN Bet. Holding AG\n"
                    "Acme Holding GmbH 75% Beta Projekt GmbH\n"
                    "50% ALARA Co\n"
                ),
            )
            for page in range(1, 6)
        ]
        plan = sample_chart_plan(segments=segments)
        plan.visual_pages = [sample_chart_plan(segments=[segments[0]]).visual_pages[0] for _ in range(5)]
        for index, visual_page in enumerate(plan.visual_pages, start=1):
            visual_page.page = index

        result = build_local_chart_extraction(plan)

        self.assertIsNotNone(result)
        self.assertTrue(result.skip_upstream_fallback)
        self.assertTrue(result.parser_sufficient)
        self.assertIn("chart_builder:local_partial_timeout_avoidance", result.chunk_result.ambiguities)
        self.assertLessEqual(len(result.microcase_segments), 1)

    def test_chart_builder_routes_only_chart_like_inputs(self):
        chart_plan = sample_chart_plan(
            segments=[DocumentSegment(source_file="chart.pdf", page=1, text="Acme GmbH\n75% Owner AG")]
        )
        register_plan = sample_chart_plan(
            document_class="corporate_register_excerpt",
            segments=[DocumentSegment(source_file="register.pdf", page=1, text="Firmenbuchnummer FN 12345")],
        )

        self.assertTrue(should_use_local_chart_builder(chart_plan))
        self.assertFalse(should_use_local_chart_builder(register_plan))

    def test_extract_payload_from_uploads_uses_text_only_microcases_for_chart_docs(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=1,
                text="Acme Holding GmbH 75% Beta Projekt GmbH",
            )
        ]
        plan = sample_chart_plan(segments=segments)
        async def fake_chunked(microcase_segments):
            self.assertTrue(microcase_segments)
            self.assertLessEqual(len(microcase_segments), 3)
            self.assertTrue(all(len(segment.text) < 220 for segment in microcase_segments))
            from schemas import ChunkExtractionResult

            return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

        async def fake_single(segments, visual_pages=None, document_class=None):
            self.assertTrue(segments)
            self.assertLessEqual(len(segments), 3)
            self.assertTrue(all(len(segment.text) < 220 for segment in segments))
            self.assertTrue(visual_pages)
            self.assertLessEqual(len(visual_pages), 2)
            from schemas import ChunkExtractionResult

            return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

        with (
            patch("services.extraction_service.route_uploaded_file", return_value=plan),
            patch("services.extraction_service.split_plan_for_operational_classes", return_value=[plan]),
            patch("services.extraction_service.process_chunked_document_call", side_effect=fake_chunked) as chunked_mock,
            patch("services.extraction_service.process_single_document_call", side_effect=fake_single) as single_mock,
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [UploadedFilePayload(filename="chart.pdf", content_type="application/pdf", raw=b"fake")]
                )
            )

        self.assertTrue(chunked_mock.called or single_mock.called)
        self.assertEqual(payload["document_result_type"], "corporate")

    def test_extract_payload_from_uploads_skips_upstream_for_dense_chart_timeout_avoidance(self):
        segments = [
            DocumentSegment(
                source_file="chart.pdf",
                page=page,
                text=(
                    "IMFARR Beteiligungs GmbH\n"
                    "NFL Capital Partners S.à r.l.\n"
                    "Acme Projekt GmbH\n"
                    "75% IMFARR / 25% SN Bet. Holding AG\n"
                    "Acme Holding GmbH 75% Beta Projekt GmbH\n"
                    "50% ALARA Co\n"
                ),
            )
            for page in range(1, 6)
        ]
        plan = sample_chart_plan(segments=segments)
        plan.visual_pages = [sample_chart_plan(segments=[segments[0]]).visual_pages[0] for _ in range(5)]
        for index, visual_page in enumerate(plan.visual_pages, start=1):
            visual_page.page = index

        with (
            patch("services.extraction_service.route_uploaded_file", return_value=plan),
            patch("services.extraction_service.split_plan_for_operational_classes", return_value=[plan]),
            patch("services.extraction_service.process_chunked_document_call", new=AsyncMock(side_effect=AssertionError("should not call chunked"))),
            patch("services.extraction_service.process_single_document_call", new=AsyncMock(side_effect=AssertionError("should not call single"))),
        ):
            payload = asyncio.run(
                extract_payload_from_uploads(
                    [UploadedFilePayload(filename="chart.pdf", content_type="application/pdf", raw=b"fake")]
                )
            )

        self.assertEqual(payload["document_result_type"], "corporate")
        self.assertIn("chart_builder:local_partial_timeout_avoidance", payload["ambiguity_flags"])

    def test_build_response_payload_exposes_explicit_graph_contract_fields(self):
        from schemas import FinalUBOResult, UBOAnalysis
        from tests.test_uncertainty_contracts import sample_entity, sample_relationship

        result = FinalUBOResult(
            entities=[
                sample_entity(entity_id="company-1", name="IMFARR Beteiligungs GmbH"),
                sample_entity(entity_id="company-2", name="MONTIBUS Projektentwicklungs GmbH"),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-1",
                    from_name="IMFARR Beteiligungs GmbH",
                    to_name="MONTIBUS Projektentwicklungs GmbH",
                    relationship_type="owns",
                    ownership_percent=74.5,
                    confidence="medium",
                )
            ],
            ubo_analysis=UBOAnalysis(
                target_entity=None,
                ubo_list=[],
                ownership_ubos=[],
                foundation_ubos=[],
                control_ubos=[],
                fallback_ubos=[],
                chains=[],
                notes=["Fast chart partial finalization used to avoid worker timeout."],
                unresolved_ambiguities=[
                    "chart_builder:local_partial_timeout_avoidance",
                    "graph:partial_survivor_only",
                    "target_entity:ambiguous",
                ],
            ),
        )

        payload = build_response_payload(result)

        self.assertIn("target_candidates", payload["graph"])
        self.assertIn("global_graph_status", payload["graph"])
        self.assertIn("connected_subgraph_only", payload["graph"])
        self.assertEqual(payload["graph"]["global_graph_status"], "partial_noisy_chart")
        self.assertTrue(payload["graph"]["connected_subgraph_only"])
        target_candidate_ids = {candidate["entity_id"] for candidate in payload["graph"]["target_candidates"]}
        public_company_ids = {
            entity["id"]
            for entity in payload["entities"]
            if entity["type"] == "company"
        }
        self.assertEqual(target_candidate_ids, public_company_ids)
        self.assertTrue(
            all(identifier.startswith("entity_company_") for identifier in target_candidate_ids)
        )


if __name__ == "__main__":
    unittest.main()
