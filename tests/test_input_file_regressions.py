"""Regression coverage for the synthetic local sample corpus.

These tests intentionally avoid real or real-looking personal/company data.
They keep a lightweight safety net around routing and deterministic parsing
without requiring raw PDFs, scans, or evidence-rich extraction dumps in git.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from config.runtime import FileIngestionPlan
from services.ingestion_service import classify_document_structure, detect_input_kind, extract_text_from_text_file, route_uploaded_file
from services.parser_service import (
    extract_share_capital,
    extract_shareholder_contributions,
    has_register_ownership_markers,
)
from services.postprocess_service import post_process_final_output
from services.relationship_service import compute_share_percentages
from services.routing_service import build_deterministic_document_facts


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILES_DIR = ROOT_DIR / "tests" / "fixtures" / "synthetic_inputs"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "input_file_cases.json"


def sample_entity(**overrides) -> Entity:
    payload = {
        "entity_id": "entity-1",
        "entity_type": "company",
        "name": "Sample Holdings GmbH",
        "canonical_name": "sample holdings gmbh",
        "jurisdiction": "AT",
        "registration_number": None,
        "address": None,
        "source_file": "fixture.txt",
        "page": None,
        "evidence_text": "Sample Holdings GmbH",
        "confidence": "high",
    }
    payload.update(overrides)
    return Entity.model_validate(payload)


def sample_relationship(**overrides) -> Relationship:
    payload = {
        "relationship_id": "rel-1",
        "from_entity_name": "Alpha Ventures GmbH",
        "to_entity_name": "Sample Holdings GmbH",
        "relationship_type": "shareholder_of",
        "ownership_percent": None,
        "ownership_basis": "direct",
        "source_file": "fixture.txt",
        "page": None,
        "evidence_text": "Alpha Ventures GmbH shareholder row",
        "confidence": "high",
    }
    payload.update(overrides)
    return Relationship.model_validate(payload)


class SyntheticInputRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def _read_case(self, filename: str) -> tuple[bytes, str]:
        path = INPUT_FILES_DIR / filename
        return path.read_bytes(), path.name

    def test_fixture_manifest_matches_available_files(self):
        manifest_files = {case["file"] for case in self.cases}
        disk_files = {path.name for path in INPUT_FILES_DIR.iterdir() if path.is_file()}
        self.assertEqual(manifest_files, disk_files)

    def test_synthetic_document_profiles_match_expected_routing(self):
        for case in self.cases:
            raw, filename = self._read_case(case["file"])
            with self.subTest(file=filename, category=case["category"]):
                detected_kind = detect_input_kind(filename, "text/plain")
                self.assertEqual(detected_kind, case["kind"])

                segments = extract_text_from_text_file(raw, filename, "text/plain")
                plan = route_uploaded_file(raw, filename, "text/plain")

                self.assertEqual(case["expected_pipeline"], "text")
                self.assertEqual(plan.pipeline, "text")
                self.assertGreaterEqual(len(segments), case["min_text_segments"])
                self.assertGreaterEqual(sum(len(segment.text) for segment in segments), case["min_text_chars"])

    def test_ownership_signal_expectations_match_synthetic_manifest(self):
        for case in self.cases:
            raw, filename = self._read_case(case["file"])
            with self.subTest(file=filename):
                segments = extract_text_from_text_file(raw, filename, "text/plain")
                combined_text = "\n".join(segment.text for segment in segments)
                has_ownership_signal = bool(has_register_ownership_markers(combined_text))
                self.assertEqual(has_ownership_signal, case["ownership_expected"])

    def test_synthetic_capital_company_register_parses_share_capital_and_contributions(self):
        raw, filename = self._read_case("capital_company_register.txt")
        segments = extract_text_from_text_file(raw, filename, "text/plain")

        share_capital, evidence = extract_share_capital(segments)
        contributions = extract_shareholder_contributions(segments)
        percentages = compute_share_percentages(share_capital, contributions)

        self.assertEqual(share_capital, 30000.0)
        self.assertIn("STAMMKAPITAL", (evidence or "").upper())
        self.assertEqual(len(contributions), 2)
        self.assertAlmostEqual(percentages["alpha ventures gmbh"], 66.6667, places=4)
        self.assertAlmostEqual(percentages["sam taylor"], 33.3333, places=4)

    def test_synthetic_capital_company_post_processing_derives_ownership(self):
        raw, filename = self._read_case("capital_company_register.txt")
        segments = extract_text_from_text_file(raw, filename, "text/plain")

        final_output = FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="company-1",
                    name="Sample Holdings GmbH",
                    canonical_name="sample holdings gmbh",
                    registration_number="FN 10001 a",
                    address="Sample Street 1, 1010 Example City",
                ),
                sample_entity(
                    entity_id="owner-1",
                    name="Alpha Ventures GmbH",
                    canonical_name="alpha ventures gmbh",
                    registration_number="FN 20002 b",
                    jurisdiction="AT",
                    evidence_text="Alpha Ventures GmbH",
                ),
                sample_entity(
                    entity_id="owner-2",
                    entity_type="person",
                    name="Sam Taylor, geb. 01.01.1990",
                    canonical_name="sam taylor 1990 01 01",
                    jurisdiction=None,
                    evidence_text="Sam Taylor, geb. 01.01.1990",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="rel-owner-1",
                    from_entity_name="Alpha Ventures GmbH",
                    to_entity_name="Sample Holdings GmbH",
                    relationship_type="shareholder_of",
                    evidence_text="Alpha Ventures GmbH EUR 20.000,00",
                    source_file=filename,
                ),
                sample_relationship(
                    relationship_id="rel-owner-2",
                    from_entity_name="Sam Taylor, geb. 01.01.1990",
                    to_entity_name="Sample Holdings GmbH",
                    relationship_type="shareholder_of",
                    evidence_text="Sam Taylor, geb. 01.01.1990 EUR 10.000,00",
                    source_file=filename,
                ),
                sample_relationship(
                    relationship_id="rel-manager",
                    from_entity_name="Sam Taylor, geb. 01.01.1990",
                    to_entity_name="Sample Holdings GmbH",
                    relationship_type="managing_director_of",
                    evidence_text="GESCHAEFTSFUEHRER/IN Sam Taylor, geb. 01.01.1990",
                    source_file=filename,
                ),
            ],
            ubo_analysis=UBOAnalysis(),
        )

        processed = post_process_final_output(final_output, segments, [])
        ownership_by_name = {
            relationship.from_entity_name: relationship.ownership_percent
            for relationship in processed.relationships
            if relationship.relationship_type == "owns"
        }

        self.assertAlmostEqual(ownership_by_name["Alpha Ventures GmbH"], 66.6667, places=4)
        self.assertAlmostEqual(ownership_by_name["Sam Taylor"], 33.3333, places=4)
        self.assertEqual(processed.ubo_analysis.target_entity, "Sample Holdings GmbH")
        self.assertEqual(processed.ubo_analysis.ownership_ubos[0].person_name, "Sam Taylor")

    def test_synthetic_partnership_register_recovers_partner_roles_without_ownership(self):
        raw, filename = self._read_case("partnership_register.txt")
        segments = extract_text_from_text_file(raw, filename, "text/plain")
        plan = FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="partnership_register",
            decision_trace=["partnership register markers detected"],
        )

        result, sufficient, notes = build_deterministic_document_facts(plan)
        relationship_pairs = {
            (relationship.from_entity_name, relationship.relationship_type, relationship.to_entity_name)
            for relationship in result.relationships
        }

        self.assertTrue(sufficient)
        self.assertIn(("Compass Verwaltungs GmbH", "general_partner_of", "Sample Trading GmbH & Co KG"), relationship_pairs)
        self.assertIn(("Morgan Reed, geb. 02.02.1988", "limited_partner_of", "Sample Trading GmbH & Co KG"), relationship_pairs)
        self.assertNotIn(("Morgan Reed, geb. 02.02.1988", "shareholder_of", "Sample Trading GmbH & Co KG"), relationship_pairs)
        self.assertTrue(notes)

    def test_synthetic_identity_document_is_classified_and_parsed_deterministically(self):
        raw, filename = self._read_case("identity_document.txt")
        segments = extract_text_from_text_file(raw, filename, "text/plain")
        document_class, reasons = classify_document_structure(
            filename=filename,
            pipeline="text",
            segments=segments,
            visual_pages=[],
        )

        self.assertEqual(document_class, "identity_document")
        self.assertTrue(reasons)

        plan = FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class=document_class,
            decision_trace=reasons,
        )
        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        entity_names = {entity.name for entity in result.entities}
        self.assertIn("JORDAN EXAMPLE", entity_names)
        self.assertTrue(any("Passport X1234567" in name for name in entity_names))


if __name__ == "__main__":
    unittest.main()
