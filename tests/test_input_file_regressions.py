"""Regression coverage for the real-world documents stored in ``input files``.

These tests intentionally assert routing and deterministic parsing signals
without requiring live OpenAI calls. They turn the local sample corpus into a
repeatable safety net for text-vs-vision routing and ownership-heavy document
handling.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import main
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILES_DIR = ROOT_DIR / "input files"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "input_file_cases.json"


def fixture_content_type(path: Path) -> str:
    return {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".txt": "text/plain",
    }.get(path.suffix.lower(), "application/octet-stream")


def sample_entity(**overrides) -> Entity:
    payload = {
        "entity_id": "entity-1",
        "entity_type": "company",
        "name": "Acme GmbH",
        "canonical_name": "acme gmbh",
        "jurisdiction": "AT",
        "registration_number": None,
        "address": None,
        "source_file": "fixture.pdf",
        "page": None,
        "evidence_text": "Acme GmbH",
        "confidence": "high",
    }
    payload.update(overrides)
    return Entity.model_validate(payload)


def sample_relationship(**overrides) -> Relationship:
    payload = {
        "relationship_id": "rel-1",
        "from_entity_name": "Alice Example",
        "to_entity_name": "Acme GmbH",
        "relationship_type": "shareholder_of",
        "ownership_percent": None,
        "ownership_basis": "direct",
        "source_file": "fixture.pdf",
        "page": None,
        "evidence_text": "Alice Example shareholder row",
        "confidence": "high",
    }
    payload.update(overrides)
    return Relationship.model_validate(payload)


class InputFileRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_fixture_manifest_matches_available_files(self):
        manifest_files = {case["file"] for case in self.cases}
        disk_files = {
            path.name
            for path in INPUT_FILES_DIR.iterdir()
            if path.is_file() and path.name != ".DS_Store"
        }
        self.assertEqual(manifest_files, disk_files)

    def test_document_profiles_match_expected_routing(self):
        for case in self.cases:
            path = INPUT_FILES_DIR / case["file"]
            raw = path.read_bytes()
            content_type = fixture_content_type(path)
            with self.subTest(file=case["file"], category=case["category"]):
                detected_kind = main.detect_input_kind(path.name, content_type)
                self.assertEqual(detected_kind, case["kind"])

                if case["kind"] == "pdf":
                    inspection = main.inspect_pdf_character(raw, path.name)
                    self.assertEqual(inspection.pipeline, case["expected_pipeline"])
                    self.assertEqual(inspection.page_count, case["expected_pages"])
                    self.assertGreaterEqual(inspection.total_text_chars, case["min_text_chars"])
                    self.assertGreaterEqual(len(inspection.text_segments), case["min_text_segments"])

                    if case["expected_pipeline"] == "text":
                        plan = main.route_uploaded_file(raw, path.name, content_type)
                        self.assertEqual(plan.pipeline, "text")
                        self.assertEqual(len(plan.visual_pages), 0)
                    else:
                        plan = main.route_uploaded_file(raw, path.name, content_type)
                        self.assertEqual(plan.pipeline, case["expected_pipeline"])
                        self.assertGreaterEqual(len(plan.visual_pages), 1)
                        self.assertLessEqual(len(plan.visual_pages), case["expected_pages"])

                elif case["kind"] == "image":
                    plan = main.route_uploaded_file(raw, path.name, content_type)
                    self.assertEqual(plan.pipeline, case["expected_pipeline"])
                    self.assertEqual(len(plan.visual_pages), case["expected_visual_pages"])
                    self.assertFalse(plan.segments)

                else:
                    segments = main.extract_text_from_text_file(raw, path.name, content_type)
                    self.assertEqual(case["expected_pipeline"], "text")
                    self.assertGreaterEqual(len(segments), case["min_text_segments"])
                    extracted_text = "\n".join(segment.text for segment in segments)
                    self.assertGreaterEqual(len(extracted_text), case["min_text_chars"])

    def test_ownership_signal_expectations_match_fixture_manifest(self):
        for case in self.cases:
            if case["kind"] != "pdf" or case["min_text_segments"] == 0:
                continue
            path = INPUT_FILES_DIR / case["file"]
            with self.subTest(file=case["file"]):
                segments = main.extract_text_from_pdf(path.read_bytes(), path.name)
                combined_text = "\n".join(segment.text for segment in segments)
                has_ownership_signal = bool(main.has_register_ownership_markers(combined_text))
                self.assertEqual(has_ownership_signal, case["ownership_expected"])

    def test_docx_fallback_extracts_readable_text_without_zip_garbage(self):
        path = INPUT_FILES_DIR / "Imfarr Offenbach AbtV v6 20200427 GB.docx"
        segments = main.extract_text_from_text_file(path.read_bytes(), path.name, fixture_content_type(path))
        self.assertEqual(len(segments), 1)
        text = segments[0].text
        self.assertGreater(len(text), 20000)
        self.assertNotIn("PK\x03\x04", text)
        self.assertIn("IMFARR", text.upper())

    def test_real_firmenbuch_extract_parses_imfarr_share_capital_and_contributions(self):
        path = INPUT_FILES_DIR / "FB_301503m_25122025.pdf"
        segments = main.extract_text_from_pdf(path.read_bytes(), path.name)

        share_capital, evidence = main.extract_share_capital(segments)
        contributions = main.extract_shareholder_contributions(segments)
        percentages = main.compute_share_percentages(share_capital, contributions)

        self.assertEqual(share_capital, 35000.0)
        self.assertIn("KAPITAL", (evidence or "").upper())
        self.assertIn("imfarr hdg beteiligungs gmbh", percentages)
        self.assertIn("jg gamma holding gmbh", percentages)
        self.assertAlmostEqual(percentages["imfarr hdg beteiligungs gmbh"], 93.9286, places=4)
        self.assertAlmostEqual(percentages["jg gamma holding gmbh"], 6.0714, places=4)

    def test_real_fmw_extract_parses_equal_shareholder_contributions_from_ocr_pdf(self):
        path = INPUT_FILES_DIR / "Firmenbuchauszug FMW.pdf"
        plan = main.route_uploaded_file(path.read_bytes(), path.name, fixture_content_type(path))
        segments = plan.segments

        share_capital, evidence = main.extract_share_capital(segments)
        contributions = main.extract_shareholder_contributions(segments)
        percentages = main.compute_share_percentages(share_capital, contributions)

        self.assertEqual(plan.pipeline, "vision")
        self.assertEqual(share_capital, 36000.0)
        self.assertIn("KAPITAL", (evidence or "").upper())
        self.assertEqual(len(contributions), 3)
        self.assertEqual(sorted(item["amount"] for item in contributions), [12000.0, 12000.0, 12000.0])
        self.assertEqual(sorted(round(value, 4) for value in percentages.values()), [33.3333, 33.3333, 33.3333])

    def test_real_firmenbuch_extract_post_processes_hubert_sponring_cap_table(self):
        path = INPUT_FILES_DIR / "Firmenbuchauszug_6c85_154350k_StichTag_.pdf"
        segments = main.extract_text_from_pdf(path.read_bytes(), path.name)

        final_output = FinalUBOResult(
            entities=[
                sample_entity(
                    entity_id="c1",
                    name="Hubert Sponring GmbH",
                    canonical_name="hubert sponring gmbh",
                    registration_number="FN 154350 k",
                    evidence_text="Hubert Sponring GmbH",
                ),
                sample_entity(
                    entity_id="p1",
                    entity_type="person",
                    name="Martin Sponring, geb. 14.08.1965",
                    canonical_name="martin sponring 1965 08 14",
                    jurisdiction=None,
                    evidence_text="Martin Sponring, geb. 14.08.1965",
                ),
                sample_entity(
                    entity_id="p2",
                    entity_type="person",
                    name="Gertraud Sponring, geb. 11.03.1966",
                    canonical_name="gertraud sponring 1966 03 11",
                    jurisdiction=None,
                    evidence_text="Gertraud Sponring, geb. 11.03.1966",
                ),
            ],
            relationships=[
                sample_relationship(
                    relationship_id="r1",
                    from_entity_name="Martin Sponring, geb. 14.08.1965",
                    to_entity_name="Hubert Sponring GmbH",
                    relationship_type="shareholder_of",
                    evidence_text="Martin Sponring, geb. 14.08.1965 ... EUR 34.626,23",
                    source_file=path.name,
                    page=2,
                ),
                sample_relationship(
                    relationship_id="r2",
                    from_entity_name="Gertraud Sponring, geb. 11.03.1966",
                    to_entity_name="Hubert Sponring GmbH",
                    relationship_type="shareholder_of",
                    evidence_text="Gertraud Sponring, geb. 11.03.1966 ... EUR 2.210,19",
                    source_file=path.name,
                    page=2,
                ),
                sample_relationship(
                    relationship_id="r3",
                    from_entity_name="Martin Sponring, geb. 14.08.1965",
                    to_entity_name="Hubert Sponring GmbH",
                    relationship_type="managing_director_of",
                    evidence_text="GESCHÄFTSFÜHRER/IN ... Martin Sponring, geb. 14.08.1965",
                    source_file=path.name,
                    page=2,
                ),
            ],
            ubo_analysis=UBOAnalysis(),
        )

        processed = main.post_process_final_output(final_output, segments, [])
        ownership_by_name = {
            relationship.from_entity_name: relationship.ownership_percent
            for relationship in processed.relationships
            if relationship.relationship_type == "owns"
        }

        self.assertAlmostEqual(ownership_by_name["Martin Sponring"], 94.0, places=2)
        self.assertAlmostEqual(ownership_by_name["Gertraud Sponring"], 6.0, places=2)
        self.assertEqual(processed.ubo_analysis.ubo_list[0].person_name, "Martin Sponring")
        self.assertAlmostEqual(processed.ubo_analysis.ubo_list[0].total_effective_ownership_percent, 94.0, places=2)

    def test_real_partnership_extract_recovers_partner_roles_without_ownership_percentages(self):
        path = INPUT_FILES_DIR / "FB_517945i_07112022.pdf"
        segments = main.extract_text_from_pdf(path.read_bytes(), path.name)
        entities = [
            sample_entity(
                entity_id="kg",
                name="MS SPIRIT HANDELS GmbH & Co KG",
                canonical_name="ms spirit handels gmbh co kg",
                registration_number="FN 517945 i",
                evidence_text="MS SPIRIT HANDELS GmbH & Co KG Kommanditgesellschaft",
            ),
            sample_entity(
                entity_id="gmbh",
                name="Three Rocks GmbH",
                canonical_name="three rocks gmbh",
                registration_number="FN 513963 d",
                evidence_text="Three Rocks GmbH",
            ),
            sample_entity(
                entity_id="p1",
                entity_type="person",
                name="Benedikt-Alexander Kragora, geb. 24.05.1985",
                canonical_name="benedikt alexander kragora 1985 05 24",
                jurisdiction=None,
                evidence_text="Benedikt-Alexander Kragora, geb. 24.05.1985",
            ),
            sample_entity(
                entity_id="p2",
                entity_type="person",
                name="Michael Hunoldt, geb. 27.05.1984",
                canonical_name="michael hunoldt 1984 05 27",
                jurisdiction=None,
                evidence_text="Michael Hunoldt, geb. 27.05.1984",
            ),
            sample_entity(
                entity_id="p3",
                entity_type="person",
                name="Stefan Hunoldt, geb. 02.02.1982",
                canonical_name="stefan hunoldt 1982 02 02",
                jurisdiction=None,
                evidence_text="Stefan Hunoldt, geb. 02.02.1982",
            ),
        ]

        recovered_relationships, notes = main.extract_partnership_role_relationships(segments, entities, [])
        rel_types = {(rel.from_entity_name, rel.relationship_type, rel.to_entity_name) for rel in recovered_relationships}

        self.assertEqual(main.target_structure_kind(entities, recovered_relationships, segments), "partnership")
        self.assertIn(("Three Rocks GmbH", "general_partner_of", "MS SPIRIT HANDELS GmbH & Co KG"), rel_types)
        self.assertIn(("Benedikt-Alexander Kragora, geb. 24.05.1985", "limited_partner_of", "MS SPIRIT HANDELS GmbH & Co KG"), rel_types)
        self.assertIn(("Michael Hunoldt, geb. 27.05.1984", "limited_partner_of", "MS SPIRIT HANDELS GmbH & Co KG"), rel_types)
        self.assertIn(("Stefan Hunoldt, geb. 02.02.1982", "limited_partner_of", "MS SPIRIT HANDELS GmbH & Co KG"), rel_types)
        self.assertTrue(notes)
        self.assertFalse(any(rel.ownership_percent is not None for rel in recovered_relationships))

    def test_real_meldebestaetigung_stays_person_document_without_ownership_signal(self):
        path = INPUT_FILES_DIR / "Meldebestaetigung2023-12-09T11_22_22.379.pdf"
        segments = main.extract_text_from_pdf(path.read_bytes(), path.name)
        combined_text = "\n".join(segment.text for segment in segments)

        self.assertIn("Familienname: Kausel", combined_text)
        self.assertIn("Vorname: Emanuel Matthias", combined_text)
        self.assertFalse(main.has_register_ownership_markers(combined_text))
        self.assertEqual(main.extract_shareholder_contributions(segments), [])


if __name__ == "__main__":
    unittest.main()
