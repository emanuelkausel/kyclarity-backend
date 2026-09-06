"""Synthetic regressions for document-local Austrian partnership identities."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from config.runtime import DocumentSegment, FileIngestionPlan
from services.parser_service import (
    find_matching_austrian_person_registry_number,
    parse_austrian_person_registry_entries,
)
from services.routing_service import build_deterministic_document_facts


def synthetic_segment(
    text: str,
    *,
    page: int = 1,
    document_id: str = "document-partnership-a",
) -> DocumentSegment:
    return DocumentSegment(
        source_file="synthetic-partnership-register.pdf",
        source_document_id=document_id,
        page=page,
        text=text,
        extraction_method="pdf_text",
    )


class PartnershipRegistrationBindingTests(unittest.TestCase):
    def test_general_partner_receives_its_exact_person_registry_fn(self):
        subject_segment = synthetic_segment(
            "FN 234567 b\n"
            "FIRMA\n"
            "1 Sample Trade GmbH & Co KG\n"
            "RECHTSFORM\n"
            "Kommanditgesellschaft",
            page=1,
        )
        role_and_identity_segment = synthetic_segment(
            "UNBESCHRÄNKT HAFTENDE GESELLSCHAFTERIN\n"
            "A Compass Verwaltungs GmbH\n"
            "1 vertritt seit 03.04.2099 selbständig\n"
            "PERSONEN\n"
            "A Compass Verwaltungs GmbH\n"
            "1 (FN 765432 c)\n"
            "B Sample Trade GmbH & Co KG\n"
            "2 (FN 234567 b)\n"
            "C Neighbour Beteiligungs GmbH\n"
            "3 (FN 987654 d)\n"
            "VOLLZUGSÜBERSICHT",
            page=2,
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[subject_segment, role_and_identity_segment],
            visual_pages=[],
            relevant_segments=[subject_segment, role_and_identity_segment],
            document_class="partnership_register",
            decision_trace=["synthetic partnership identity binding"],
            source_document_id=subject_segment.source_document_id,
            extraction_method=subject_segment.extraction_method,
        )

        result, sufficient, _notes = build_deterministic_document_facts(plan)
        registrations_by_name = {
            entity.name: entity.registration_number for entity in result.entities
        }

        self.assertTrue(sufficient)
        self.assertEqual(
            registrations_by_name["Compass Verwaltungs GmbH"],
            "FN 765432 c",
        )
        self.assertNotEqual(
            registrations_by_name["Compass Verwaltungs GmbH"],
            registrations_by_name["Sample Trade GmbH & Co KG"],
        )
        self.assertNotIn("Neighbour Beteiligungs GmbH", registrations_by_name)

    def test_binding_fails_closed_for_other_source_or_conflicting_fns(self):
        local_segment = synthetic_segment(
            "PERSONEN\n"
            "A Compass Verwaltungs GmbH\n"
            "1 (FN 111111 a)\n"
            "B Compass Verwaltungs GmbH\n"
            "2 (FN 222222 b)\n"
            "VOLLZUGSÜBERSICHT"
        )
        other_source_segment = synthetic_segment(
            "PERSONEN\n"
            "A Isolated Verwaltungs GmbH\n"
            "1 (FN 333333 c)\n"
            "VOLLZUGSÜBERSICHT",
            document_id="document-partnership-b",
        )
        entries = parse_austrian_person_registry_entries(
            [local_segment, other_source_segment]
        )

        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Compass Verwaltungs GmbH",
                source_document_id="document-partnership-a",
                source_file=local_segment.source_file,
                registry_entries=entries,
            )
        )
        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Isolated Verwaltungs GmbH",
                source_document_id="document-partnership-a",
                source_file=local_segment.source_file,
                registry_entries=entries,
            )
        )


if __name__ == "__main__":
    unittest.main()
