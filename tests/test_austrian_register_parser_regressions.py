"""Synthetic regressions for Austrian register identity, roles, and partnerships."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from config.runtime import DocumentSegment, FileIngestionPlan
from services.ingestion_service import classify_document_structure
from services.parser_service import (
    extract_registration_number,
    parse_company_status_details,
    parse_management_names,
    parse_register_address,
    parse_register_role_assignments,
    parse_register_subject_entity,
    parse_registered_seat,
)
from services.relationship_service import target_structure_kind
from services.routing_service import build_deterministic_document_facts


def synthetic_segment(
    text: str, *, page: int = 1, document_id: str = "document-at-1"
) -> DocumentSegment:
    return DocumentSegment(
        source_file="synthetic-register.pdf",
        source_document_id=document_id,
        page=page,
        text=text,
        extraction_method="pdf_text",
    )


class AustrianRegisterParserRegressions(unittest.TestCase):
    def test_fn_requires_final_letter_and_does_not_borrow_later_company_number(self):
        self.assertEqual(
            extract_registration_number("Firmenbuchnummer FN610002Z"), "FN 610002 z"
        )
        self.assertIsNone(extract_registration_number("Firmenbuchnummer FN 6100022"))

        segment = synthetic_segment(
            "FN 6100022\n"
            "FIRMA\n"
            "1 Sample Current GmbH\n"
            "RECHTSFORM\n"
            "Gesellschaft mit beschränkter Haftung\n"
            "GESELLSCHAFTER/IN\n"
            "A Historic Sample GmbH FN 123456 a"
        )
        subject = parse_register_subject_entity([segment])

        self.assertIsNotNone(subject)
        self.assertEqual(subject.name, "Sample Current GmbH")
        self.assertIsNone(subject.registration_number)
        self.assertEqual(subject.confidence, "low")

    def test_role_blocks_are_bounded_and_wired_to_distinct_relationship_types(self):
        segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Sample Operations GmbH\n"
            "GESCHÄFTSFÜHRER/IN (handelsrechtlich)\n"
            "A Nemat Example, geb. 01.01.1980\n"
            "1 vertritt seit 02.02.2020 selbständig\n"
            "MASSEVERWALTER/IN\n"
            "I Dr. Stephan Example\n"
            "STELLVERTRETER/IN\n"
            "J Dr. Katharina Sample\n"
            "REVISIONSSTELLE\n"
            "Audit Sample GmbH\n"
            "ZWECK\n"
            "Synthetischer Zwecktext, den die Geschäftsführung für das Testunternehmen festlegt."
        )

        assignments = parse_register_role_assignments([segment])
        roles_by_name = {
            assignment["name"]: assignment["role"] for assignment in assignments
        }
        self.assertEqual(roles_by_name["Nemat Example"], "managing_director")
        self.assertEqual(roles_by_name["Stephan Example"], "insolvency_administrator")
        self.assertEqual(
            roles_by_name["Katharina Sample"], "deputy_insolvency_administrator"
        )
        self.assertEqual(roles_by_name["Audit Sample GmbH"], "auditor")
        self.assertEqual(
            [name for name, _evidence, _page in parse_management_names([segment])],
            ["Nemat Example"],
        )

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic Austrian role blocks"],
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        relationship_types = {
            (relationship.from_entity_name, relationship.relationship_type)
            for relationship in result.relationships
        }
        self.assertIn(("Nemat Example", "managing_director_of"), relationship_types)
        self.assertIn(
            ("Stephan Example", "insolvency_administrator_of"), relationship_types
        )
        self.assertIn(
            ("Katharina Sample", "deputy_insolvency_administrator_of"),
            relationship_types,
        )
        self.assertIn(("Audit Sample GmbH", "auditor_of"), relationship_types)
        self.assertFalse(
            any("gelegen erachtet" in source for source, _role in relationship_types)
        )
        self.assertTrue(
            all(
                relationship.source_document_id == "document-at-1"
                for relationship in result.relationships
            )
        )

    def test_registered_seat_and_explicit_status_events_remain_distinct_from_address(
        self,
    ):
        segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Sample Operations GmbH\n"
            "SITZ in\n"
            "1 politische Gemeinde Wien\n"
            "GESCHÄFTSANSCHRIFT\n"
            "1 Samplegasse 5, 1010 Wien\n"
            "INSOLVENZ\n"
            "41 Eröffnung des Sanierungsverfahrens ohne Eigenverwaltung am 10.01.2025\n"
            "42 Änderung der Bezeichnung von Sanierungs- in Konkursverfahren am 20.01.2025\n"
            "AUFLÖSUNG\n"
            "41 Die Gesellschaft ist im synthetischen Testfall infolge Eröffnung des Insolvenzverfahrens aufgelöst."
        )

        seat = parse_registered_seat([segment])
        statuses = parse_company_status_details([segment])
        self.assertEqual(seat["seat"], "Wien")
        self.assertEqual(
            {item["status"] for item in statuses},
            {"restructuring_without_self_administration", "bankruptcy", "dissolved"},
        )
        dates_by_status = {item["status"]: item["event_date"] for item in statuses}
        self.assertEqual(
            dates_by_status["restructuring_without_self_administration"], "10.01.2025"
        )
        self.assertEqual(dates_by_status["bankruptcy"], "20.01.2025")
        self.assertIsNone(dates_by_status["dissolved"])

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic Austrian seat and status"],
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)
        subject = next(
            entity
            for entity in result.entities
            if entity.name == "Sample Operations GmbH"
        )

        self.assertTrue(sufficient)
        self.assertEqual(subject.registered_seat, "Wien")
        self.assertEqual(subject.registered_address, "Samplegasse 5, 1010 Wien")
        self.assertEqual(subject.status, "bankruptcy")
        self.assertEqual(len(subject.status_details.events), 3)
        self.assertTrue(
            any(
                rel.relationship_type == "registered_seat"
                for rel in result.relationships
            )
        )

    def test_historical_kg_reference_does_not_change_current_gmbh_classification(self):
        capital_segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Sample Operations GmbH\n"
            "RECHTSFORM\n"
            "Gesellschaft mit beschränkter Haftung\n"
            "GESCHÄFTSZWEIG\n"
            "Fortführung des Betriebs der Historic Sample GmbH & Co KG"
        )
        capital_subject = parse_register_subject_entity([capital_segment])
        self.assertEqual(
            target_structure_kind([capital_subject], [], [capital_segment]),
            "capital_company",
        )

        document_class, _reasons = classify_document_structure(
            filename="synthetic-register.pdf",
            pipeline="text",
            segments=[capital_segment],
            visual_pages=[],
        )
        self.assertEqual(document_class, "corporate_register_excerpt")

        partnership_segment = synthetic_segment(
            "FN 234567 b\n"
            "FIRMA\n"
            "1 Sample Trade GmbH & Co KG\n"
            "RECHTSFORM\n"
            "Kommanditgesellschaft"
        )
        partnership_subject = parse_register_subject_entity([partnership_segment])
        self.assertEqual(
            target_structure_kind([partnership_subject], [], [partnership_segment]),
            "partnership",
        )

    def test_partnership_edges_preserve_segment_provenance_and_haftsumme(self):
        subject_segment = synthetic_segment(
            "FN 234567 b\n"
            "FIRMA\n"
            "1 Sample Trade GmbH & Co KG\n"
            "RECHTSFORM\n"
            "Kommanditgesellschaft",
            page=1,
        )
        role_segment = synthetic_segment(
            "UNBESCHRÄNKT HAFTENDE GESELLSCHAFTERIN\n"
            "A Compass Verwaltungs GmbH\n"
            "1 vertritt seit 03.04.2099 selbständig\n"
            "KOMMANDITIST/IN HAFTSUMME\n"
            "B Morgan Reed, geb. 02.02.1988\n"
            "1 ................................ EUR 80",
            page=2,
        )
        unrelated_segment = synthetic_segment(
            "KOMMANDITIST/IN HAFTSUMME\nC Unrelated Example\n1 EUR 900",
            page=3,
            document_id="document-other",
        )
        address_probe = synthetic_segment(
            "GESCHÄFTSANSCHRIFT\n"
            "Beispielweg 1, 1000 Musterstadt\n"
            "UNBESCHRÄNKT HAFTENDE GESELLSCHAFTERIN\n"
            "A Compass Verwaltungs GmbH"
        )
        self.assertEqual(
            parse_register_address([address_probe])[0],
            "Beispielweg 1, 1000 Musterstadt",
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[subject_segment, role_segment, unrelated_segment],
            visual_pages=[],
            relevant_segments=[subject_segment, role_segment],
            document_class="partnership_register",
            decision_trace=["synthetic partnership register"],
            source_document_id=subject_segment.source_document_id,
            extraction_method=subject_segment.extraction_method,
        )

        result, sufficient, notes = build_deterministic_document_facts(plan)
        partners = {
            relationship.from_entity_name: relationship
            for relationship in result.relationships
        }
        limited_partner = partners["Morgan Reed, geb. 02.02.1988"]

        self.assertTrue(sufficient)
        self.assertNotIn("Unrelated Example", partners)
        self.assertEqual(limited_partner.relationship_type, "limited_partner_of")
        self.assertIsNone(limited_partner.ownership_percent)
        self.assertEqual(limited_partner.amount, 80.0)
        self.assertEqual(limited_partner.currency, "EUR")
        self.assertEqual(limited_partner.amount_kind, "liability_amount")
        self.assertEqual(limited_partner.source_file, "synthetic-register.pdf")
        self.assertEqual(limited_partner.source_document_id, "document-at-1")
        self.assertEqual(limited_partner.page, 2)
        self.assertEqual(limited_partner.extraction_method, "pdf_text")
        self.assertEqual(
            limited_partner.evidence_references[0].source_document_id, "document-at-1"
        )
        self.assertTrue(
            any("not converted into ownership percentages" in note for note in notes)
        )


if __name__ == "__main__":
    unittest.main()
