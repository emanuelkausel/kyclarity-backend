"""Synthetic regressions for Austrian register identity, roles, and partnerships."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from api.response_schemas import ExtractionResultContract
from config.runtime import DocumentSegment, FileIngestionPlan
from services.ingestion_service import classify_document_structure
from services.document_metadata import build_document_metadata
from services.parser_service import (
    extract_registration_number,
    parse_austrian_person_registry_entries,
    parse_company_status_details,
    parse_management_names,
    parse_register_address,
    parse_register_role_assignments,
    parse_register_subject_entity,
    parse_registered_seat,
)
from services.relationship_service import target_structure_kind
from services.routing_service import build_deterministic_document_facts
from schemas import Entity, FinalUBOResult, UBOAnalysis
from services.postprocess_service import _is_organigram_like_document, build_response_payload
from services.ubo_service import build_ubo_analysis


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
    def test_wrapped_joint_signature_preserves_each_director(self):
        names = ["Anna Beispiel", "Berta Beispiel", "Clara Beispiel"]
        rows = [
            f"{marker} {name}, geb. 01.01.1970\n"
            "6 vertritt seit 01.02.2016 gemeinsam mit\n"
            "einem weiteren Geschäftsführer"
            for marker, name in zip("ABD", names)
        ]
        segment = synthetic_segment("\n".join([
            "GESCHÄFTSFÜHRER/IN (handelsrechtlich)", *rows,
            "GESELLSCHAFTER/IN", "E Daniel Beispiel",
        ]))
        roles = parse_register_role_assignments([segment])
        self.assertEqual([(r["name"], r["role"]) for r in roles],
                         [(name, "managing_director") for name in names])
        for role in roles:
            self.assertIn("einem weiteren Geschäftsführer", role["evidence_text"])

    def test_dense_register_table_preserves_ownership_graph(self):
        relationships = [
            SimpleNamespace(relationship_type=kind)
            for kind in ("owns", "managing_director_of") * 3
        ]
        segment = synthetic_segment("GESELLSCHAFTER/IN   STAMMEINLAGE   HIERAUF GELEISTET")
        self.assertFalse(_is_organigram_like_document([segment], relationships))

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

    def test_history_boundary_keeps_current_role_and_blocks_later_role_pages(self):
        current_segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Synthetic Role Target GmbH\n"
            "GESCHÄFTSFÜHRER/IN\n"
            "A Current Example\n"
            "1 vertritt seit 02.02.2024 selbständig\n"
            "PERSONEN\n"
            "B Current Holdings Synthetic GmbH\n"
            "2 (FN 654321 b)",
            page=1,
        )
        history_boundary = synthetic_segment(
            "VOLLZUGSÜBERSICHT\nHISTORIE",
            page=2,
        )
        historical_role_segment = synthetic_segment(
            "GESCHÄFTSFÜHRER/IN\n"
            "C Former Example\n"
            "3 gelöscht am 01.01.2023",
            page=3,
        )
        segments = [current_segment, history_boundary, historical_role_segment]
        next_document_role = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 222222 b\n"
            "FIRMA\n"
            "1 Independent Synthetic Target GmbH\n"
            "GESCHÄFTSFÜHRER/IN\n"
            "A Independent Current Example\n"
            "1 vertritt seit 03.03.2025 selbständig\n"
            "PERSONEN",
            document_id="document-at-2",
        )

        assignments = parse_register_role_assignments(segments)
        self.assertEqual(
            [(item["name"], item["role"]) for item in assignments],
            [("Current Example", "managing_director")],
        )
        self.assertEqual(
            [
                (item["name"], item["source_document_id"])
                for item in parse_register_role_assignments(
                    [*segments, next_document_role]
                )
            ],
            [
                ("Current Example", "document-at-1"),
                ("Independent Current Example", "document-at-2"),
            ],
        )
        self.assertEqual(
            {
                (item["name"], item["registration_number"])
                for item in parse_austrian_person_registry_entries(segments)
            },
            {("Current Holdings Synthetic GmbH", "FN 654321 b")},
        )

        plan = FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic current role before register history"],
            source_document_id=current_segment.source_document_id,
            extraction_method=current_segment.extraction_method,
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)
        management_edges = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type == "managing_director_of"
        ]
        analysis = build_ubo_analysis(
            result.entities,
            result.relationships,
            None,
            None,
            [],
        )

        self.assertTrue(sufficient)
        self.assertEqual(
            [relationship.from_entity_name for relationship in management_edges],
            ["Current Example"],
        )
        self.assertEqual(
            [candidate.person_name for candidate in analysis.fallback_candidates],
            ["Current Example"],
        )
        self.assertNotIn(
            "Former Example",
            {entity.name for entity in result.entities},
        )

    def test_explicit_deleted_role_row_is_discarded_before_next_current_row(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Synthetic Role Target GmbH\n"
            "GESCHÄFTSFÜHRER/IN\n"
            "A Former Example\n"
            "1 gelöscht am 01.01.2023\n"
            "B Current Example\n"
            "2 vertritt seit 02.02.2024 selbständig\n"
            "PERSONEN"
        )

        self.assertEqual(
            [item["name"] for item in parse_register_role_assignments([segment])],
            ["Current Example"],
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
            dates_by_status["restructuring_without_self_administration"], "2025-01-10"
        )
        self.assertEqual(dates_by_status["bankruptcy"], "2025-01-20")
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

    def test_liechtenstein_grid_seat_is_bound_to_the_subject_company(self):
        segment = synthetic_segment(
            "ÖFFENTLICHKEITSREGISTER LIECHTENSTEIN\n"
            "Registernummer | Rechtsnatur | Eintragung\n"
            "FL-0000.111.222-3 | Gesellschaft mit beschränkter Haftung | 01.03.2030\n"
            "Firma | Sitz\n"
            "| Nordlicht Energie Synthetic GmbH | Beispielort |"
        )

        seat = parse_registered_seat(
            [segment],
            subject_name="Nordlicht Energie Synthetic GmbH",
        )

        self.assertIsNotNone(seat)
        self.assertEqual(seat["seat"], "Beispielort")
        self.assertIsNone(
            parse_registered_seat(
                [segment],
                subject_name="Andere Synthetic GmbH",
            )
        )

    def test_liechtenstein_grid_seat_ignores_terminal_numeric_cell_reference(self):
        segment = synthetic_segment(
            "ÖFFENTLICHKEITSREGISTER LIECHTENSTEIN\n"
            "Registernummer | Rechtsnatur | Eintragung\n"
            "FL-0000.111.222-3 | Gesellschaft mit beschränkter Haftung | 01.03.2030\n"
            "Firma | Sitz\n"
            "| Meridian 2 Logistics Synthetic GmbH 7 | Musterort |"
        )

        seat = parse_registered_seat(
            [segment],
            subject_name="Meridian 2 Logistics Synthetic GmbH",
        )

        self.assertIsNotNone(seat)
        self.assertEqual(seat["seat"], "Musterort")
        self.assertIsNone(
            parse_registered_seat(
                [segment],
                subject_name="Andere Synthetic GmbH",
            )
        )

    def test_preceding_court_decisions_bind_once_to_their_local_status_event(self):
        segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Sample Operations GmbH\n"
            "INSOLVENZ\n"
            "41 Beschluss vom 10.02.2030\n"
            "Eröffnung des Sanierungsverfahrens ohne Eigenverwaltung\n"
            "42 Beschluss vom 20.03.2030\n"
            "Änderung der Bezeichnung von Sanierungs- in Konkursverfahren\n"
            "AUFLÖSUNG\n"
            "Die Gesellschaft ist infolge Eröffnung des Insolvenzverfahrens aufgelöst."
        )

        statuses = parse_company_status_details([segment])
        dates_by_status = {item["status"]: item["event_date"] for item in statuses}

        self.assertEqual(
            dates_by_status["restructuring_without_self_administration"],
            "2030-02-10",
        )
        self.assertEqual(dates_by_status["bankruptcy"], "2030-03-20")
        self.assertIsNone(dates_by_status["dissolved"])

    def test_court_named_decisions_are_status_block_boundaries(self):
        segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Synthetic Status Target GmbH\n"
            "INSOLVENZ\n"
            "41 Beschluss des synthetischen Handelsgerichts vom 10.02.2030\n"
            "Eröffnung des Sanierungsverfahrens\n"
            "ohne Eigenverwaltung\n"
            "42 Beschluss des synthetischen Handelsgerichts vom 20.03.2030\n"
            "Änderung der Bezeichnung von Sanierungs- in Konkursverfahren"
        )

        statuses = parse_company_status_details([segment])
        dates_by_status = {item["status"]: item["event_date"] for item in statuses}

        self.assertEqual(
            dates_by_status["restructuring_without_self_administration"],
            "2030-02-10",
        )
        self.assertEqual(dates_by_status["bankruptcy"], "2030-03-20")

    def test_public_status_event_dates_are_normalized_before_contract_validation(self):
        company = Entity(
            entity_id="synthetic-status-company",
            entity_type="company",
            name="Synthetic Status Target GmbH",
            canonical_name="synthetic status target gmbh",
            status="active",
            status_details={
                "events": [
                    {
                        "status_type": "register",
                        "status": "active",
                        "event_date": "10.02.2030",
                        "source_document_id": "document_0001",
                        "source_file": "synthetic-status.txt",
                        "page": 1,
                        "evidence_text": "Synthetic explicit status event.",
                        "confidence": "high",
                    },
                    {
                        "status_type": "register",
                        "status": "active",
                        "event_date": "31.02.2030",
                        "source_document_id": "document_0001",
                        "source_file": "synthetic-status.txt",
                        "page": 1,
                        "evidence_text": "Synthetic explicit status event.",
                        "confidence": "high",
                    },
                ],
                "observed_statuses": ["active"],
                "status_conflict": False,
                "status_resolution": "active",
            },
            source_document_id="document_0001",
            source_file="synthetic-status.txt",
            page=1,
            evidence_text="Synthetic company status.",
            extraction_method="deterministic_parser",
            evidence_references=[
                {
                    "source_document_id": "document_0001",
                    "source_file": "synthetic-status.txt",
                    "page": 1,
                    "evidence_text": "Synthetic explicit status event.",
                    "extraction_method": "deterministic_parser",
                    "provenance_type": "source",
                }
            ],
            confidence="high",
        )
        graph_payload = build_response_payload(
            FinalUBOResult(
                entities=[company],
                relationships=[],
                ubo_analysis=UBOAnalysis(target_entity=company.name),
            ),
            public_id_key=b"synthetic-status-date-key",
        )
        target_entity_id = graph_payload["graph"]["target_entity_id"]
        graph_payload["targets"] = [
            {
                "target_entity_id": target_entity_id,
                "target_scope_id": target_entity_id,
                "source_document_ids": ["document_0001"],
                "entities": graph_payload["entities"],
                "relationships": graph_payload["relationships"],
                "graph": graph_payload["graph"],
                "ubo_analysis": graph_payload["ubo_analysis"],
                "quality": graph_payload["quality"],
            }
        ]
        graph_payload["documents"] = [
            {
                "source_document_id": "document_0001",
                "target_entity_ids": [target_entity_id],
                "target_scope_ids": [target_entity_id],
            }
        ]
        graph_payload["dossier"] = {
            "source_document_ids": ["document_0001"],
            "target_entity_ids": [target_entity_id],
            "target_scope_ids": [target_entity_id],
            "target_count": 1,
            "entity_count": len(graph_payload["entities"]),
            "relationship_count": len(graph_payload["relationships"]),
        }
        validated = ExtractionResultContract.model_validate(
            {
                **graph_payload,
                "document_result_type": "corporate",
                "corporate_result": graph_payload,
            }
        )

        events = validated.corporate_result.entities[0].status_details.events
        self.assertEqual(events[0].event_date, "2030-02-10")
        self.assertIsNone(events[1].event_date)

    def test_person_registry_company_fns_bind_only_to_matching_shareholders(self):
        segment = synthetic_segment(
            "FN 123456 a\n"
            "FIRMA\n"
            "1 Sample Operations GmbH\n"
            "STAMMKAPITAL EUR 35.000,00\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
            "A Northwind Holdings Synthetic GmbH EUR 32.875,00 EUR 32.875,00\n"
            "B Meridian Ventures Synthetic GmbH EUR 2.125,00 EUR 2.125,00\n"
            "SUMMEN EUR 35.000,00 EUR 35.000,00\n"
            "PERSONEN\n"
            "A Northwind Holdings Synthetic GmbH\n"
            "1 (FN 101 a)\n"
            "B Meridian Ventures Synthetic GmbH\n"
            "2 (FN 202 b)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT"
        )

        registry_entries = parse_austrian_person_registry_entries([segment])
        self.assertEqual(
            {(item["name"], item["registration_number"]) for item in registry_entries},
            {
                ("Northwind Holdings Synthetic GmbH", "FN 101 a"),
                ("Meridian Ventures Synthetic GmbH", "FN 202 b"),
            },
        )

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic Austrian PERSONEN binding"],
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)
        registrations_by_name = {
            entity.name: entity.registration_number for entity in result.entities
        }

        self.assertTrue(sufficient)
        self.assertEqual(
            registrations_by_name["Northwind Holdings Synthetic GmbH"],
            "FN 101 a",
        )
        self.assertEqual(
            registrations_by_name["Meridian Ventures Synthetic GmbH"],
            "FN 202 b",
        )
        self.assertNotIn("Morgan Example", registrations_by_name)

    def test_conflicting_person_registry_fns_fail_closed(self):
        segment = synthetic_segment(
            "PERSONEN\n"
            "A Northwind Holdings Synthetic GmbH\n"
            "1 (FN 111111 a)\n"
            "2 (FN 222222 b)\n"
            "VOLLZUGSÜBERSICHT"
        )

        self.assertEqual(parse_austrian_person_registry_entries([segment]), [])

    def test_person_registry_row_cannot_borrow_fn_after_history_boundary(self):
        historical_tail = synthetic_segment(
            "PERSONEN\n"
            "A Northwind Holdings Synthetic GmbH\n"
            "HISTORIE\n"
            "Firmenbuchnummer FN 999999 z"
        )
        independent_document = synthetic_segment(
            "PERSONEN\n"
            "A Meridian Holdings Synthetic GmbH\n"
            "1 (FN 222222 b)\n"
            "VOLLZUGSÜBERSICHT",
            document_id="document-at-2",
        )

        self.assertEqual(
            [
                (item["name"], item["registration_number"])
                for item in parse_austrian_person_registry_entries(
                    [historical_tail, independent_document]
                )
            ],
            [("Meridian Holdings Synthetic GmbH", "FN 222222 b")],
        )

    def test_formation_deed_classification_precedes_register_markers(self):
        segment = synthetic_segment(
            "ERRICHTUNGSERKLÄRUNG\n"
            "Die Firma der Gesellschaft lautet Aurora Beratung Synthetic GmbH.\n"
            "Das Stammkapital beträgt EUR 35.000,00.\n"
            "Alleingesellschafterin ist Morgan Example."
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic-formation-deed.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "formation_deed")
        self.assertIn("formation-deed terminology detected", reasons)

    def test_decomposed_unicode_formation_filename_is_classified_as_deed(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FIRMA\nSynthetic Formation Target GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung"
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic Errichtungserkla\u0308rung vom 01.02.2030.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "formation_deed")
        self.assertIn("formation-deed terminology detected", reasons)

    def test_legacy_ascii_sanitized_formation_filename_is_classified_as_deed(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FIRMA\nSynthetic Formation Target GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung"
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic_Errichtungserkla_rung_vom_01.02.2030.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "formation_deed")
        self.assertIn("formation-deed terminology detected", reasons)

    def test_legacy_filename_carries_formation_semantics_through_parser_and_metadata(self):
        source_file = "synthetic_Errichtungserkla_rung_vom_01.02.2030.pdf"
        segment = DocumentSegment(
            source_file=source_file,
            source_document_id="document-at-formation",
            page=1,
            extraction_method="pdf_text",
            text=(
                "FIRMENBUCH\nFIRMA\nSynthetic Formation Target GmbH\n"
                "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
                "Die Firma der Gesellschaft lautet Synthetic Formation Target GmbH.\n"
                "Das Stammkapital beträgt EUR 35.000,00.\n"
                "Alleingesellschafterin ist Morgan Example und übernimmt die gesamte "
                "Stammeinlage von EUR 35.000,00; hierauf geleistet EUR 10.000,00."
            ),
        )
        document_class, _reasons = classify_document_structure(
            filename=source_file,
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            relevant_segments=[segment],
            visual_pages=[],
            document_class=document_class,
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )

        result, sufficient, _notes = build_deterministic_document_facts(plan)
        ownerships = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type == "owns"
        ]
        metadata = build_document_metadata(
            document_class=document_class,
            segments=[segment],
            source_file=source_file,
        )

        self.assertTrue(sufficient)
        self.assertEqual(document_class, "formation_deed")
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(ownerships[0].from_entity_name, "Morgan Example")
        self.assertEqual(ownerships[0].ownership_percent, 100.0)
        self.assertEqual(ownerships[0].amount, 35000.0)
        self.assertEqual(ownerships[0].paid_amount, 10000.0)
        self.assertEqual(metadata["issued_at"], "2030-02-01")
        self.assertEqual(metadata["as_of_date"], "2030-02-01")
        self.assertTrue(metadata["is_historical"])

    def test_company_agreement_heading_with_formation_clause_is_historical(self):
        segment = synthetic_segment(
            "GESELLSCHAFTSVERTRAG\n"
            "Die Firma der Gesellschaft lautet Polarstern Synthetic GmbH.\n"
            "Das Stammkapital beträgt EUR 20.000,00."
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic-corporate-document.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "formation_deed")
        self.assertIn("formation-deed terminology detected", reasons)

    def test_late_company_agreement_history_row_does_not_reclassify_register(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\nPolarstern Synthetic GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
            "VOLLZUGSÜBERSICHT\nGesellschaftsvertrag vom 01.01.2020"
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic-register.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "corporate_register_excerpt")
        self.assertIn("commercial register headings detected", reasons)

    def test_notarial_formation_history_row_does_not_reclassify_current_register(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\n1 Aurora Synthetic GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE\n"
            "A Current Owner Synthetic GmbH EUR 10.000,00\n"
            "VOLLZUGSÜBERSICHT\n"
            "Gesellschaftsvertrag laut Notariatsakt vom 01.01.2020"
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic-current-register.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "corporate_register_excerpt")
        self.assertIn("commercial register headings detected", reasons)

    def test_current_register_late_formation_history_does_not_emit_formation_owner(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\n1 Synthetic Target GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
            "KAPITAL\nEUR 10.000,00\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
            "A Current Synthetic Person EUR 10.000,00 EUR 10.000,00\n"
            "VOLLZUGSÜBERSICHT\n"
            "Gesellschaftsvertrag vom 01.01.2020\n"
            "Alleingesellschafterin ist Morgan Example und übernimmt die gesamte "
            "Stammeinlage von EUR 10.000,00"
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic current register with history row"],
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )

        result, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(
            {
                relationship.from_entity_name
                for relationship in result.relationships
                if relationship.relationship_type == "owns"
            },
            {"Current Synthetic Person"},
        )

    def test_true_formation_document_still_emits_formation_owner(self):
        segment = synthetic_segment(
            "ERRICHTUNGSERKLÄRUNG\n"
            "Die Firma der Gesellschaft lautet Synthetic Formation Target GmbH.\n"
            "Das Stammkapital beträgt EUR 10.000,00.\n"
            "Alleingesellschafterin ist Morgan Example und übernimmt die gesamte "
            "Stammeinlage von EUR 10.000,00"
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="formation_deed",
            decision_trace=["synthetic formation document"],
            source_document_id=segment.source_document_id,
            extraction_method=segment.extraction_method,
        )

        result, sufficient, _notes = build_deterministic_document_facts(plan)
        ownerships = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type == "owns"
        ]

        self.assertTrue(sufficient)
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(ownerships[0].from_entity_name, "Morgan Example")
        self.assertEqual(ownerships[0].ownership_percent, 100.0)

    def test_full_register_excerpt_is_not_reclassified_by_its_shareholder_section(self):
        segment = synthetic_segment(
            "FIRMENBUCH\n"
            "FN 123456 a\n"
            "FIRMA\nSample Operations GmbH\n"
            "RECHTSFORM\nGesellschaft mit beschränkter Haftung\n"
            "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
            "A Northwind Holdings Synthetic GmbH EUR 7.500,00 EUR 7.500,00\n"
            "B Morgan Example EUR 2.500,00 EUR 2.500,00"
        )

        document_class, reasons = classify_document_structure(
            filename="synthetic-register.pdf",
            pipeline="text",
            segments=[segment],
            visual_pages=[],
        )

        self.assertEqual(document_class, "corporate_register_excerpt")
        self.assertIn("commercial register headings detected", reasons)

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
