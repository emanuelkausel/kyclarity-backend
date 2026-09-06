"""Focused privacy-safe regressions for deed and LI register sections."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import io
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from api.dependencies import require_extract_access
from api.response_schemas import ExtractionResultContract
from api.routes_extract import router as extract_router
from config.runtime import DocumentSegment, FileIngestionPlan
from parsers.corporate_sections import (
    is_plausible_person_name,
    normalize_person_name,
    parse_formation_deed_authorizations,
    parse_formation_deed_notarial_actors,
    parse_formation_deed_notarial_venue_organizations,
    parse_formation_deed_ownerships,
    parse_liechtenstein_ownerships,
    parse_liechtenstein_role_assignments,
)
from schemas import FinalUBOResult, UBOAnalysis
from services.extraction_service import extract
from services.postprocess_service import post_process_final_output
from services.routing_service import build_deterministic_document_facts


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "phase2_golden"


def fixture_segment(filename: str, document_id: str) -> DocumentSegment:
    return DocumentSegment(
        source_file=filename,
        source_document_id=document_id,
        page=1,
        text=(FIXTURE_DIR / filename).read_text(encoding="utf-8"),
    )


def fixture_plan(filename: str, document_id: str, document_class: str) -> FileIngestionPlan:
    segment = fixture_segment(filename, document_id)
    segment.extraction_method = "native_text"
    return FileIngestionPlan(
        pipeline="text",
        segments=[segment],
        visual_pages=[],
        relevant_segments=[segment],
        document_class=document_class,
        decision_trace=["synthetic phase-2 regression fixture"],
        source_document_id=document_id,
        extraction_method="native_text",
    )


class CorporateSectionParserTests(unittest.TestCase):
    def assert_complete_provenance(self, result, document_id: str, filename: str):
        for fact in [*result.entities, *result.relationships]:
            self.assertEqual(fact.source_document_id, document_id)
            self.assertEqual(fact.source_file, filename)
            self.assertEqual(fact.page, 1)
            self.assertTrue(fact.evidence_text)
            self.assertLessEqual(len(fact.evidence_text), 800)
            self.assertTrue(fact.extraction_method)

    def test_formation_deed_keeps_sole_holder_and_poa_semantically_separate(self):
        segment = fixture_segment("at_sole_owner_deed.txt", "document_deed")

        owners = parse_formation_deed_ownerships([segment])
        roles = parse_formation_deed_authorizations([segment])

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Jona Beispiel")
        self.assertEqual(owners[0].amount, Decimal("35000.00"))
        self.assertEqual(owners[0].paid_amount, Decimal("10000.00"))
        self.assertEqual(owners[0].currency, "EUR")
        self.assertEqual(owners[0].ownership_percent, Decimal("100"))
        self.assertEqual(owners[0].source_document_id, "document_deed")
        self.assertEqual(owners[0].page, 1)

        self.assertEqual(len(roles), 1)
        self.assertEqual(roles[0].name, "Jakob Muster")
        self.assertEqual(roles[0].relationship_type, "authorized_representative_of")
        self.assertNotIn("Kanzleianschrift", roles[0].evidence_text)
        self.assertNotEqual(roles[0].name, owners[0].name)

    def test_formation_deed_conflicting_sole_holder_claims_fail_closed(self):
        segment = DocumentSegment(
            source_file="contradictory_deed.txt",
            source_document_id="document_conflict",
            page=1,
            text=(
                "ERRICHTUNGSERKLÄRUNG. "
                "Herr Mag. Alex Beispiel übernimmt die gesamte Stammeinlage. "
                "Frau Dr. Casey Muster übernimmt die gesamte Stammeinlage."
            ),
        )

        self.assertEqual(parse_formation_deed_ownerships([segment]), [])

    def test_formation_action_must_govern_capital_and_ownership_is_required_for_sufficiency(self):
        unrelated_action = DocumentSegment(
            source_file="synthetic-unrelated-formation-action.txt",
            source_document_id="document_unrelated_formation_action",
            page=1,
            text=(
                "ERRICHTUNGSERKLÄRUNG. "
                "Die Firma der Gesellschaft lautet Aurora Synthetic GmbH. "
                "Der Sitz der Gesellschaft ist Musterort. "
                "Herr Morgan Example übernimmt die Anmeldung. "
                "Die gesamte Stammeinlage beträgt EUR 35.000,00."
            ),
            extraction_method="native_text",
        )
        unrelated_plan = FileIngestionPlan(
            pipeline="text",
            segments=[unrelated_action],
            visual_pages=[],
            relevant_segments=[unrelated_action],
            document_class="formation_deed",
            decision_trace=["synthetic unrelated formation action"],
            source_document_id=unrelated_action.source_document_id,
            extraction_method="native_text",
        )

        self.assertEqual(parse_formation_deed_ownerships([unrelated_action]), [])
        unrelated_result, unrelated_sufficient, unrelated_notes = (
            build_deterministic_document_facts(unrelated_plan)
        )
        self.assertFalse(unrelated_sufficient)
        self.assertFalse(
            any(
                relationship.relationship_type in {"owns", "shareholder_of"}
                for relationship in unrelated_result.relationships
            )
        )
        self.assertIn(
            "parser_formation: subject entity found but no explicit ownership extracted",
            unrelated_notes,
        )

        explicit_owner = DocumentSegment(
            source_file="synthetic-explicit-formation-owner.txt",
            source_document_id="document_explicit_formation_owner",
            page=1,
            text=(
                "ERRICHTUNGSERKLÄRUNG. "
                "Die Firma der Gesellschaft lautet Aurora Synthetic GmbH. "
                "Der Sitz der Gesellschaft ist Musterort. "
                "Alleingesellschafterin ist Taylor Example und übernimmt die gesamte "
                "Stammeinlage von EUR 35.000,00."
            ),
            extraction_method="native_text",
        )
        explicit_plan = FileIngestionPlan(
            pipeline="text",
            segments=[explicit_owner],
            visual_pages=[],
            relevant_segments=[explicit_owner],
            document_class="formation_deed",
            decision_trace=["synthetic explicit formation owner"],
            source_document_id=explicit_owner.source_document_id,
            extraction_method="native_text",
        )

        explicit_result, explicit_sufficient, _explicit_notes = (
            build_deterministic_document_facts(explicit_plan)
        )
        self.assertTrue(explicit_sufficient)
        self.assertEqual(
            [
                relationship.from_entity_name
                for relationship in explicit_result.relationships
                if relationship.relationship_type in {"owns", "shareholder_of"}
            ],
            ["Taylor Example"],
        )

    def test_formation_deed_reconciles_subscription_payment_and_privileged_amount(self):
        common = {
            "source_file": "synthetic-formation-capital.txt",
            "source_document_id": "document_formation_capital",
            "extraction_method": "native_text",
        }
        segments = [
            DocumentSegment(
                page=1,
                text=(
                    "ERRICHTUNGSERKLÄRUNG\n"
                    "Die Firma der Gesellschaft lautet Aurora Beratung Synthetic GmbH."
                ),
                **common,
            ),
            DocumentSegment(
                page=3,
                text=(
                    "Das Stammkapital beträgt EUR 35.000,00.\n"
                    "Morgan Example übernimmt eine Stammeinlage von EUR 35.000,00; "
                    "sie leistet hierauf eine bare Einzahlung von EUR 10.000,00.\n"
                    "Die gründungsprivilegierte Stammeinlage beträgt EUR 10.000,00.\n"
                    "Alleingesellschafterin ist Morgan Example."
                ),
                **common,
            ),
        ]

        owners = parse_formation_deed_ownerships(
            segments,
            subject_name="Aurora Beratung Synthetic GmbH",
        )

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Morgan Example")
        self.assertEqual(owners[0].amount, Decimal("35000.00"))
        self.assertEqual(owners[0].paid_amount, Decimal("10000.00"))
        self.assertEqual(owners[0].currency, "EUR")
        self.assertEqual(owners[0].ownership_percent, Decimal("100"))
        self.assertNotEqual(owners[0].amount, Decimal("10000.00"))

    def test_formation_deed_notarial_substitute_stays_out_of_target_facts(self):
        segment = DocumentSegment(
            source_file="synthetic-notarial-deed.txt",
            source_document_id="document_notarial_actor",
            page=1,
            text=(
                "ERRICHTUNGSERKLÄRUNG.\n"
                "Vor mir als Substitut des öffentlichen Notars Dr. Morgan Archer, erschienen die Parteien.\n"
                "Die Firma der Gesellschaft lautet Aurora Beratung Synthetic GmbH.\n"
                "Alleingesellschafterin ist Jona Beispiel; Stammkapital EUR 35000."
            ),
            extraction_method="native_text",
        )

        actors = parse_formation_deed_notarial_actors([segment])

        self.assertEqual([actor.name for actor in actors], ["Morgan Archer"])
        self.assertEqual(actors[0].source_document_id, "document_notarial_actor")
        self.assertIn("Substitut des öffentlichen Notars", actors[0].evidence_text)
        self.assertIn(actors[0].name, actors[0].evidence_text)

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="formation_deed",
            decision_trace=["synthetic notarial actor regression"],
            source_document_id="document_notarial_actor",
            extraction_method="native_text",
        )
        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        self.assertNotIn(
            ("Morgan Archer", "person"),
            {(entity.name, entity.entity_type) for entity in result.entities},
        )
        self.assertNotIn(
            "Morgan Archer",
            {
                endpoint
                for relationship in result.relationships
                for endpoint in (relationship.from_entity_name, relationship.to_entity_name)
            },
        )
        self.assert_complete_provenance(
            result,
            "document_notarial_actor",
            "synthetic-notarial-deed.txt",
        )

    def test_formation_deed_notarial_venue_stays_out_of_target_facts(self):
        venue_name = "Northstar Chambers Synthetic GmbH"
        segment = DocumentSegment(
            source_file="synthetic-notarial-venue.txt",
            source_document_id="document_notarial_venue",
            page=1,
            text=(
                "ERRICHTUNGSERKLÄRUNG.\n"
                "Dieser Notariatsakt wird in den Räumlichkeiten der "
                f"{venue_name}, Musterweg 1, aufgenommen.\n"
                "Die Firma der Gesellschaft lautet Aurora Beratung Synthetic GmbH.\n"
                "Alleingesellschafterin ist Jona Beispiel; Stammkapital EUR 35000."
            ),
            extraction_method="native_text",
        )

        venues = parse_formation_deed_notarial_venue_organizations([segment])

        self.assertEqual([venue.name for venue in venues], [venue_name])
        self.assertEqual(venues[0].source_document_id, "document_notarial_venue")
        self.assertEqual(
            venues[0].evidence_text,
            f"in den Räumlichkeiten der {venue_name}",
        )

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="formation_deed",
            decision_trace=["synthetic notarial venue regression"],
            source_document_id="document_notarial_venue",
            extraction_method="native_text",
        )
        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        self.assertNotIn(
            (venue_name, "company"),
            {(entity.name, entity.entity_type) for entity in result.entities},
        )
        self.assertNotIn(
            venue_name,
            {
                endpoint
                for relationship in result.relationships
                for endpoint in (relationship.from_entity_name, relationship.to_entity_name)
            },
        )
        self.assert_complete_provenance(
            result,
            "document_notarial_venue",
            "synthetic-notarial-venue.txt",
        )

    def test_notarial_venue_parser_requires_formation_notarial_context_and_legal_form(self):
        common = {
            "source_file": "synthetic-boundary.txt",
            "source_document_id": "document_boundary",
            "page": 1,
            "extraction_method": "native_text",
        }
        cases = (
            "In den Räumlichkeiten der Northstar Chambers Synthetic GmbH fand ein Treffen statt.",
            (
                "ERRICHTUNGSERKLÄRUNG. In den Räumlichkeiten der geladenen Parteien "
                "wurde der Notariatsakt aufgenommen."
            ),
            (
                "ERRICHTUNGSERKLÄRUNG. In den Räumlichkeiten der "
                "Northstar Chambers Synthetic GmbH fand die Besprechung statt. "
                + "Neutraler Zwischentext. " * 40
                + "Der Notariatsakt wurde später aufgenommen."
            ),
        )

        for text in cases:
            with self.subTest(text_length=len(text)):
                self.assertEqual(
                    parse_formation_deed_notarial_venue_organizations(
                        [DocumentSegment(text=text, **common)]
                    ),
                    [],
                )

    def test_foreign_notarial_venue_cannot_authenticate_target_ownership_or_status(self):
        source_file = "synthetic-cross-company-claims.txt"
        document_id = "document_cross_company"

        def segment(page: int, text: str) -> DocumentSegment:
            return DocumentSegment(
                source_file=source_file,
                source_document_id=document_id,
                page=page,
                text=text,
                extraction_method="native_text",
            )

        segments = [
            segment(
                1,
                "ERRICHTUNGSERKLÄRUNG. Die Firma der Gesellschaft lautet "
                "Aurora Beratung Synthetic GmbH. Das Stammkapital beträgt EUR 35.000.",
            ),
            segment(
                2,
                "Dieser Notariatsakt wurde in den Räumlichkeiten der "
                "Northstar Chambers Synthetic GmbH aufgenommen.",
            ),
            segment(
                3,
                "Frau Casey Foreign übernimmt die gesamte Stammeinlage der "
                "Northstar Chambers Synthetic GmbH.",
            ),
            segment(
                4,
                "Northstar Chambers Synthetic GmbH: Alleingesellschafterin ist "
                "Riley Foreign;",
            ),
            segment(
                5,
                "Northstar Chambers Synthetic GmbH: Die Gesellschaft ist aufgelöst.",
            ),
            segment(
                6,
                "Frau Jona Beispiel übernimmt die gesamte Stammeinlage der Gesellschaft.",
            ),
        ]
        plan = FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="formation_deed",
            decision_trace=["synthetic cross-company claim binding regression"],
            source_document_id=document_id,
            extraction_method="native_text",
        )

        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        target = next(
            entity
            for entity in result.entities
            if entity.name == "Aurora Beratung Synthetic GmbH"
        )
        self.assertIsNone(target.status)
        ownership_endpoints = {
            (relationship.from_entity_name, relationship.to_entity_name)
            for relationship in result.relationships
            if relationship.relationship_type in {"owns", "shareholder_of"}
        }
        self.assertEqual(
            ownership_endpoints,
            {("Jona Beispiel", "Aurora Beratung Synthetic GmbH")},
        )
        self.assertTrue(
            {"Casey Foreign", "Riley Foreign"}.isdisjoint(
                {entity.name for entity in result.entities}
            )
        )
        for fact in [*result.entities, *result.relationships]:
            self.assertEqual(fact.source_document_id, document_id)
            self.assertEqual(fact.source_file, source_file)
            self.assertIn(fact.page, {1, 2, 6})
            self.assertTrue(fact.evidence_text)
            self.assertTrue(fact.extraction_method)
            self.assertEqual(len(fact.evidence_references), 1)
            reference = fact.evidence_references[0]
            for field in (
                "source_document_id",
                "source_file",
                "page",
                "evidence_text",
                "extraction_method",
            ):
                self.assertEqual(getattr(reference, field), getattr(fact, field))
            self.assertTrue(reference.provenance_type)

    def test_explicit_target_company_claims_remain_valid(self):
        source_file = "synthetic-explicit-target-claims.txt"
        document_id = "document_explicit_target"
        target_name = "Aurora Beratung Synthetic GmbH"
        segments = [
            DocumentSegment(
                source_file=source_file,
                source_document_id=document_id,
                page=1,
                text=(
                    "ERRICHTUNGSERKLÄRUNG. Die Firma der Gesellschaft lautet "
                    f"{target_name}. Frau Jona Beispiel übernimmt die gesamte "
                    f"Stammeinlage der {target_name}."
                ),
                extraction_method="native_text",
            ),
            DocumentSegment(
                source_file=source_file,
                source_document_id=document_id,
                page=2,
                text=f"{target_name}: Die Gesellschaft ist aufgelöst.",
                extraction_method="native_text",
            ),
        ]
        plan = FileIngestionPlan(
            pipeline="text",
            segments=segments,
            visual_pages=[],
            relevant_segments=segments,
            document_class="formation_deed",
            decision_trace=["synthetic explicit target claim regression"],
            source_document_id=document_id,
            extraction_method="native_text",
        )

        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        target = next(entity for entity in result.entities if entity.name == target_name)
        self.assertEqual(target.status, "dissolved")
        self.assertIn(
            ("Jona Beispiel", target_name, "owns"),
            {
                (
                    relationship.from_entity_name,
                    relationship.to_entity_name,
                    relationship.relationship_type,
                )
                for relationship in result.relationships
            },
        )
        self.assert_complete_provenance(result, document_id, source_file)

    def test_public_extract_excludes_formation_context_and_duplicate_role_edge(self):
        synthetic_deed = (
            "SYNTHETIC TEST FIXTURE — NOT A REAL NOTARIAL DOCUMENT\n"
            "ERRICHTUNGSERKLÄRUNG\n"
            "Vor mir als Substitut des öffentlichen Notars Dr. Morgan Archer, "
            "erschienen die Parteien.\n"
            "Der Notariatsakt wurde in den Räumlichkeiten der "
            "Northstar Chambers Synthetic GmbH, Musterweg 1, aufgenommen.\n"
            "Northstar Chambers Synthetic GmbH: Alleingesellschafterin ist "
            "Riley Foreign;\n"
            "Northstar Chambers Synthetic GmbH: Die Gesellschaft ist aufgelöst.\n"
            "Die Firma der Gesellschaft lautet Aurora Beratung Synthetic GmbH.\n"
            "Der Sitz der Gesellschaft ist Musterstadt.\n"
            "Das Stammkapital der Gesellschaft beträgt EUR 35.000,00.\n"
            "Alleingesellschafterin ist Jona Beispiel und übernimmt die gesamte "
            "Stammeinlage der Aurora Beratung Synthetic GmbH von EUR 35.000,00; "
            "hierauf geleistet EUR 35.000,00."
        )
        single_call = AsyncMock(side_effect=AssertionError("LLM boundary reached"))
        chunked_call = AsyncMock(side_effect=AssertionError("LLM boundary reached"))
        app = FastAPI()
        app.include_router(extract_router)
        app.dependency_overrides[require_extract_access] = lambda: None

        with patch(
            "services.extraction_service.process_single_document_call",
            new=single_call,
        ), patch(
            "services.extraction_service.process_chunked_document_call",
            new=chunked_call,
        ), patch(
            "services.extraction_service.purge_expired_jobs"
        ), TestClient(app, raise_server_exceptions=False) as http_client:
            response = http_client.post(
                "/extract",
                files={
                    "files": (
                        "synthetic-formation-deed.txt",
                        io.BytesIO(synthetic_deed.encode("utf-8")),
                        "text/plain",
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        ExtractionResultContract.model_validate(payload)
        target_name = "Aurora Beratung Synthetic GmbH"
        owner_name = "Jona Beispiel"
        actor_name = "Morgan Archer"
        venue_name = "Northstar Chambers Synthetic GmbH"
        foreign_owner_name = "Riley Foreign"
        target = next(
            entity for entity in payload["entities"] if entity["name"] == target_name
        )
        self.assertIsNone(target.get("status"))
        self.assertNotIn(
            foreign_owner_name,
            {entity["name"] for entity in payload["entities"]},
        )
        self.assertNotIn(actor_name, {entity["name"] for entity in payload["entities"]})
        self.assertNotIn(venue_name, {entity["name"] for entity in payload["entities"]})
        matching_edges = {
            relationship["type"]: relationship
            for relationship in payload["relationships"]
            if relationship["from"] == owner_name and relationship["to"] == target_name
        }
        self.assertEqual(set(matching_edges), {"owns"})
        self.assertEqual(matching_edges["owns"]["ownership_percent"], 100.0)
        self.assertNotIn(
            actor_name,
            {
                endpoint
                for relationship in payload["relationships"]
                for endpoint in (relationship["from"], relationship["to"])
            },
        )
        self.assertNotIn(
            venue_name,
            {
                endpoint
                for relationship in payload["relationships"]
                for endpoint in (relationship["from"], relationship["to"])
            },
        )
        self.assertNotIn(
            foreign_owner_name,
            {
                endpoint
                for relationship in payload["relationships"]
                for endpoint in (relationship["from"], relationship["to"])
            },
        )
        self.assertEqual(payload["ubo_analysis"]["target_entity"], target_name)
        single_call.assert_not_awaited()
        chunked_call.assert_not_awaited()

    def test_liechtenstein_columns_recover_only_explicit_section_roles(self):
        segment = fixture_segment("li_multicolumn_register.txt", "document_li")

        owners = parse_liechtenstein_ownerships([segment])
        roles = parse_liechtenstein_role_assignments([segment])

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Talblick Management Synthetic GmbH")
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertEqual(owners[0].currency, "CHF")
        self.assertEqual(owners[0].ownership_percent, Decimal("100.000000"))
        self.assertEqual(owners[0].source_document_id, "document_li")

        roles_by_type = {role.relationship_type: role for role in roles}
        self.assertEqual(roles_by_type["managing_director_of"].name, "Helmut Beispiel")
        self.assertEqual(roles_by_type["auditor_of"].name, "Audit Trust Synthetic Establishment")
        self.assertEqual(roles_by_type["auditor_of"].entity_type, "company")
        self.assertNotIn("authorized_representative_of", roles_by_type)
        self.assertNotIn(
            "synthetischer Zwecktext für das Testunternehmen",
            {role.name for role in roles},
        )

    def test_liechtenstein_combined_grid_reads_until_section_boundary(self):
        segment = DocumentSegment(
            source_file="long-grid-register.txt",
            source_document_id="document_long_grid",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Stammkapital | Stammeinlage | Gesellschafter | Repräsentanz / Zustelladresse\n"
                "CHF 10000.00\n"
                "Hinweis zur Tabelle\n"
                "Weitere Spalteninformation\n"
                "Noch eine Layoutzeile\n"
                "CHF 10000.00 | Late Synthetic Holding GmbH | c/o Late Synthetic Service AG\n"
                "Verwaltung | Funktion | Zeichnungsart"
            ),
        )

        owners = parse_liechtenstein_ownerships([segment])
        roles = parse_liechtenstein_role_assignments([segment])

        self.assertIn("Late Synthetic Holding GmbH", {owner.name for owner in owners})
        self.assertNotIn(
            "Late Synthetic Service AG",
            {role.name for role in roles},
        )

    def test_liechtenstein_three_money_columns_bind_subscribed_and_paid_by_header(self):
        segment = DocumentSegment(
            source_file="three-money-columns.txt",
            source_document_id="document_three_columns",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Stammkapital | Stammeinlage | Hierauf geleistet | Gesellschafter/in\n"
                "CHF 10000.00 | CHF 10000.00 | CHF 5000.00 | Three Column Synthetic GmbH"
            ),
        )

        owners = parse_liechtenstein_ownerships([segment])

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Three Column Synthetic GmbH")
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertEqual(owners[0].paid_amount, Decimal("5000.00"))
        self.assertEqual(owners[0].currency, "CHF")
        self.assertEqual(owners[0].ownership_percent, Decimal("100.000000"))

    def test_liechtenstein_three_money_columns_reject_paid_above_subscription(self):
        segment = DocumentSegment(
            source_file="invalid-paid-column.txt",
            source_document_id="document_invalid_paid",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Stammkapital | Stammeinlage | Hierauf geleistet | Gesellschafter/in\n"
                "CHF 10000.00 | CHF 10000.00 | CHF 12000.00 | Invalid Paid Synthetic GmbH"
            ),
        )

        owners = parse_liechtenstein_ownerships([segment])

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertIsNone(owners[0].paid_amount)

    def test_liechtenstein_reduced_header_has_no_optional_capital_lookup(self):
        segment = DocumentSegment(
            source_file="reduced-columns.txt",
            source_document_id="document_reduced_columns",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Gesellschafter/in | Stammeinlage\n"
                "Reduced Columns Synthetic GmbH CHF 10000.00"
            ),
        )
        ambiguities: list[str] = []

        owners = parse_liechtenstein_ownerships([segment], ambiguities=ambiguities)

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Reduced Columns Synthetic GmbH")
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertIsNone(owners[0].ownership_percent)
        self.assertIn("li_ownership_table:total_capital_unavailable", ambiguities)

    def test_liechtenstein_reordered_money_columns_are_header_bound(self):
        segment = DocumentSegment(
            source_file="reordered-columns.txt",
            source_document_id="document_reordered_columns",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Hierauf geleistet | Gesellschafter/in | Stammkapital | Stammeinlage\n"
                "CHF 5000.00 | Reordered Columns Synthetic GmbH | CHF 20000.00 | CHF 10000.00"
            ),
        )
        ambiguities: list[str] = []

        owners = parse_liechtenstein_ownerships([segment], ambiguities=ambiguities)

        self.assertEqual(ambiguities, [])
        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertEqual(owners[0].paid_amount, Decimal("5000.00"))
        self.assertEqual(owners[0].ownership_percent, Decimal("50.000000"))

    def test_ambiguous_liechtenstein_header_blocks_management_fallback(self):
        segment = DocumentSegment(
            source_file="ambiguous-columns.txt",
            source_document_id="document_ambiguous_columns",
            page=1,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "FIRMA | Ambiguous Columns Synthetic GmbH\n"
                "Gesellschafter/in | Hierauf geleistet\n"
                "Ambiguous Owner Synthetic GmbH | CHF 5000.00\n"
                "GESCHÄFTSFÜHRER/IN\n"
                "Robin Beispiel\n"
                "Einzelunterschrift"
            ),
            extraction_method="native_text",
        )
        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="shareholder_list",
            decision_trace=["synthetic ambiguous LI table"],
            source_document_id=segment.source_document_id,
            extraction_method="native_text",
        )

        parsed, sufficient, notes = build_deterministic_document_facts(plan)
        self.assertTrue(sufficient)
        self.assertIn("li_ownership_table:missing_required_header_column", notes)
        self.assertFalse(
            any(relationship.relationship_type in {"owns", "shareholder_of"} for relationship in parsed.relationships)
        )

        processed = post_process_final_output(
            FinalUBOResult(
                entities=parsed.entities,
                relationships=parsed.relationships,
                ubo_analysis=UBOAnalysis(),
            ),
            [segment],
            notes,
        )
        self.assertEqual(processed.ubo_analysis.fallback_ubos, [])
        self.assertIn(
            "li_ownership_table:missing_required_header_column",
            processed.ubo_analysis.unresolved_ambiguities,
        )

    def test_liechtenstein_compressed_grid_ignores_owner_registration_number(self):
        filename = "synthetic-li-compressed-grid.txt"
        document_id = "document_compressed_li"
        text = (
            "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
            "FIRMA | Nordblick Energie Synthetic GmbH\n"
            "Kapital: CHF 10000.00\n"
            "Stammkapital | Ei | Ae | Stammeinlage | Gesellschafter/in (ohne Verwaltung) | Lö | "
            "Repräsentanz / Zustelladresse\n"
            "1 | CHF 10000.00 | 1 CHF 10000.00 | "
            "1 Nordblick Management Synthetic GmbH, FL-0002.700.002-1 "
            "c/o Zustell Service Synthetic AG\n"
            "Verwaltung | Funktion | Zeichnungsart\n"
            "Nordblick Management Synthetic GmbH Gesellschafterin\n"
            "Audit Trust Synthetic Establishment | Revisionsstelle\n"
            "Robin Beispiel | Geschäftsführer | Einzelunterschrift"
        )
        segment = DocumentSegment(
            source_file=filename,
            source_document_id=document_id,
            page=1,
            text=text,
            extraction_method="native_text",
        )

        owners = parse_liechtenstein_ownerships([segment])

        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].name, "Nordblick Management Synthetic GmbH")
        self.assertEqual(owners[0].amount, Decimal("10000.00"))
        self.assertIsNone(owners[0].paid_amount)
        self.assertEqual(owners[0].currency, "CHF")
        self.assertEqual(owners[0].ownership_percent, Decimal("100.000000"))

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="shareholder_list",
            decision_trace=["synthetic compressed LI grid regression"],
            source_document_id=document_id,
            extraction_method="native_text",
        )
        result, sufficient, notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        ownerships = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type == "owns"
        ]
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(ownerships[0].from_entity_name, "Nordblick Management Synthetic GmbH")
        self.assertEqual(ownerships[0].ownership_percent, 100.0)
        self.assertEqual(ownerships[0].amount, 10000.0)
        self.assertIsNone(ownerships[0].paid_amount)
        self.assertEqual(ownerships[0].currency, "CHF")
        self.assertNotIn(
            "Audit Trust Synthetic Establishment",
            {relationship.from_entity_name for relationship in ownerships},
        )
        self.assertNotIn(
            "Zustell Service Synthetic AG",
            {relationship.from_entity_name for relationship in ownerships},
        )
        self.assertNotIn(
            "Zustell Service Synthetic AG",
            {entity.name for entity in result.entities},
        )
        self.assertFalse(
            any(
                relationship.relationship_type == "authorized_representative_of"
                for relationship in result.relationships
            )
        )
        self.assert_complete_provenance(result, document_id, filename)

    def test_vertical_management_columns_require_an_explicit_adjacent_role(self):
        segment = DocumentSegment(
            source_file="vertical_register.txt",
            source_document_id="document_vertical",
            page=2,
            text=(
                "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
                "Zweck\n"
                "synthetischer Zwecktext für das Testunternehmen\n"
                "Verwaltung\n"
                "Muster, Robin\n"
                "Geschäftsführer\n"
                "Einzelunterschrift"
            ),
        )

        roles = parse_liechtenstein_role_assignments([segment])

        self.assertEqual(
            [(role.name, role.relationship_type) for role in roles],
            [("Robin Muster", "managing_director_of")],
        )

    def test_liechtenstein_deletion_column_excludes_former_management_role(self):
        segment = DocumentSegment(
            source_file="synthetic-li-role-history.txt",
            source_document_id="document_li_role_history",
            page=1,
            text=(
                "LIECHTENSTEINISCHES ÖFFENTLICHKEITSREGISTER\n"
                "FL-0002.700.001-1\n"
                "FIRMA | Synthetic LI Target GmbH\n"
                "Ei | Ae | Lö | Angaben zur Verwaltung | Funktion | Zeichnungsart\n"
                "1 | | | Current, Person | Geschäftsführer/in | Einzelunterschrift\n"
                "2 | | 3 | Former, Person | Geschäftsführer/in | Einzelunterschrift"
            ),
            extraction_method="native_text",
        )

        roles = parse_liechtenstein_role_assignments([segment])
        self.assertEqual(
            [(role.name, role.relationship_type) for role in roles],
            [("Person Current", "managing_director_of")],
        )

        plan = FileIngestionPlan(
            pipeline="text",
            segments=[segment],
            visual_pages=[],
            relevant_segments=[segment],
            document_class="corporate_register_excerpt",
            decision_trace=["synthetic LI deletion-column role"],
            source_document_id=segment.source_document_id,
            extraction_method="native_text",
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)

        self.assertTrue(sufficient)
        self.assertEqual(
            [
                relationship.from_entity_name
                for relationship in result.relationships
                if relationship.relationship_type == "managing_director_of"
            ],
            ["Person Current"],
        )
        self.assertNotIn("Person Former", {entity.name for entity in result.entities})

    def test_li_metadata_bound_documentary_name_stays_consistent_through_public_extract(self):
        synthetic_register = (
            "SYNTHETIC TEST FIXTURE — NOT A REAL REGISTER EXCERPT\n"
            "Amt für Justiz Liechtenstein FL-0002.333.444-5\n"
            "FIRMA | Aurora Labor Synthetic GmbH |\n"
            "RECHTSFORM | Gesellschaft mit beschränkter Haftung |\n"
            "SITZ | Musterort |\n"
            "ANGABEN ZUR VERWALTUNG | Funktion | Zeichnungsart\n"
            "1 ARCHER, MORGAN, StA: LI, 2 vertritt seit 01.02.2024 "
            "Geschäftsführer Einzelunterschrift"
        )
        upload = UploadFile(
            file=io.BytesIO(synthetic_register.encode("utf-8")),
            filename="synthetic-li-documentary-name.txt",
            headers=Headers({"content-type": "text/plain"}),
        )
        single_call = AsyncMock(side_effect=AssertionError("LLM boundary reached"))
        chunked_call = AsyncMock(side_effect=AssertionError("LLM boundary reached"))

        with patch(
            "services.extraction_service.process_single_document_call",
            new=single_call,
        ), patch(
            "services.extraction_service.process_chunked_document_call",
            new=chunked_call,
        ):
            response = asyncio.run(extract([upload]))

        payload = json.loads(bytes(response.body))
        documentary_name = "Archer, Morgan"
        self.assertEqual(response.status_code, 200)
        self.assertIn(
            (documentary_name, "person"),
            {(entity["name"], entity["type"]) for entity in payload["entities"]},
        )
        self.assertIn(
            (documentary_name, "Aurora Labor Synthetic GmbH", "managing_director_of"),
            {
                (relationship["from"], relationship["to"], relationship["type"])
                for relationship in payload["relationships"]
            },
        )
        self.assertEqual(payload["ubo_analysis"]["ubo_list"], [])
        self.assertIn(
            (documentary_name, False),
            {
                (ubo["person_name"], ubo["is_fallback_ubo"])
                for ubo in payload["ubo_analysis"]["fallback_candidates"]
            },
        )
        # The generic simple-comma convention remains unchanged; only a
        # metadata-bound LI identity keeps documentary ordering.
        self.assertEqual(normalize_person_name("ARCHER, MORGAN"), "Morgan Archer")
        single_call.assert_not_awaited()
        chunked_call.assert_not_awaited()

    def test_person_name_normalization_strips_titles_and_rejects_purpose_prose(self):
        self.assertEqual(normalize_person_name("Dr. Mag. Robin Beispiel"), "Robin Beispiel")
        self.assertEqual(normalize_person_name("Muster, Helmut"), "Helmut Muster")
        self.assertFalse(is_plausible_person_name("synthetischer Zwecktext für das Testunternehmen"))

    def test_formation_deed_integrates_owner_and_seat_without_filing_poa(self):
        filename = "at_sole_owner_deed.txt"
        document_id = "document_deed"

        result, sufficient, notes = build_deterministic_document_facts(
            fixture_plan(filename, document_id, "formation_deed")
        )

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        target = next(entity for entity in result.entities if entity.name == "Sternklar Beratung Synthetic GmbH")
        self.assertEqual(target.registered_seat, "Musterstadt")
        self.assertIsNone(target.registered_address)
        self.assertIsNone(target.address)

        ownerships = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type == "owns"
        ]
        self.assertEqual(len(ownerships), 1)
        self.assertEqual(ownerships[0].from_entity_name, "Jona Beispiel")
        self.assertEqual(ownerships[0].ownership_percent, 100.0)
        self.assertEqual(ownerships[0].amount, 35000.0)
        self.assertEqual(ownerships[0].paid_amount, 10000.0)
        self.assertEqual(ownerships[0].currency, "EUR")

        self.assertNotIn("Jakob Muster", {entity.name for entity in result.entities})
        self.assertNotIn(
            "Jakob Muster",
            {
                relationship.from_entity_name
                for relationship in result.relationships
                if relationship.relationship_type in {"owns", "managing_director_of"}
            },
        )
        self.assert_complete_provenance(result, document_id, filename)

    def test_liechtenstein_register_integrates_bounded_roles_and_ownership(self):
        filename = "li_multicolumn_register.txt"
        document_id = "document_li"

        result, sufficient, notes = build_deterministic_document_facts(
            fixture_plan(filename, document_id, "shareholder_list")
        )

        self.assertTrue(sufficient)
        self.assertEqual(notes, [])
        target = next(entity for entity in result.entities if entity.name == "Talblick Energie Synthetic GmbH")
        self.assertEqual(target.registration_number, "FL-0002.700.001-1")
        self.assertEqual(target.registered_seat, "Beispielgemeinde")

        edges = {
            (relationship.from_entity_name, relationship.relationship_type): relationship
            for relationship in result.relationships
        }
        self.assertIn(("Helmut Beispiel", "managing_director_of"), edges)
        self.assertIn(("Audit Trust Synthetic Establishment", "auditor_of"), edges)
        self.assertNotIn(
            ("Ratus Service Synthetic Aktiengesellschaft", "authorized_representative_of"),
            edges,
        )
        owner = edges[("Talblick Management Synthetic GmbH", "owns")]
        self.assertEqual(owner.ownership_percent, 100.0)
        self.assertEqual(owner.amount, 10000.0)
        self.assertEqual(owner.currency, "CHF")

        entity_names = {entity.name for entity in result.entities}
        self.assertNotIn("synthetischer Zwecktext für das Testunternehmen", entity_names)
        self.assertEqual(len([edge for edge in edges if edge[1] == "managing_director_of"]), 1)
        self.assertEqual(len([edge for edge in edges if edge[1] == "auditor_of"]), 1)
        self.assert_complete_provenance(result, document_id, filename)


if __name__ == "__main__":
    unittest.main()
