"""Synthetic regressions for bounded Austrian scan recovery."""

from __future__ import annotations

import asyncio
import multiprocessing
import unittest
from decimal import Decimal
from unittest.mock import patch

from PIL import Image

from config.runtime import DocumentSegment, FileIngestionPlan, UploadedFilePayload
from parsers.share_capital import extract_shareholder_contributions_details
from services.ingestion_service import (
    _contribution_signature,
    _merge_person_registry_variant_rows,
    _supplement_austrian_person_registry_ocr,
)
from services.job_execution import execute_job_extraction
from services.parser_service import (
    extract_shareholder_contributions,
    find_matching_austrian_person_registry_number,
    parse_austrian_person_registry_entries,
    parse_register_role_assignments,
)
from services.routing_service import build_deterministic_document_facts


def synthetic_segment(
    text: str,
    *,
    page: int = 1,
    extraction_method: str = "ocr",
) -> DocumentSegment:
    return DocumentSegment(
        source_file="synthetic-register.pdf",
        page=page,
        text=text,
        extraction_method=extraction_method,
    )


def synthetic_contribution_table() -> str:
    return (
        "FN 900001 a\n"
        "FIRMA\n"
        "1 Synthetic Target GmbH\n"
        "STAMMKAPITAL EUR 36.000,00\n"
        "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
        "A Northwind Synthetic GmbH\n"
        "xy EUR 12.000,00\n"
        "q r s t u v w EUR 12.000,00\n"
        "B Meridian Synthetic GesmbH\n"
        "xy EUR 12.000,00\n"
        "q r s t u v w EUR 12.000,00\n"
        "C Morgan Example\n"
        "xy EUR 12.000,00\n"
        "q r s t u v w EUR 12.000,00\n"
        "SUMMEN EUR 36.000,00 EUR 36.000,00"
    )


def synthetic_incomplete_person_registry_segments() -> list[DocumentSegment]:
    return [
        synthetic_segment(
            f"{synthetic_contribution_table()}\n"
            "PERSONEN\n"
            "A N0rthwind Synthetic GmbH"
        ),
        synthetic_segment(
            "B Meridian Synthetic GesmbH\n"
            "2 (FN 800002 c)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT\n"
            "INFORMATION DER JUSTIZ",
            page=2,
        ),
    ]


def synthetic_primary_and_alternate_ocr() -> list[str]:
    return [
        "REGISTER\nPERSONEN\nA N0rthwind Synthetic GmbH",
        (
            "B Meridian Synthetic GesmbH\n"
            "2 (FN 800002 c)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT"
        ),
        "REGISTER\nPERSONEN\nA N0rthwind Synthetic GmbH",
        (
            "1 (FN 800001 b)\n"
            "B Meridian Synthetic GesmbH\n"
            "2 (FN 800002 c)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT"
        ),
    ]


def _spawn_alternate_person_registry_extractor(_payloads):
    with patch(
        "services.ingestion_service.convert_from_bytes",
        return_value=[Image.new("RGB", (120, 80), "white")],
    ), patch(
        "services.ingestion_service.pytesseract.image_to_string",
        side_effect=synthetic_primary_and_alternate_ocr(),
    ):
        recovered = _supplement_austrian_person_registry_ocr(
            b"synthetic-pdf",
            "synthetic-register.pdf",
            synthetic_incomplete_person_registry_segments(),
            pages=[1, 2],
        )
    contributions = extract_shareholder_contributions(recovered)
    recovered_entry = next(
        entry
        for entry in parse_austrian_person_registry_entries(recovered)
        if entry["registration_number"] == "FN 800001 b"
    )
    return {
        "registrations": [
            contribution["registration_number"] for contribution in contributions
        ],
        "recovered_page": recovered_entry["page"],
        "recovered_method": recovered_entry["extraction_method"],
    }


class ScannedRegisterRecoveryTests(unittest.TestCase):
    def test_equal_explicit_totals_prove_each_missing_paid_amount(self):
        entries = extract_shareholder_contributions_details(
            [synthetic_segment(synthetic_contribution_table())]
        )

        self.assertEqual(len(entries), 3)
        self.assertEqual(
            [(entry.amount, entry.paid_amount) for entry in entries],
            [(Decimal("12000.00"), Decimal("12000.00"))] * 3,
        )
        for entry in entries:
            self.assertIn(
                "paid_amount_from_reconciled_equal_totals",
                entry.decision_trace,
            )
            self.assertIn("SUMMEN EUR 36.000,00 EUR 36.000,00", entry.evidence_text)

    def test_unequal_paid_total_does_not_allocate_noisy_row_cells(self):
        text = synthetic_contribution_table().replace(
            "SUMMEN EUR 36.000,00 EUR 36.000,00",
            "SUMMEN EUR 36.000,00 EUR 30.000,00",
        )
        entries = extract_shareholder_contributions_details(
            [synthetic_segment(text)]
        )

        self.assertEqual(len(entries), 3)
        self.assertTrue(all(entry.paid_amount is None for entry in entries))
        self.assertTrue(
            all(
                "paid_amount_from_reconciled_equal_totals"
                not in entry.decision_trace
                for entry in entries
            )
        )

    def test_later_management_sum_cannot_complete_older_contribution_table(self):
        entries = extract_shareholder_contributions_details(
            [
                synthetic_segment(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Northwind Synthetic GmbH\n"
                    "xy EUR 12.000,00\n"
                    "q r s t u v w EUR 12.000,00\n"
                    "GESCHÄFTSFÜHRER/IN\n"
                    "D Avery Synthetic\n"
                    "SUMMEN EUR 12.000,00 EUR 12.000,00"
                )
            ]
        )

        self.assertEqual(len(entries), 1)
        self.assertIsNone(entries[0].paid_amount)

    def test_next_page_total_is_not_attributed_to_prior_page_evidence(self):
        entries = extract_shareholder_contributions_details(
            [
                synthetic_segment(
                    "GESELLSCHAFTER/IN STAMMEINLAGE HIERAUF GELEISTET\n"
                    "A Northwind Synthetic GmbH\n"
                    "xy EUR 12.000,00\n"
                    "q r s t u v w EUR 12.000,00"
                ),
                synthetic_segment(
                    "SUMMEN EUR 12.000,00 EUR 12.000,00",
                    page=2,
                ),
            ]
        )

        self.assertEqual(len(entries), 1)
        self.assertIsNone(entries[0].paid_amount)
        self.assertNotIn("SUMMEN", entries[0].evidence_text)

    def test_trusted_psm6_row_label_bridges_only_one_ocr_name_mismatch(self):
        table = synthetic_segment(synthetic_contribution_table())
        person_page_one = synthetic_segment(
            "PERSONEN\n"
            "A N0rthwind Synthetic GmbH\n"
            "1 (FN 800001 b)",
            extraction_method="ocr_person_registry_psm6",
        )
        person_page_two = synthetic_segment(
            "B Meridian Synthetic GesmbH\n"
            "2 (FN 800002 c)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT",
            page=2,
            extraction_method="ocr_person_registry_psm6",
        )

        contributions = extract_shareholder_contributions(
            [table, person_page_one, person_page_two]
        )

        self.assertEqual(
            [contribution["registration_number"] for contribution in contributions],
            ["FN 800001 b", "FN 800002 c", None],
        )

    def test_cross_page_row_rejects_company_text_before_fn_continuation(self):
        entries = parse_austrian_person_registry_entries(
            [
                synthetic_segment("PERSONEN\nA Alpha Synthetic GmbH", page=1),
                synthetic_segment(
                    "Unrelated Synthetic GmbH\n1 (FN 800099 z)\nVOLLZUGSÜBERSICHT",
                    page=2,
                ),
            ]
        )

        self.assertEqual(entries, [])

    def test_row_label_fallback_rejects_untrusted_or_duplicate_rows(self):
        untrusted_entry = {
            "name": "N0rthwind Synthetic GmbH",
            "registration_number": "FN 800001 b",
            "row_label": "A",
            "source_file": "synthetic-register.pdf",
            "source_document_id": None,
            "extraction_method": "ocr",
        }
        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Northwind Synthetic GmbH",
                source_document_id=None,
                source_file="synthetic-register.pdf",
                registry_entries=[untrusted_entry],
                row_label="A",
            )
        )
        unrelated_same_form = {
            **untrusted_entry,
            "name": "Contoso Manufacturing GmbH",
            "extraction_method": "ocr_person_registry_psm6",
        }
        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Northwind Synthetic GmbH",
                source_document_id=None,
                source_file="synthetic-register.pdf",
                registry_entries=[unrelated_same_form],
                row_label="A",
            )
        )

        duplicate = {
            **untrusted_entry,
            "name": "Northw1nd Synthetic GmbH",
            "registration_number": "FN 800099 z",
            "extraction_method": "ocr_person_registry_psm6",
        }
        trusted = {
            **untrusted_entry,
            "extraction_method": "ocr_person_registry_psm6",
        }
        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Northwind Synthetic GmbH",
                source_document_id=None,
                source_file="synthetic-register.pdf",
                registry_entries=[trusted, duplicate],
                row_label="A",
            )
        )

    def test_bounded_psm6_retry_replaces_only_person_registry_section(self):
        base_segments = [
            synthetic_segment(
                "GESCHÄFTSFÜHRER/IN\n"
                "D Avery Synthetic\n"
                "1 vertritt seit 02.02.2020 selbständig\n"
                f"{synthetic_contribution_table()}\n"
                "PERSONEN\n"
                "A N0rthwind Synthetic GmbH"
            ),
            synthetic_segment(
                "continuation\n"
                "Meridian Synthetic GesmbH\n"
                "2 (FN 800002 c)\n"
                "VOLLZUGSÜBERSICHT\n"
                "INFORMATION DER JUSTIZ\n"
                "LAYOUT |  left    right",
                page=2,
            ),
        ]
        roles_before = parse_register_role_assignments(base_segments)
        retry_text = [
            "REGISTER\n"
            "PERSONEN\n"
            "A N0rthwind Synthetic GmbH\n"
            "1 (FN 800001 b)",
            "page continuation\n"
            "B Meridian Synthetic GesmbH\n"
            "2 (FN 800002 c)\n"
            "C Morgan Example\n"
            "3 geboren 01.01.1990\n"
            "VOLLZUGSÜBERSICHT",
        ]

        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[Image.new("RGB", (120, 80), "white")],
        ) as render_mock, patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=retry_text,
        ) as ocr_mock:
            recovered = _supplement_austrian_person_registry_ocr(
                b"synthetic-pdf",
                "synthetic-register.pdf",
                base_segments,
                pages=[1, 2],
            )

        contributions = extract_shareholder_contributions(recovered)
        self.assertEqual(len(contributions), 3)
        self.assertEqual(
            [contribution["registration_number"] for contribution in contributions],
            ["FN 800001 b", "FN 800002 c", None],
        )
        self.assertEqual(
            sum(
                segment.extraction_method == "ocr_person_registry_psm6"
                for segment in recovered
            ),
            2,
        )
        self.assertEqual(render_mock.call_count, 2)
        self.assertEqual(ocr_mock.call_count, 2)
        self.assertTrue(
            all(
                call.kwargs.get("config") == "--psm 6"
                for call in ocr_mock.call_args_list
            )
        )
        self.assertEqual(
            len(parse_austrian_person_registry_entries(recovered)),
            2,
        )
        self.assertEqual(parse_register_role_assignments(recovered), roles_before)
        self.assertTrue(
            any("LAYOUT |  left    right" in segment.text for segment in recovered)
        )

        plan = FileIngestionPlan(
            pipeline="vision",
            segments=recovered,
            visual_pages=[],
            relevant_segments=recovered,
            document_class="corporate_register_excerpt",
        )
        result, sufficient, _notes = build_deterministic_document_facts(plan)
        ownerships = [
            relationship
            for relationship in result.relationships
            if relationship.relationship_type in {"owns", "shareholder_of"}
        ]
        owner_registration_numbers = {
            entity.registration_number
            for entity in result.entities
            if any(
                entity.name == relationship.from_entity_name
                for relationship in ownerships
            )
            and entity.registration_number
        }
        self.assertTrue(sufficient)
        self.assertEqual(len(ownerships), 3)
        self.assertTrue(
            all(relationship.paid_amount == 12000.0 for relationship in ownerships)
        )
        self.assertEqual(
            owner_registration_numbers,
            {"FN 800001 b", "FN 800002 c"},
        )

    def test_one_alternate_variant_recovers_cross_page_row_with_provenance(self):
        base_segments = synthetic_incomplete_person_registry_segments()
        roles_before = parse_register_role_assignments(base_segments)

        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[Image.new("RGB", (120, 80), "white")],
        ) as render_mock, patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=synthetic_primary_and_alternate_ocr(),
        ) as ocr_mock:
            recovered = _supplement_austrian_person_registry_ocr(
                b"synthetic-pdf",
                "synthetic-register.pdf",
                base_segments,
                pages=[1, 2],
            )

        contributions = extract_shareholder_contributions(recovered)
        self.assertEqual(
            [contribution["registration_number"] for contribution in contributions],
            ["FN 800001 b", "FN 800002 c", None],
        )
        recovered_entry = next(
            entry
            for entry in parse_austrian_person_registry_entries(recovered)
            if entry["registration_number"] == "FN 800001 b"
        )
        self.assertEqual(recovered_entry["source_file"], "synthetic-register.pdf")
        self.assertEqual(recovered_entry["page"], 2)
        self.assertEqual(
            recovered_entry["extraction_method"],
            "ocr_person_registry_psm6_alt",
        )
        self.assertEqual(parse_register_role_assignments(recovered), roles_before)
        self.assertEqual(render_mock.call_count, 4)
        self.assertEqual(ocr_mock.call_count, 4)
        self.assertEqual(
            [call.kwargs["dpi"] for call in render_mock.call_args_list],
            [300, 300, 360, 360],
        )
        self.assertTrue(
            all(
                call.kwargs.get("config") == "--psm 6"
                for call in ocr_mock.call_args_list
            )
        )

    def test_alternate_merge_rejects_scope_name_form_and_number_conflicts(self):
        contribution = {
            "name": "Northwind Synthetic GmbH",
            "source_document_id": "document-synthetic-a",
            "source_file": "synthetic-register.pdf",
            "evidence_text": "A Northwind Synthetic GmbH EUR 12.000,00",
            "registration_number": None,
        }
        primary = [
            DocumentSegment(
                source_file="synthetic-register.pdf",
                source_document_id="document-synthetic-a",
                page=1,
                text=(
                    "PERSONEN\n"
                    "A N0rthwind Synthetic GmbH\n"
                    "1 (FN 800099 z)"
                ),
                extraction_method="ocr_person_registry_psm6",
            )
        ]
        conflicting = [
            DocumentSegment(
                source_file="synthetic-register.pdf",
                source_document_id="document-synthetic-a",
                page=2,
                text=(
                    "PERSONEN\n"
                    "A Northwind Synthetic GmbH\n"
                    "1 (FN 800001 b)\n"
                    "VOLLZUGSÜBERSICHT"
                ),
                extraction_method="ocr_person_registry_psm6_alt",
            )
        ]
        merged, additions = _merge_person_registry_variant_rows(
            primary,
            conflicting,
            [(contribution, "A")],
        )
        self.assertEqual(additions, 0)
        self.assertIs(merged[0], primary[0])

        wrong_scope = [
            DocumentSegment(
                source_file="synthetic-register.pdf",
                source_document_id="document-synthetic-b",
                page=2,
                text=conflicting[0].text,
                extraction_method="ocr_person_registry_psm6_alt",
            )
        ]
        wrong_name = [
            DocumentSegment(
                source_file="synthetic-register.pdf",
                source_document_id="document-synthetic-a",
                page=2,
                text=(
                    "PERSONEN\n"
                    "A Contoso Manufacturing GmbH\n"
                    "1 (FN 800001 b)\n"
                    "VOLLZUGSÜBERSICHT"
                ),
                extraction_method="ocr_person_registry_psm6_alt",
            )
        ]
        wrong_form = [
            DocumentSegment(
                source_file="synthetic-register.pdf",
                source_document_id="document-synthetic-a",
                page=2,
                text=(
                    "PERSONEN\n"
                    "A Northwind Synthetic AG\n"
                    "1 (FN 800001 b)\n"
                    "VOLLZUGSÜBERSICHT"
                ),
                extraction_method="ocr_person_registry_psm6_alt",
            )
        ]
        for alternate in (wrong_scope, wrong_name, wrong_form):
            _merged, rejected_additions = _merge_person_registry_variant_rows(
                [],
                alternate,
                [(contribution, "A")],
            )
            self.assertEqual(rejected_additions, 0)

    def test_duplicate_compatible_ocr_reads_agree_or_fail_closed(self):
        base = {
            "name": "N0rthwind Synthetic GmbH",
            "registration_number": "FN 800001 b",
            "row_label": "A",
            "source_file": "synthetic-register.pdf",
            "source_document_id": None,
            "extraction_method": "ocr_person_registry_psm6",
        }
        agreeing = {
            **base,
            "name": "Northw1nd Synthetic GmbH",
            "extraction_method": "ocr_person_registry_psm6_alt",
        }
        self.assertEqual(
            find_matching_austrian_person_registry_number(
                "Northwind Synthetic GmbH",
                source_document_id=None,
                source_file="synthetic-register.pdf",
                registry_entries=[base, agreeing],
                row_label="A",
            ),
            "FN 800001 b",
        )
        conflicting = {**agreeing, "registration_number": "FN 800099 z"}
        self.assertIsNone(
            find_matching_austrian_person_registry_number(
                "Northwind Synthetic GmbH",
                source_document_id=None,
                source_file="synthetic-register.pdf",
                registry_entries=[base, conflicting],
                row_label="A",
            )
        )

    @unittest.skipUnless(
        "spawn" in multiprocessing.get_all_start_methods(),
        "requires spawn",
    )
    def test_alternate_person_registry_recovery_survives_spawn_boundary(self):
        result = asyncio.run(
            execute_job_extraction(
                [
                    UploadedFilePayload(
                        "synthetic-register.pdf",
                        "application/pdf",
                        b"synthetic",
                    )
                ],
                timeout_seconds=10,
                request_id="synthetic-person-registry-retry",
                extractor=_spawn_alternate_person_registry_extractor,
                process_context=multiprocessing.get_context("spawn"),
            )
        )

        self.assertEqual(
            result["registrations"],
            ["FN 800001 b", "FN 800002 c", None],
        )
        self.assertEqual(result["recovered_page"], 2)
        self.assertEqual(
            result["recovered_method"],
            "ocr_person_registry_psm6_alt",
        )

    def test_alternate_variant_is_not_run_for_duplicate_contribution_markers(self):
        duplicated_table = synthetic_contribution_table().replace(
            "B Meridian Synthetic GesmbH",
            "A Meridian Synthetic GesmbH",
        )
        base_segments = [
            synthetic_segment(f"{duplicated_table}\nPERSONEN\nA unreadable"),
            synthetic_segment("VOLLZUGSÜBERSICHT", page=2),
        ]
        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[Image.new("RGB", (120, 80), "white")],
        ) as render_mock, patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=[
                "PERSONEN\nA unreadable",
                "VOLLZUGSÜBERSICHT",
            ],
        ) as ocr_mock:
            recovered = _supplement_austrian_person_registry_ocr(
                b"synthetic-pdf",
                "synthetic-register.pdf",
                base_segments,
                pages=[1, 2],
            )

        self.assertIs(recovered, base_segments)
        self.assertEqual(render_mock.call_count, 2)
        self.assertEqual(ocr_mock.call_count, 2)

    def test_incomplete_psm6_section_is_rejected(self):
        base_segments = [
            synthetic_segment(
                f"{synthetic_contribution_table()}\n"
                "PERSONEN\n"
                "A N0rthwind Synthetic GmbH"
            ),
            synthetic_segment(
                "Meridian Synthetic GesmbH\n"
                "2 (FN 800002 c)\n"
                "VOLLZUGSÜBERSICHT",
                page=2,
            ),
        ]

        with patch(
            "services.ingestion_service.convert_from_bytes",
            return_value=[Image.new("RGB", (120, 80), "white")],
        ), patch(
            "services.ingestion_service.pytesseract.image_to_string",
            side_effect=[
                "PERSONEN\nA N0rthwind Synthetic GmbH\n1 (FN 800001 b)",
                "B Meridian Synthetic GesmbH\n2 (FN 800002 c)",
            ],
        ):
            recovered = _supplement_austrian_person_registry_ocr(
                b"synthetic-pdf",
                "synthetic-register.pdf",
                base_segments,
                pages=[1, 2],
            )

        self.assertIs(recovered, base_segments)

    def test_non_austrian_person_section_does_not_trigger_expensive_retry(self):
        base_segments = [
            synthetic_segment(
                "SHAREHOLDERS CAPITAL SUBSCRIBED CAPITAL PAID\n"
                "A Northwind Synthetic GmbH EUR 10,000.00 EUR 10,000.00\n"
                "TOTAL EUR 10,000.00 EUR 10,000.00\n"
                "PERSONEN\n"
                "A Northwind Synthetic GmbH",
            )
        ]

        with patch(
            "services.ingestion_service.convert_from_bytes"
        ) as render_mock, patch(
            "services.ingestion_service.pytesseract.image_to_string"
        ) as ocr_mock:
            recovered = _supplement_austrian_person_registry_ocr(
                b"synthetic-pdf",
                "synthetic-register.pdf",
                base_segments,
                pages=[1],
            )

        self.assertIs(recovered, base_segments)
        render_mock.assert_not_called()
        ocr_mock.assert_not_called()

    def test_retry_signature_includes_percentage_and_document_scope(self):
        baseline = {
            "name": "Northwind Synthetic GmbH",
            "amount": 12000.0,
            "paid_amount": 12000.0,
            "ownership_percent": 100.0,
            "currency": "EUR",
            "page": 1,
            "source_document_id": "document-synthetic-a",
            "source_file": "synthetic-register.pdf",
        }

        changed_percentage = {**baseline, "ownership_percent": 50.0}
        changed_scope = {
            **baseline,
            "source_document_id": "document-synthetic-b",
        }

        self.assertNotEqual(
            _contribution_signature([baseline]),
            _contribution_signature([changed_percentage]),
        )
        self.assertNotEqual(
            _contribution_signature([baseline]),
            _contribution_signature([changed_scope]),
        )


if __name__ == "__main__":
    unittest.main()
