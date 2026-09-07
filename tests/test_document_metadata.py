"""Synthetic regressions for document age and dossier summary metadata."""

from __future__ import annotations

from datetime import date
import unittest

from api.response_schemas import CorporateDocumentContract, CorporateDossierContract
from config.runtime import DOCUMENT_FRESHNESS_MAX_AGE_DAYS, DocumentSegment
from services.document_metadata import build_document_metadata
from services.extraction_service import (
    _aggregate_dossier_quality,
    _build_dossier_result_summary,
)


def _segment(text: str) -> DocumentSegment:
    return DocumentSegment(source_file="synthetic.txt", page=1, text=text)


def _target(
    target_id: str,
    *,
    confidence: str = "high",
    evidence_coverage: str = "complete",
    ubo_status: str = "determined",
) -> dict:
    return {
        "target_entity_id": target_id,
        "source_document_ids": [f"document_{target_id}"],
        "graph": {"target_resolution_status": "resolved"},
        "quality": {
            "confidence": confidence,
            "degraded_mode": False,
            "evidence_coverage": evidence_coverage,
            "ambiguity_flags": [],
        },
        "ubo_analysis": {"ubo_resolution_status": ubo_status},
    }


class DocumentMetadataTests(unittest.TestCase):
    def test_formation_deed_is_historical_and_uses_only_labeled_deed_date(self) -> None:
        metadata = build_document_metadata(
            document_class="formation_deed",
            segments=[
                _segment(
                    "ERRICHTUNGSERKLÄRUNG vom 13.01.2020\n"
                    "Geburtsdatum einer synthetischen Person: 04.05.1980\n"
                    "Beginn einer synthetischen Funktion: 01.02.2024"
                )
            ],
            today=date(2026, 9, 6),
        )

        self.assertEqual(metadata["document_kind"], "formation_deed")
        self.assertEqual(metadata["issued_at"], "2020-01-13")
        self.assertEqual(metadata["as_of_date"], "2020-01-13")
        self.assertTrue(metadata["is_historical"])
        self.assertEqual(metadata["freshness_status"], "historical")
        self.assertEqual(
            metadata["freshness_age_days"],
            (date(2026, 9, 6) - date(2020, 1, 13)).days,
        )
        self.assertEqual(metadata["source_label"], "Formation deed (historical)")

    def test_formation_filename_date_is_a_narrow_fallback(self) -> None:
        metadata = build_document_metadata(
            document_class="formation_deed",
            segments=[_segment("ERRICHTUNGSERKLÄRUNG")],
            source_file="Synthetic Errichtungserklärung vom 13.01.2020.pdf",
            today=date(2026, 9, 6),
        )

        self.assertEqual(metadata["as_of_date"], "2020-01-13")

    def test_register_stichtag_controls_freshness_not_role_date(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "FIRMENBUCH\nAuszug vom 20.12.2025\n"
                    "Stichtag: 17.12.2025\nFunktion seit 01.01.2000"
                )
            ],
            today=date(2025, 12, 25),
            freshness_max_age_days=30,
        )

        self.assertEqual(metadata["issued_at"], "2025-12-20")
        self.assertEqual(metadata["as_of_date"], "2025-12-17")
        self.assertEqual(metadata["freshness_status"], "current")
        self.assertEqual(metadata["freshness_age_days"], 8)
        self.assertEqual(metadata["source_label"], "Austrian commercial register excerpt")

    def test_liechtenstein_extract_keeps_issue_and_registration_dates_separate(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "LIECHTENSTEINISCHES ÖFFENTLICHKEITSREGISTER\n"
                    "Auszug vom 19.08.2025\nEintragungsdatum: 18.08.2025"
                )
            ],
            today=date(2025, 8, 20),
        )

        self.assertEqual(metadata["issued_at"], "2025-08-19")
        self.assertEqual(metadata["as_of_date"], "2025-08-19")
        self.assertEqual(metadata["registration_date"], "2025-08-18")
        self.assertEqual(metadata["source_label"], "Liechtenstein public register excerpt")

    def test_liechtenstein_table_and_footer_dates_remain_layout_bound(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "ÖFFENTLICHKEITSREGISTER LIECHTENSTEIN\n"
                    "Registernummer | Rechtsnatur | Eintragung\n"
                    "FL-0000.111.222-3 | Gesellschaft mit beschränkter Haftung | 01.03.2030\n"
                    "Firma | Sitz\n"
                    "| Nordlicht Energie Synthetic GmbH | Beispielort |\n"
                    "ANGABEN ZUR VERWALTUNG\n"
                    "Eintragung: 02.03.2030\n"
                    "05.03.2030 | Auszug aus dem Handelsregister Liechtenstein"
                )
            ],
            today=date(2030, 3, 6),
        )

        self.assertEqual(metadata["issued_at"], "2030-03-05")
        self.assertEqual(metadata["as_of_date"], "2030-03-05")
        self.assertEqual(metadata["registration_date"], "2030-03-01")

    def test_liechtenstein_ocr_split_location_footer_binds_issue_date(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "OFFENTLICHKEITSREGISTER LIECHTENSTEIN\n"
                    "Beispielort, 05.03.2030 um 09:15 Uhr\n"
                    "synthetic footer spacer\n"
                    "Auszug aus dem Handelsregister Liechtenstein"
                )
            ],
            today=date(2030, 3, 6),
        )

        self.assertEqual(metadata["issued_at"], "2030-03-05")
        self.assertEqual(metadata["as_of_date"], "2030-03-05")

    def test_role_date_before_liechtenstein_footer_is_not_an_issue_date(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "OFFENTLICHKEITSREGISTER LIECHTENSTEIN\n"
                    "Synthetic Person, Funktion seit 05.03.2030\n"
                    "Auszug aus dem Handelsregister Liechtenstein"
                )
            ],
            today=date(2030, 3, 6),
        )

        self.assertIsNone(metadata["issued_at"])
        self.assertIsNone(metadata["as_of_date"])

    def test_management_row_registration_date_does_not_become_document_metadata(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "LIECHTENSTEINISCHES ÖFFENTLICHKEITSREGISTER\n"
                    "Auszug vom 19.08.2025\n"
                    "ANGABEN ZUR VERWALTUNG\n"
                    "Morgan Example\n"
                    "Eintragungsdatum: 18.08.2025"
                )
            ],
            today=date(2025, 8, 20),
        )

        self.assertEqual(metadata["issued_at"], "2025-08-19")
        self.assertEqual(metadata["as_of_date"], "2025-08-19")
        self.assertIsNone(metadata["registration_date"])

    def test_unlabeled_person_and_role_dates_do_not_create_freshness(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[_segment("Geburtsdatum 04.05.1980\nFunktion seit 01.02.2024")],
            today=date(2026, 9, 6),
        )

        self.assertIsNone(metadata["issued_at"])
        self.assertIsNone(metadata["as_of_date"])
        self.assertEqual(metadata["freshness_status"], "unknown")
        self.assertIsNone(metadata["freshness_age_days"])

    def test_role_row_registration_wording_is_not_company_registration_date(self) -> None:
        metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[
                _segment(
                    "FIRMENBUCH\nPERSONEN\n"
                    "Synthetic Director\neingetragen am 03.04.2024"
                )
            ],
            today=date(2026, 9, 6),
        )

        self.assertIsNone(metadata["registration_date"])

    def test_freshness_threshold_is_policy_input(self) -> None:
        segments = [_segment("FIRMENBUCH\nStichtag: 17.12.2025")]
        current = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=segments,
            today=date(2026, 3, 18),
            freshness_max_age_days=100,
        )
        stale = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=segments,
            today=date(2026, 3, 18),
            freshness_max_age_days=90,
        )

        self.assertGreater(DOCUMENT_FRESHNESS_MAX_AGE_DAYS, 0)
        self.assertEqual(current["freshness_status"], "current")
        self.assertEqual(stale["freshness_status"], "stale")

    def test_public_document_contract_retains_machine_readable_metadata(self) -> None:
        payload = CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_0001",
                "document_class": "formation_deed",
                **build_document_metadata(
                    document_class="formation_deed",
                    segments=[_segment("ERRICHTUNGSERKLÄRUNG vom 13.01.2020")],
                    today=date(2026, 9, 6),
                ),
            }
        ).model_dump(mode="json")

        self.assertEqual(payload["document_kind"], "formation_deed")
        self.assertEqual(payload["freshness_status"], "historical")
        self.assertEqual(payload["as_of_date"], "2020-01-13")


class DossierSummaryTests(unittest.TestCase):
    def test_distribution_aware_confidence_does_not_collapse_to_weakest_target(self) -> None:
        inputs = [
            {"quality": {"confidence": "high", "evidence_strength": "strong", "evidence_coverage": "complete"}},
            {"quality": {"confidence": "low", "evidence_strength": "weak", "evidence_coverage": "partial"}},
        ]

        self.assertEqual(_aggregate_dossier_quality(inputs)["confidence"], "low")
        self.assertEqual(
            _aggregate_dossier_quality(inputs, distribution_aware=True)["confidence"],
            "medium",
        )

    def test_summary_exposes_complete_partial_review_and_failed_scopes(self) -> None:
        targets = [
            _target("complete"),
            _target("partial", evidence_coverage="partial", ubo_status="partial"),
        ]
        documents = [
            {"source_document_id": "document_complete", "processing_errors": []},
            {"source_document_id": "document_partial", "processing_errors": []},
            {"source_document_id": "document_review", "processing_errors": []},
            {
                "source_document_id": "document_failed",
                "processing_errors": [{"type": "local_processing_failure"}],
            },
        ]

        summary = _build_dossier_result_summary(
            targets=targets,
            documents=documents,
            unresolved_source_document_ids=["document_review", "document_failed"],
        )
        validated = CorporateDossierContract.model_validate(
            {
                "target_count": 2,
                **summary,
            }
        )

        self.assertEqual(validated.result_status, "mixed")
        self.assertEqual(validated.result_scope_count, 4)
        self.assertEqual(
            validated.result_counts.model_dump(),
            {"complete": 1, "partial": 1, "review": 1, "failed": 1},
        )
        self.assertEqual(
            validated.confidence_counts.model_dump(),
            {"high": 2, "medium": 0, "low": 0, "unknown": 0},
        )


if __name__ == "__main__":
    unittest.main()
