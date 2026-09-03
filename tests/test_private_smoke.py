from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from pathlib import Path
from tempfile import TemporaryDirectory

from evals.private_smoke import evaluate_smoke_case_payload, run_smoke_suite


class PrivateSmokeTests(unittest.TestCase):
    def test_exact_only_entity_collision_fails_before_extraction(self):
        dataset = {
            "version": "synthetic_smoke_v1",
            "cases": [
                {
                    "case_id": "synthetic_exact_entity_collision",
                    "fixtures": [],
                    "expectations": {
                        "exact_entities": [
                            {"type": "company", "name": "Synthetic Alpha Holdings GmbH"}
                        ],
                        "forbidden_entities": [
                            {"type": "company", "name": "Synthetic Alpha Holdings Gmbi"}
                        ],
                    },
                }
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            with patch(
                "evals.private_smoke._run_case",
                side_effect=AssertionError("invalid contracts must fail before extraction"),
            ) as run_case:
                with self.assertRaisesRegex(ValueError, "entity collision"):
                    run_smoke_suite(dataset_path)

            run_case.assert_not_called()

    def test_normalized_required_forbidden_collision_fails_before_extraction(self):
        dataset = {
            "version": "synthetic_smoke_v1",
            "cases": [
                {
                    "case_id": "synthetic_relationship_collision",
                    "fixtures": [],
                    "expectations": {
                        "relationships": [
                            {
                                "type": "owns",
                                "from": "Synthetic Alpha Holdings GmbH",
                                "to": "Synthetic Workshop Operations GmbH",
                            }
                        ],
                        "forbidden_relationships": [
                            {
                                "type": "owns",
                                "from": "Synthetic Alpha Holdings Gmbi",
                                "to": "Synthetic Workshop Operations GmbH",
                            }
                        ],
                    },
                }
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            with patch(
                "evals.private_smoke._run_case",
                side_effect=AssertionError("invalid contracts must fail before extraction"),
            ) as run_case:
                with self.assertRaisesRegex(ValueError, "relationship collision"):
                    run_smoke_suite(dataset_path)

            run_case.assert_not_called()

    def test_exact_entity_spelling_catches_normalization_equivalent_synthetic_typo(self):
        case = {
            "case_id": "synthetic_entity_spelling",
            "fixtures": [],
            "expectations": {
                "entities": [{"type": "company", "name": "Synthetic Alpha Holdings GmbH"}],
                "exact_entities": [{"type": "company", "name": "Synthetic Alpha Holdings GmbH"}],
            },
        }
        payload = {
            "entities": [{"type": "company", "name": "Synthetic Alpha Holdings Gmbi"}],
            "relationships": [],
            "graph": {"target_entity_id": None},
            "ubo_analysis": {"target_entity": None, "ubo_list": []},
        }

        result = evaluate_smoke_case_payload(case, payload)

        # Normalized presence intentionally accepts the OCR-equivalent token;
        # the explicit serialized-spelling check must still fail it.
        self.assertEqual(result.entity_found, 1)
        self.assertEqual(result.issue_categories, ["exact_entity_spelling_mismatch"])
        self.assertEqual(result.failed_checks, ["entities_exact_spelling"])

        payload["entities"][0]["name"] = "Synthetic Alpha Holdings GmbH"
        self.assertTrue(evaluate_smoke_case_payload(case, payload).passed)

    def test_smoke_case_reports_only_categories_and_counts(self):
        case = {
            "case_id": "ocr_scan_case",
            "fixtures": [],
            "expectations": {
                "target_entity": "Registry Example GmbH",
                "entities": [
                    {"type": "company", "name": "Registry Example GmbH"},
                    {"type": "person", "name": "Jordan Example"},
                ],
                "relationships": [
                    {"type": "owns", "from": "Jordan Example", "to": "Registry Example GmbH"}
                ],
                "ubos": [
                    {"person_name": "Jordan Example", "is_fallback_ubo": False}
                ],
                "forbidden_entities": [
                    {"type": "person", "name": "Registry Example GmbH"}
                ],
            },
        }
        payload = {
            "graph": {"target_entity_id": "company_registry_example_gmbh"},
            "entities": [
                {"type": "company", "name": "Registry Example GmbH"},
                {"type": "person", "name": "Jordan Example"},
            ],
            "relationships": [
                {"type": "owns", "from": "Jordan Example", "to": "Registry Example GmbH"}
            ],
            "ubo_analysis": {
                "target_entity": "Registry Example GmbH",
                "target_entity_id": "company_registry_example_gmbh",
                "ubo_list": [
                    {
                        "person_name": "Jordan Example",
                        "total_effective_ownership_percent": 100.0,
                        "is_fallback_ubo": False,
                    }
                ],
            },
        }

        result = evaluate_smoke_case_payload(case, payload)

        self.assertTrue(result.passed)
        self.assertEqual(result.issue_categories, [])
        self.assertEqual(result.entity_expected, 2)
        self.assertEqual(result.entity_found, 2)
        self.assertEqual(result.relationship_expected, 1)
        self.assertEqual(result.relationship_found, 1)
        self.assertEqual(result.ubo_expected, 1)
        self.assertEqual(result.ubo_found, 1)
        self.assertEqual(result.category, "uncategorized")
        self.assertEqual(result.tier, "baseline")
        self.assertTrue(result.release_blocker)
        self.assertTrue(result.target_checked)
        self.assertTrue(result.target_matched)
        self.assertTrue(result.payload_valid)
        self.assertEqual(result.failed_checks, [])
        self.assertIsNone(result.document_result_type)
        self.assertFalse(result.upstream_failure)
        self.assertEqual(result.upstream_failure_types, [])
        self.assertEqual(result.processing_failure_categories, [])
        self.assertFalse(result.degraded)
        self.assertFalse(result.retry_used)
        self.assertEqual(result.result_classification, "pass")

    def test_smoke_case_flags_missing_and_forbidden_records(self):
        case = {
            "case_id": "broken_case",
            "fixtures": [],
            "expectations": {
                "target_entity": "Registry Example GmbH",
                "entities": [{"type": "company", "name": "Registry Example GmbH"}],
                "relationships": [
                    {"type": "owns", "from": "Jordan Example", "to": "Registry Example GmbH"}
                ],
                "ubos": [{"person_name": "Jordan Example", "is_fallback_ubo": False}],
                "forbidden_entities": [{"type": "person", "name": "Registry Example GmbH"}],
            },
        }
        payload = {
            "graph": {"target_entity_id": None},
            "entities": [{"type": "person", "name": "Registry Example GmbH"}],
            "relationships": [],
            "ubo_analysis": {"target_entity": "Wrong Target GmbH", "ubo_list": []},
        }

        result = evaluate_smoke_case_payload(case, payload)

        self.assertFalse(result.passed)
        self.assertEqual(
            result.issue_categories,
            [
                "forbidden_entities_present",
                "missing_expected_entities",
                "missing_expected_relationships",
                "missing_expected_ubos",
                "target_entity_mismatch",
            ],
        )
        self.assertEqual(
            result.failed_checks,
            [
                "entities_presence",
                "forbidden_entities",
                "relationships_presence",
                "target_entity",
                "ubos_presence",
            ],
        )

    def test_smoke_case_reports_upstream_availability_separately(self):
        case = {
            "case_id": "upstream_case",
            "fixtures": [],
            "expectations": {
                "document_result_type": "corporate",
                "required_sections": ["corporate_result"],
                "minimum_entity_count": 1,
            },
        }
        payload = {
            "document_result_type": "mixed",
            "graph": {"target_entity_id": None},
            "entities": [],
            "relationships": [],
            "ubo_analysis": {"target_entity": None, "ubo_list": []},
            "processing_errors": [
                {"upstream_service": "openai", "type": "connection", "stage": "entity_extraction"}
            ],
            "partial": True,
        }

        result = evaluate_smoke_case_payload(case, payload)

        self.assertFalse(result.passed)
        self.assertTrue(result.upstream_failure)
        self.assertEqual(result.upstream_failure_types, ["connection"])
        self.assertIn("upstream_unavailable", result.issue_categories)
        self.assertIn("upstream_availability", result.failed_checks)
        self.assertEqual(result.processing_failure_categories, ["availability_failure"])
        self.assertTrue(result.degraded)
        self.assertEqual(result.result_classification, "inconclusive")

    def test_smoke_case_reports_content_failure_separately_from_availability(self):
        case = {
            "case_id": "content_case",
            "fixtures": [],
            "expectations": {
                "document_result_type": "corporate",
                "minimum_entity_count": 1,
            },
        }
        payload = {
            "document_result_type": "corporate",
            "graph": {"target_entity_id": None},
            "entities": [],
            "relationships": [],
            "ubo_analysis": {"target_entity": None, "ubo_list": []},
            "partial": True,
            "processing_errors": [
                {"type": "content_insufficiency", "failure_category": "content_insufficiency", "retry_attempt": 1}
            ],
        }

        result = evaluate_smoke_case_payload(case, payload)

        self.assertFalse(result.passed)
        self.assertFalse(result.upstream_failure)
        self.assertEqual(result.processing_failure_categories, ["content_insufficiency"])
        self.assertTrue(result.degraded)
        self.assertFalse(result.retry_used)
        self.assertEqual(result.result_classification, "content_fail")

    def test_run_smoke_suite_reports_release_gate_by_tier(self):
        dataset = {
            "version": "private_smoke_v1",
            "cases": [
                {
                    "case_id": "baseline_case",
                    "category": "register",
                    "tier": "baseline",
                    "fixtures": [],
                    "expectations": {"minimum_entity_count": 1},
                },
                {
                    "case_id": "stretch_case",
                    "category": "identity",
                    "tier": "stretch",
                    "fixtures": [],
                    "expectations": {"minimum_entity_count": 1},
                },
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(
                json.dumps(dataset),
                encoding="utf-8",
            )

            import evals.private_smoke as private_smoke

            original_run_case = private_smoke._run_case
            payloads = {
                "baseline_case": {
                    "document_result_type": "corporate",
                    "graph": {"target_entity_id": None},
                    "entities": [{"type": "company", "name": "Example GmbH"}],
                    "relationships": [],
                    "ubo_analysis": {"target_entity": None, "ubo_list": []},
                },
                "stretch_case": {
                    "document_result_type": "identity",
                    "graph": {"target_entity_id": None},
                    "entities": [],
                    "relationships": [],
                    "ubo_analysis": {"target_entity": None, "ubo_list": []},
                },
            }
            private_smoke._run_case = lambda case, _dataset_path: payloads[case["case_id"]]
            try:
                summary = run_smoke_suite(dataset_path)
                self.assertEqual(summary["cases_total"], 2)
                self.assertEqual(summary["cases_passed"], 1)
                self.assertEqual(summary["cases_failed"], 1)
                self.assertEqual(summary["blocking_cases_failed"], 0)
                self.assertTrue(summary["release_ready"])
                self.assertEqual(summary["tier_summary"]["baseline"]["passed"], 1)
                self.assertEqual(summary["tier_summary"]["stretch"]["failed"], 1)
                self.assertEqual(summary["category_summary"]["register"]["passed"], 1)
                self.assertEqual(summary["category_summary"]["identity"]["failed"], 1)

                baseline_only = run_smoke_suite(dataset_path, tier="baseline")
                self.assertEqual(baseline_only["cases_total"], 1)
                self.assertEqual(baseline_only["results"][0]["case_id"], "baseline_case")
            finally:
                private_smoke._run_case = original_run_case

    def test_run_smoke_suite_skips_upstream_required_cases_by_default(self):
        dataset = {
            "version": "private_smoke_v1",
            "cases": [
                {
                    "case_id": "local_case",
                    "category": "register",
                    "tier": "baseline",
                    "fixtures": [],
                    "expectations": {},
                },
                {
                    "case_id": "upstream_case",
                    "category": "organigram",
                    "tier": "stretch",
                    "fixtures": [],
                    "expectations": {},
                    "requires_upstream": True,
                },
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(
                json.dumps(dataset),
                encoding="utf-8",
            )

            import evals.private_smoke as private_smoke

            original_run_case = private_smoke._run_case
            private_smoke._run_case = lambda case, _dataset_path: {
                "document_result_type": "corporate",
                "graph": {"target_entity_id": None},
                "entities": [],
                "relationships": [],
                "ubo_analysis": {"target_entity": None, "ubo_list": []},
            }
            try:
                summary = run_smoke_suite(dataset_path)
                self.assertEqual(summary["cases_total"], 1)
                self.assertEqual(summary["results"][0]["case_id"], "local_case")

                full_summary = run_smoke_suite(dataset_path, include_upstream_required=True)
                self.assertEqual(full_summary["cases_total"], 2)
                self.assertEqual(
                    {result["case_id"] for result in full_summary["results"]},
                    {"local_case", "upstream_case"},
                )
            finally:
                private_smoke._run_case = original_run_case


if __name__ == "__main__":
    unittest.main()
