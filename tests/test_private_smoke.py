from __future__ import annotations

import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from evals.private_smoke import evaluate_smoke_case_payload, run_smoke_suite


class PrivateSmokeTests(unittest.TestCase):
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
        self.assertTrue(result.target_checked)
        self.assertTrue(result.target_matched)
        self.assertTrue(result.payload_valid)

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

    def test_run_smoke_suite_skips_upstream_required_cases_by_default(self):
        dataset = {
            "version": "private_smoke_v1",
            "cases": [
                {
                    "case_id": "local_case",
                    "fixtures": [],
                    "expectations": {},
                },
                {
                    "case_id": "upstream_case",
                    "fixtures": [],
                    "expectations": {},
                    "requires_upstream": True,
                },
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(
                __import__("json").dumps(dataset),
                encoding="utf-8",
            )

            import evals.private_smoke as private_smoke

            original_run_case = private_smoke._run_case
            private_smoke._run_case = lambda case, _dataset_path: {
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
