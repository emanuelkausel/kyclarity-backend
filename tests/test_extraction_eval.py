"""Regression tests for the extraction quality evaluation harness."""

from __future__ import annotations

import unittest
from pathlib import Path

from evals.extraction_quality import DATASET_PATH, run_dataset


class ExtractionEvalHarnessTests(unittest.TestCase):
    def test_single_capital_case_passes(self):
        report = run_dataset(dataset_path=DATASET_PATH, case_id="capital_company_ownership")

        self.assertEqual(report["totals"]["cases"], 1)
        self.assertEqual(report["totals"]["passed_cases"], 1)
        self.assertEqual(report["aggregate_metrics"]["target_accuracy"], 1.0)
        self.assertEqual(report["aggregate_metrics"]["output_validity_rate"], 1.0)

    def test_alias_case_passes_after_dedupe_fix(self):
        report = run_dataset(dataset_path=DATASET_PATH, case_id="alias_person_dedupe")

        self.assertEqual(report["totals"]["cases"], 1)
        self.assertEqual(report["totals"]["passed_cases"], 1)
        result = report["results"][0]
        self.assertTrue(result["passed"])
        self.assertFalse(result["ownership_mismatches"])
        self.assertFalse(result["ubo_missing"])

    def test_expanded_dataset_tracks_failure_categories(self):
        report = run_dataset(dataset_path=DATASET_PATH)

        self.assertEqual(report["dataset_version"], "v2")
        self.assertGreaterEqual(report["totals"]["cases"], 12)
        self.assertIn("failure_category_counts", report)
        self.assertLessEqual(report["totals"]["passed_cases"], report["totals"]["cases"])

    def test_dataset_uses_only_synthetic_text_fixtures(self):
        dataset = DATASET_PATH.read_text(encoding="utf-8")

        self.assertIn("evals/fixtures/inputs/", dataset)
        self.assertNotIn(".pdf", dataset.lower())
        self.assertNotIn(".png", dataset.lower())


if __name__ == "__main__":
    unittest.main()
