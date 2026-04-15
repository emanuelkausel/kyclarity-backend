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

    def test_alias_case_currently_surfaces_known_dedupe_gap(self):
        report = run_dataset(dataset_path=DATASET_PATH, case_id="alias_person_dedupe")

        self.assertEqual(report["totals"]["cases"], 1)
        self.assertEqual(report["totals"]["passed_cases"], 0)
        result = report["results"][0]
        self.assertFalse(result["passed"])
        self.assertTrue(result["ownership_mismatches"])
        self.assertTrue(result["ubo_missing"])

    def test_dataset_uses_only_synthetic_text_fixtures(self):
        dataset = DATASET_PATH.read_text(encoding="utf-8")

        self.assertIn("evals/fixtures/inputs/", dataset)
        self.assertNotIn(".pdf", dataset.lower())
        self.assertNotIn(".png", dataset.lower())


if __name__ == "__main__":
    unittest.main()

