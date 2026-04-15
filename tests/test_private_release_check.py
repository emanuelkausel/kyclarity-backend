from __future__ import annotations

import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from evals.private_release_check import run_private_release_check


class PrivateReleaseCheckTests(unittest.TestCase):
    def test_release_check_runs_baseline_then_upstream_cases_sequentially(self):
        dataset = {
            "version": "private_smoke_v2",
            "cases": [
                {
                    "case_id": "baseline_case",
                    "category": "register",
                    "tier": "baseline",
                    "fixtures": [],
                    "expectations": {},
                },
                {
                    "case_id": "upstream_case_a",
                    "category": "organigram",
                    "tier": "stretch",
                    "fixtures": [],
                    "expectations": {},
                    "requires_upstream": True,
                },
                {
                    "case_id": "upstream_case_b",
                    "category": "register_scan",
                    "tier": "stretch",
                    "fixtures": [],
                    "expectations": {},
                    "requires_upstream": True,
                },
            ],
        }
        with TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "smoke_cases.json"
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            import evals.private_release_check as private_release_check

            original_run_smoke_suite = private_release_check.run_smoke_suite
            calls: list[tuple[str | None, bool, str | None]] = []

            def fake_run_smoke_suite(path, case_id=None, *, include_upstream_required=False, tier=None):
                calls.append((case_id, include_upstream_required, tier))
                result_id = case_id or "baseline_case"
                return {
                    "dataset_version": "private_smoke_v2",
                    "cases_total": 1,
                    "cases_passed": 1,
                    "cases_failed": 0,
                    "blocking_cases_failed": 0,
                    "release_ready": True,
                    "failure_categories": {},
                    "tier_summary": {},
                    "category_summary": {},
                    "results": [
                        {
                            "case_id": result_id,
                            "category": "register",
                            "tier": "baseline" if case_id is None else "stretch",
                            "release_blocker": case_id is None,
                            "passed": True,
                            "requires_upstream": case_id is not None,
                            "issue_categories": [],
                            "failed_checks": [],
                            "entity_expected": 0,
                            "entity_found": 0,
                            "relationship_expected": 0,
                            "relationship_found": 0,
                            "ubo_expected": 0,
                            "ubo_found": 0,
                            "target_checked": False,
                            "target_matched": True,
                            "payload_valid": True,
                            "document_result_type": "corporate",
                            "upstream_failure": False,
                            "upstream_failure_types": [],
                            "processing_failure_categories": [],
                            "degraded": False,
                            "retry_used": False,
                            "result_classification": "pass",
                        }
                    ],
                }

            private_release_check.run_smoke_suite = fake_run_smoke_suite
            try:
                summary = run_private_release_check(dataset_path, include_upstream_required=True)
            finally:
                private_release_check.run_smoke_suite = original_run_smoke_suite

            self.assertEqual(
                calls,
                [
                    (None, False, None),
                    ("upstream_case_a", True, None),
                    ("upstream_case_b", True, None),
                ],
            )
            self.assertEqual(summary["cases_total"], 3)
            self.assertEqual(summary["cases_passed"], 3)
            self.assertTrue(summary["release_ready"])
            self.assertEqual([run["label"] for run in summary["runs"]], ["baseline", "upstream_case_a", "upstream_case_b"])
            self.assertEqual(summary["result_classifications"], {"pass": 3})

    def test_release_check_can_stay_local_only(self):
        dataset = {
            "version": "private_smoke_v2",
            "cases": [
                {
                    "case_id": "baseline_case",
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
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            import evals.private_release_check as private_release_check

            original_run_smoke_suite = private_release_check.run_smoke_suite
            calls: list[tuple[str | None, bool, str | None]] = []

            def fake_run_smoke_suite(path, case_id=None, *, include_upstream_required=False, tier=None):
                calls.append((case_id, include_upstream_required, tier))
                return {
                    "dataset_version": "private_smoke_v2",
                    "cases_total": 1,
                    "cases_passed": 1,
                    "cases_failed": 0,
                    "blocking_cases_failed": 0,
                    "release_ready": True,
                    "failure_categories": {},
                    "tier_summary": {},
                    "category_summary": {},
                    "results": [
                        {
                            "case_id": "baseline_case",
                            "category": "register",
                            "tier": "baseline",
                            "release_blocker": True,
                            "passed": True,
                            "requires_upstream": False,
                            "issue_categories": [],
                            "failed_checks": [],
                            "entity_expected": 0,
                            "entity_found": 0,
                            "relationship_expected": 0,
                            "relationship_found": 0,
                            "ubo_expected": 0,
                            "ubo_found": 0,
                            "target_checked": False,
                            "target_matched": True,
                            "payload_valid": True,
                            "document_result_type": "corporate",
                            "upstream_failure": False,
                            "upstream_failure_types": [],
                            "processing_failure_categories": [],
                            "degraded": False,
                            "retry_used": False,
                            "result_classification": "pass",
                        }
                    ],
                }

            private_release_check.run_smoke_suite = fake_run_smoke_suite
            try:
                summary = run_private_release_check(dataset_path, include_upstream_required=False)
            finally:
                private_release_check.run_smoke_suite = original_run_smoke_suite

            self.assertEqual(calls, [(None, False, None)])
            self.assertEqual(summary["cases_total"], 1)
            self.assertEqual([run["label"] for run in summary["runs"]], ["baseline"])
