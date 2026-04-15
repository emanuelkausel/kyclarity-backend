"""Sequential release-check wrapper for private real-document smoke cases.

This wrapper exists because a single long-running private smoke invocation that
includes multiple multimodal upstream cases is operationally brittle. Running
the local baseline first and then each upstream-required case separately gives a
more stable release signal without changing the underlying private smoke rules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.private_smoke import _case_tier, _load_dataset, run_smoke_suite


def _collect_upstream_case_ids(dataset_path: Path, tier: str | None = None) -> list[str]:
    dataset = _load_dataset(dataset_path)
    case_ids: list[str] = []
    for case in dataset.get("cases", []):
        if not case.get("requires_upstream", False):
            continue
        if tier is not None and _case_tier(case) != tier:
            continue
        case_ids.append(case["case_id"])
    return case_ids


def run_private_release_check(
    dataset_path: Path,
    *,
    include_upstream_required: bool = False,
    tier: str | None = None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []

    baseline_summary = run_smoke_suite(
        dataset_path,
        include_upstream_required=False,
        tier=tier,
    )
    runs.append(
        {
            "label": "baseline",
            "type": "batch",
            "summary": baseline_summary,
        }
    )

    if include_upstream_required:
        for case_id in _collect_upstream_case_ids(dataset_path, tier=tier):
            case_summary = run_smoke_suite(
                dataset_path,
                case_id=case_id,
                include_upstream_required=True,
                tier=tier,
            )
            runs.append(
                {
                    "label": case_id,
                    "type": "upstream_case",
                    "summary": case_summary,
                }
            )

    aggregated_results = [result for run in runs for result in run["summary"]["results"]]
    blocking_cases_failed = sum(1 for result in aggregated_results if not result["passed"] and result["release_blocker"])
    cases_passed = sum(1 for result in aggregated_results if result["passed"])
    cases_failed = sum(1 for result in aggregated_results if not result["passed"])

    failure_categories: dict[str, int] = {}
    result_classifications: dict[str, int] = {}
    tier_summary: dict[str, dict[str, int]] = {}
    category_summary: dict[str, dict[str, int]] = {}

    for result in aggregated_results:
        for category in result["issue_categories"]:
            failure_categories[category] = failure_categories.get(category, 0) + 1
        classification = str(result.get("result_classification") or "unknown")
        result_classifications[classification] = result_classifications.get(classification, 0) + 1

        tier_bucket = tier_summary.setdefault(
            result["tier"],
            {"total": 0, "passed": 0, "failed": 0, "blocking_failed": 0},
        )
        tier_bucket["total"] += 1
        tier_bucket["passed" if result["passed"] else "failed"] += 1
        if not result["passed"] and result["release_blocker"]:
            tier_bucket["blocking_failed"] += 1

        category_bucket = category_summary.setdefault(
            result["category"],
            {"total": 0, "passed": 0, "failed": 0, "blocking_failed": 0},
        )
        category_bucket["total"] += 1
        category_bucket["passed" if result["passed"] else "failed"] += 1
        if not result["passed"] and result["release_blocker"]:
            category_bucket["blocking_failed"] += 1

    return {
        "dataset_version": baseline_summary.get("dataset_version", "private_smoke_v1"),
        "include_upstream_required": include_upstream_required,
        "selected_tier": tier,
        "runs": runs,
        "cases_total": len(aggregated_results),
        "cases_passed": cases_passed,
        "cases_failed": cases_failed,
        "blocking_cases_failed": blocking_cases_failed,
        "release_ready": blocking_cases_failed == 0,
        "failure_categories": dict(sorted(failure_categories.items())),
        "result_classifications": dict(sorted(result_classifications.items())),
        "tier_summary": dict(sorted(tier_summary.items())),
        "category_summary": dict(sorted(category_summary.items())),
        "results": aggregated_results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a stable sequential private release check using local baseline and optional upstream cases."
    )
    parser.add_argument(
        "--dataset",
        default="private_test_data/smoke_cases.json",
        help="Path to the private smoke dataset JSON file. Relative paths resolve from the repo root.",
    )
    parser.add_argument(
        "--include-upstream-required",
        action="store_true",
        help="Run upstream-required cases sequentially after the local baseline.",
    )
    parser.add_argument("--tier", choices=["baseline", "stretch"], help="Restrict the release check to one tier.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    parser.add_argument(
        "--write-summary",
        help="Optional path for a local JSON summary file. Use only ignored local directories.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = repo_root / dataset_path

    summary = run_private_release_check(
        dataset_path,
        include_upstream_required=args.include_upstream_required,
        tier=args.tier,
    )

    if args.write_summary:
        output_path = Path(args.write_summary)
        if not output_path.is_absolute():
            output_path = repo_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Private release check: {summary['cases_passed']}/{summary['cases_total']} cases passed "
            f"(blocking_failed={summary['blocking_cases_failed']}, release_ready={'yes' if summary['release_ready'] else 'no'})"
        )
        print("Runs:")
        for run in summary["runs"]:
            run_summary = run["summary"]
            print(
                f"- {run['label']}: {run_summary['cases_passed']}/{run_summary['cases_total']} passed "
                f"(blocking_failed={run_summary['blocking_cases_failed']})"
            )
        if summary["failure_categories"]:
            print("Failure categories:")
            for category, count in summary["failure_categories"].items():
                print(f"- {category}: {count}")
        if summary["result_classifications"]:
            print("Result classifications:")
            for category, count in summary["result_classifications"].items():
                print(f"- {category}: {count}")

    return 0 if summary["blocking_cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
