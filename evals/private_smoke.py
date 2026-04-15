"""Private smoke-test harness for real document regression checks.

This runner is intentionally separate from the public gold eval suite:
- datasets live outside git
- case summaries stay privacy-safe
- operators can validate real OCR/layout behaviour before releases
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config.runtime import UploadedFilePayload
from evals.extraction_quality import (
    REQUIRED_PAYLOAD_KEYS,
    _build_normalized_snapshot,
    _coerce_payload_for_eval,
    _normalize_entity_record,
    _normalize_expected_entity,
    _normalize_expected_relationship,
    _normalize_expected_ubo,
    _normalize_reference_name,
)
from services.extraction_service import extract_payload_from_uploads


@dataclass
class SmokeCaseResult:
    case_id: str
    passed: bool
    requires_upstream: bool
    issue_categories: list[str]
    entity_expected: int
    entity_found: int
    relationship_expected: int
    relationship_found: int
    ubo_expected: int
    ubo_found: int
    target_checked: bool
    target_matched: bool
    payload_valid: bool


def _load_dataset(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_case_payloads(case: dict[str, Any], dataset_path: Path) -> list[UploadedFilePayload]:
    dataset_dir = dataset_path.parent
    payloads: list[UploadedFilePayload] = []
    for fixture in case["fixtures"]:
        raw_path = Path(fixture["path"])
        resolved = raw_path if raw_path.is_absolute() else (dataset_dir / raw_path)
        payloads.append(
            UploadedFilePayload(
                filename=resolved.name,
                content_type=fixture.get("content_type", "application/octet-stream"),
                raw=resolved.read_bytes(),
            )
        )
    return payloads


def _run_case(case: dict[str, Any], dataset_path: Path) -> dict[str, Any]:
    return asyncio.run(extract_payload_from_uploads(_resolve_case_payloads(case, dataset_path)))


def _record_counter(records: list[dict[str, Any]], key_fields: tuple[str, ...]) -> Counter[tuple[Any, ...]]:
    return Counter(tuple(record.get(field) for field in key_fields) for record in records)


def evaluate_smoke_case_payload(case: dict[str, Any], payload: dict[str, Any]) -> SmokeCaseResult:
    normalized_payload = _coerce_payload_for_eval(payload)
    payload_valid = REQUIRED_PAYLOAD_KEYS.issubset(normalized_payload)
    snapshot = _build_normalized_snapshot(payload)
    expectations = case.get("expectations", {})

    issue_categories: list[str] = []

    expected_entities = [_normalize_expected_entity(item) for item in expectations.get("entities", [])]
    entity_expected_counter = _record_counter(expected_entities, ("type", "name_key"))
    entity_found_counter = _record_counter(snapshot["entities"], ("type", "name_key"))
    entity_found = sum(min(count, entity_found_counter.get(key, 0)) for key, count in entity_expected_counter.items())
    if entity_found < sum(entity_expected_counter.values()):
        issue_categories.append("missing_expected_entities")

    expected_relationships = [_normalize_expected_relationship(item) for item in expectations.get("relationships", [])]
    relationship_expected_counter = _record_counter(expected_relationships, ("type", "from_key", "to_key"))
    relationship_found_counter = _record_counter(snapshot["relationships"], ("type", "from_key", "to_key"))
    relationship_found = sum(
        min(count, relationship_found_counter.get(key, 0)) for key, count in relationship_expected_counter.items()
    )
    if relationship_found < sum(relationship_expected_counter.values()):
        issue_categories.append("missing_expected_relationships")

    expected_ubos = [_normalize_expected_ubo(item) for item in expectations.get("ubos", [])]
    ubo_expected_counter = _record_counter(expected_ubos, ("person_key", "is_fallback_ubo"))
    ubo_found_counter = _record_counter(snapshot["ubos"], ("person_key", "is_fallback_ubo"))
    ubo_found = sum(min(count, ubo_found_counter.get(key, 0)) for key, count in ubo_expected_counter.items())
    if ubo_found < sum(ubo_expected_counter.values()):
        issue_categories.append("missing_expected_ubos")

    target_expected = expectations.get("target_entity")
    target_checked = target_expected is not None
    target_matched = True
    if target_checked:
        target_matched = snapshot["target_entity_key"] == _normalize_reference_name(target_expected)
        if not target_matched:
            issue_categories.append("target_entity_mismatch")

    forbidden_entities = [_normalize_entity_record(item) for item in expectations.get("forbidden_entities", [])]
    forbidden_entity_counter = _record_counter(forbidden_entities, ("type", "name_key"))
    if any(entity_found_counter.get(key, 0) >= count for key, count in forbidden_entity_counter.items()):
        issue_categories.append("forbidden_entities_present")

    forbidden_relationships = [
        _normalize_expected_relationship(item) for item in expectations.get("forbidden_relationships", [])
    ]
    forbidden_relationship_counter = _record_counter(
        forbidden_relationships,
        ("type", "from_key", "to_key"),
    )
    if any(relationship_found_counter.get(key, 0) >= count for key, count in forbidden_relationship_counter.items()):
        issue_categories.append("forbidden_relationships_present")

    if not payload_valid:
        issue_categories.append("payload_invalid")

    return SmokeCaseResult(
        case_id=case["case_id"],
        passed=not issue_categories,
        requires_upstream=bool(case.get("requires_upstream", False)),
        issue_categories=sorted(set(issue_categories)),
        entity_expected=sum(entity_expected_counter.values()),
        entity_found=entity_found,
        relationship_expected=sum(relationship_expected_counter.values()),
        relationship_found=relationship_found,
        ubo_expected=sum(ubo_expected_counter.values()),
        ubo_found=ubo_found,
        target_checked=target_checked,
        target_matched=target_matched,
        payload_valid=payload_valid,
    )


def run_smoke_suite(
    dataset_path: Path,
    case_id: str | None = None,
    *,
    include_upstream_required: bool = False,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    selected_cases = dataset.get("cases", [])
    if case_id is not None:
        selected_cases = [case for case in selected_cases if case["case_id"] == case_id]
    elif not include_upstream_required:
        selected_cases = [case for case in selected_cases if not case.get("requires_upstream", False)]
    if not selected_cases:
        if case_id is not None:
            raise SystemExit(f"No private smoke cases matched for dataset {dataset_path} and case {case_id!r}.")
        raise SystemExit(
            f"No private smoke cases matched for dataset {dataset_path}. "
            "Use --include-upstream-required to include cases that depend on upstream extraction."
        )

    results: list[SmokeCaseResult] = []
    category_counter: Counter[str] = Counter()
    for case in selected_cases:
        payload = _run_case(case, dataset_path)
        result = evaluate_smoke_case_payload(case, payload)
        results.append(result)
        category_counter.update(result.issue_categories)

    summary = {
        "dataset_version": dataset.get("version", "private_smoke_v1"),
        "include_upstream_required": include_upstream_required,
        "cases_total": len(results),
        "cases_passed": sum(1 for result in results if result.passed),
        "cases_failed": sum(1 for result in results if not result.passed),
        "failure_categories": dict(sorted(category_counter.items())),
        "results": [asdict(result) for result in results],
    }
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run privacy-safe private smoke tests on local document corpora.")
    parser.add_argument(
        "--dataset",
        default="private_test_data/smoke_cases.json",
        help="Path to the private smoke dataset JSON file. Relative paths resolve from the repo root.",
    )
    parser.add_argument("--case", help="Run only one smoke case by case_id.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    parser.add_argument(
        "--include-upstream-required",
        action="store_true",
        help="Include cases marked requires_upstream=true. Use this only with a configured OPENAI_API_KEY.",
    )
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

    summary = run_smoke_suite(
        dataset_path,
        case_id=args.case,
        include_upstream_required=args.include_upstream_required,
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
            f"Private smoke suite: {summary['cases_passed']}/{summary['cases_total']} cases passed"
        )
        if summary["failure_categories"]:
            print("Failure categories:")
            for category, count in summary["failure_categories"].items():
                print(f"- {category}: {count}")
        for result in summary["results"]:
            status = "PASS" if result["passed"] else "FAIL"
            issues = ",".join(result["issue_categories"]) or "none"
            print(f"- {status} {result['case_id']} issues={issues}")

    return 0 if summary["cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
