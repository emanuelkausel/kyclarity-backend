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
from domain.normalization import normalize_whitespace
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
    category: str
    tier: str
    release_blocker: bool
    passed: bool
    requires_upstream: bool
    issue_categories: list[str]
    failed_checks: list[str]
    entity_expected: int
    entity_found: int
    relationship_expected: int
    relationship_found: int
    ubo_expected: int
    ubo_found: int
    target_checked: bool
    target_matched: bool
    payload_valid: bool
    document_result_type: str | None
    upstream_failure: bool
    upstream_failure_types: list[str]
    processing_failure_categories: list[str]
    degraded: bool
    retry_used: bool
    result_classification: str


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


def _case_tier(case: dict[str, Any]) -> str:
    return str(case.get("tier") or "baseline").strip().lower() or "baseline"


def _case_release_blocker(case: dict[str, Any]) -> bool:
    if "release_blocker" in case:
        return bool(case["release_blocker"])
    return _case_tier(case) == "baseline"


def _record_counter(records: list[dict[str, Any]], key_fields: tuple[str, ...]) -> Counter[tuple[Any, ...]]:
    return Counter(tuple(record.get(field) for field in key_fields) for record in records)


def _validate_expectation_contract(case: dict[str, Any]) -> None:
    """Reject smoke contracts whose normalized requirements contradict forbiddens."""

    expectations = case.get("expectations", {})
    # ``exact_entities`` strengthens serialized spelling checks, but each item
    # is still a required entity for normalized contract linting. Otherwise an
    # exact-only requirement could contradict a forbidden OCR-equivalent name
    # and reach extraction before the contradiction is noticed.
    required_entity_items = [
        *expectations.get("entities", []),
        *expectations.get("exact_entities", []),
    ]
    required_entities = {
        (item["type"], item["name_key"])
        for item in map(_normalize_expected_entity, required_entity_items)
    }
    forbidden_entities = {
        (item["type"], item["name_key"])
        for item in map(_normalize_entity_record, expectations.get("forbidden_entities", []))
    }
    if required_entities.intersection(forbidden_entities):
        raise ValueError(
            f"Smoke case {case.get('case_id', '<unknown>')!r} has a normalized "
            "required/forbidden entity collision."
        )

    relationship_fields = ("type", "from_key", "to_key")
    required_relationships = {
        tuple(item[field] for field in relationship_fields)
        for item in map(_normalize_expected_relationship, expectations.get("relationships", []))
    }
    forbidden_relationships = {
        tuple(item[field] for field in relationship_fields)
        for item in map(_normalize_expected_relationship, expectations.get("forbidden_relationships", []))
    }
    if required_relationships.intersection(forbidden_relationships):
        raise ValueError(
            f"Smoke case {case.get('case_id', '<unknown>')!r} has a normalized "
            "required/forbidden relationship collision."
        )


def _extract_upstream_failure_types(payload: dict[str, Any]) -> list[str]:
    failures: set[str] = set()
    for entry in payload.get("processing_errors") or []:
        upstream_service = str(entry.get("upstream_service") or "")
        failure_type = str(entry.get("type") or "")
        if upstream_service == "openai" and failure_type in {"connection", "timeout", "rate_limit"}:
            failures.add(failure_type)
    return sorted(failures)


def _extract_processing_failure_categories(payload: dict[str, Any]) -> list[str]:
    type_to_category = {
        "connection": "availability_failure",
        "timeout": "timeout",
        "rate_limit": "rate_limit",
        "invalid_response": "malformed_response",
        "content_insufficiency": "content_insufficiency",
        "minimization_starvation": "minimization_starvation",
        "preprocessing_failure": "local_preprocessing_failure",
    }
    categories = set()
    for entry in payload.get("processing_errors") or []:
        explicit = str(entry.get("failure_category") or "").strip()
        if explicit:
            categories.add(explicit)
            continue
        fallback = type_to_category.get(str(entry.get("type") or "").strip())
        if fallback:
            categories.add(fallback)
    return sorted(category for category in categories if category)


def evaluate_smoke_case_payload(case: dict[str, Any], payload: dict[str, Any]) -> SmokeCaseResult:
    _validate_expectation_contract(case)
    normalized_payload = _coerce_payload_for_eval(payload)
    payload_valid = REQUIRED_PAYLOAD_KEYS.issubset(normalized_payload)
    snapshot = _build_normalized_snapshot(payload)
    expectations = case.get("expectations", {})

    issue_categories: list[str] = []
    failed_checks: list[str] = []
    result_type = payload.get("document_result_type")
    upstream_failure_types = _extract_upstream_failure_types(payload)
    upstream_failure = bool(upstream_failure_types)
    processing_failure_categories = _extract_processing_failure_categories(payload)
    degraded = bool(payload.get("partial")) or bool(payload.get("degraded"))
    retry_used = any(int(entry.get("retry_attempt") or 0) > 1 for entry in payload.get("processing_errors") or [])

    expected_entities = [_normalize_expected_entity(item) for item in expectations.get("entities", [])]
    entity_expected_counter = _record_counter(expected_entities, ("type", "name_key"))
    entity_found_counter = _record_counter(snapshot["entities"], ("type", "name_key"))
    entity_found = sum(min(count, entity_found_counter.get(key, 0)) for key, count in entity_expected_counter.items())
    if entity_found < sum(entity_expected_counter.values()):
        issue_categories.append("missing_expected_entities")
        failed_checks.append("entities_presence")

    exact_expected_entities = Counter(
        (str(item.get("type") or ""), normalize_whitespace(item.get("name") or ""))
        for item in expectations.get("exact_entities", [])
    )
    exact_found_entities = Counter(
        (str(item.get("type") or ""), normalize_whitespace(item.get("name") or ""))
        for item in normalized_payload.get("entities", [])
        if isinstance(item, dict)
    )
    if any(exact_found_entities.get(key, 0) < count for key, count in exact_expected_entities.items()):
        issue_categories.append("exact_entity_spelling_mismatch")
        failed_checks.append("entities_exact_spelling")

    expected_relationships = [_normalize_expected_relationship(item) for item in expectations.get("relationships", [])]
    relationship_expected_counter = _record_counter(expected_relationships, ("type", "from_key", "to_key"))
    relationship_found_counter = _record_counter(snapshot["relationships"], ("type", "from_key", "to_key"))
    relationship_found = sum(
        min(count, relationship_found_counter.get(key, 0)) for key, count in relationship_expected_counter.items()
    )
    if relationship_found < sum(relationship_expected_counter.values()):
        issue_categories.append("missing_expected_relationships")
        failed_checks.append("relationships_presence")

    expected_ubos = [_normalize_expected_ubo(item) for item in expectations.get("ubos", [])]
    ubo_expected_counter = _record_counter(expected_ubos, ("person_key", "is_fallback_ubo"))
    ubo_found_counter = _record_counter(snapshot["ubos"], ("person_key", "is_fallback_ubo"))
    ubo_found = sum(min(count, ubo_found_counter.get(key, 0)) for key, count in ubo_expected_counter.items())
    if ubo_found < sum(ubo_expected_counter.values()):
        issue_categories.append("missing_expected_ubos")
        failed_checks.append("ubos_presence")

    minimum_entity_count = int(expectations.get("minimum_entity_count", 0) or 0)
    if minimum_entity_count and len(snapshot["entities"]) < minimum_entity_count:
        issue_categories.append("minimum_entity_count_not_met")
        failed_checks.append("minimum_entity_count")

    minimum_relationship_count = int(expectations.get("minimum_relationship_count", 0) or 0)
    if minimum_relationship_count and len(snapshot["relationships"]) < minimum_relationship_count:
        issue_categories.append("minimum_relationship_count_not_met")
        failed_checks.append("minimum_relationship_count")

    minimum_ubo_count = int(expectations.get("minimum_ubo_count", 0) or 0)
    if minimum_ubo_count and len(snapshot["ubos"]) < minimum_ubo_count:
        issue_categories.append("minimum_ubo_count_not_met")
        failed_checks.append("minimum_ubo_count")

    target_expected = expectations.get("target_entity")
    target_checked = target_expected is not None
    target_matched = True
    if target_checked:
        target_matched = snapshot["target_entity_key"] == _normalize_reference_name(target_expected)
        if not target_matched:
            issue_categories.append("target_entity_mismatch")
            failed_checks.append("target_entity")

    expected_result_type = expectations.get("document_result_type")
    if expected_result_type is not None and result_type != expected_result_type:
        issue_categories.append("document_result_type_mismatch")
        failed_checks.append("document_result_type")

    required_sections = [str(section) for section in expectations.get("required_sections", [])]
    missing_required_sections = [section for section in required_sections if not payload.get(section)]
    if missing_required_sections:
        issue_categories.append("missing_required_sections")
        failed_checks.extend(f"required_section:{section}" for section in missing_required_sections)

    forbidden_entities = [_normalize_entity_record(item) for item in expectations.get("forbidden_entities", [])]
    forbidden_entity_counter = _record_counter(forbidden_entities, ("type", "name_key"))
    if any(entity_found_counter.get(key, 0) >= count for key, count in forbidden_entity_counter.items()):
        issue_categories.append("forbidden_entities_present")
        failed_checks.append("forbidden_entities")

    forbidden_relationships = [
        _normalize_expected_relationship(item) for item in expectations.get("forbidden_relationships", [])
    ]
    forbidden_relationship_counter = _record_counter(
        forbidden_relationships,
        ("type", "from_key", "to_key"),
    )
    if any(relationship_found_counter.get(key, 0) >= count for key, count in forbidden_relationship_counter.items()):
        issue_categories.append("forbidden_relationships_present")
        failed_checks.append("forbidden_relationships")

    if not payload_valid:
        issue_categories.append("payload_invalid")
        failed_checks.append("payload_shape")

    # Keep upstream availability distinct from content regressions so real
    # document smoke runs can separate provider/network instability from parser
    # or post-processing mistakes.
    if upstream_failure:
        issue_categories.append("upstream_unavailable")
        failed_checks.append("upstream_availability")

    passed = not issue_categories
    if passed:
        result_classification = "pass"
    elif upstream_failure and not any(
        category in {"content_insufficiency", "minimization_starvation", "local_preprocessing_failure"}
        for category in processing_failure_categories
    ):
        result_classification = "availability_fail" if not degraded else "inconclusive"
    else:
        result_classification = "content_fail"

    return SmokeCaseResult(
        case_id=case["case_id"],
        category=str(case.get("category") or "uncategorized"),
        tier=_case_tier(case),
        release_blocker=_case_release_blocker(case),
        passed=passed,
        requires_upstream=bool(case.get("requires_upstream", False)),
        issue_categories=sorted(set(issue_categories)),
        failed_checks=sorted(set(failed_checks)),
        entity_expected=sum(entity_expected_counter.values()),
        entity_found=entity_found,
        relationship_expected=sum(relationship_expected_counter.values()),
        relationship_found=relationship_found,
        ubo_expected=sum(ubo_expected_counter.values()),
        ubo_found=ubo_found,
        target_checked=target_checked,
        target_matched=target_matched,
        payload_valid=payload_valid,
        document_result_type=result_type,
        upstream_failure=upstream_failure,
        upstream_failure_types=upstream_failure_types,
        processing_failure_categories=processing_failure_categories,
        degraded=degraded,
        retry_used=retry_used,
        result_classification=result_classification,
    )


def run_smoke_suite(
    dataset_path: Path,
    case_id: str | None = None,
    *,
    include_upstream_required: bool = False,
    category: str | None = None,
    tier: str | None = None,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    all_cases = dataset.get("cases", [])
    # Fail before reading documents or invoking extraction so a contradictory
    # private contract can never produce a misleading green smoke result.
    for case in all_cases:
        _validate_expectation_contract(case)
    selected_cases = list(all_cases)
    if case_id is not None:
        selected_cases = [case for case in selected_cases if case["case_id"] == case_id]
    if category is not None:
        selected_cases = [case for case in selected_cases if str(case.get("category") or "uncategorized") == category]
    if tier is not None:
        selected_cases = [case for case in selected_cases if _case_tier(case) == tier]
    if case_id is None and not include_upstream_required:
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
    classification_counter: Counter[str] = Counter()
    tier_summary: dict[str, dict[str, int]] = {}
    grouped_by_category: dict[str, dict[str, int]] = {}
    for case in selected_cases:
        payload = _run_case(case, dataset_path)
        result = evaluate_smoke_case_payload(case, payload)
        results.append(result)
        category_counter.update(result.issue_categories)
        classification_counter.update([result.result_classification])
        tier_bucket = tier_summary.setdefault(result.tier, {"total": 0, "passed": 0, "failed": 0, "blocking_failed": 0})
        tier_bucket["total"] += 1
        tier_bucket["passed" if result.passed else "failed"] += 1
        if not result.passed and result.release_blocker:
            tier_bucket["blocking_failed"] += 1
        category_bucket = grouped_by_category.setdefault(
            result.category,
            {"total": 0, "passed": 0, "failed": 0, "blocking_failed": 0},
        )
        category_bucket["total"] += 1
        category_bucket["passed" if result.passed else "failed"] += 1
        if not result.passed and result.release_blocker:
            category_bucket["blocking_failed"] += 1

    blocking_failed = sum(1 for result in results if not result.passed and result.release_blocker)

    summary = {
        "dataset_version": dataset.get("version", "private_smoke_v1"),
        "include_upstream_required": include_upstream_required,
        "selected_category": category,
        "selected_tier": tier,
        "cases_total": len(results),
        "cases_passed": sum(1 for result in results if result.passed),
        "cases_failed": sum(1 for result in results if not result.passed),
        "blocking_cases_failed": blocking_failed,
        "release_ready": blocking_failed == 0,
        "failure_categories": dict(sorted(category_counter.items())),
        "result_classifications": dict(sorted(classification_counter.items())),
        "tier_summary": dict(sorted(tier_summary.items())),
        "category_summary": dict(sorted(grouped_by_category.items())),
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
    parser.add_argument("--category", help="Run only one private smoke category.")
    parser.add_argument("--tier", choices=["baseline", "stretch"], help="Filter cases by tier.")
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List available private smoke cases and metadata without executing extraction.",
    )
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

    if args.list_cases:
        dataset = _load_dataset(dataset_path)
        for case in dataset.get("cases", []):
            print(
                f"{case['case_id']} "
                f"category={case.get('category', 'uncategorized')} "
                f"tier={_case_tier(case)} "
                f"upstream={'yes' if case.get('requires_upstream') else 'no'} "
                f"blocking={'yes' if _case_release_blocker(case) else 'no'}"
            )
        return 0

    summary = run_smoke_suite(
        dataset_path,
        case_id=args.case,
        include_upstream_required=args.include_upstream_required,
        category=args.category,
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
            f"Private smoke suite: {summary['cases_passed']}/{summary['cases_total']} cases passed "
            f"(blocking_failed={summary['blocking_cases_failed']}, release_ready={'yes' if summary['release_ready'] else 'no'})"
        )
        if summary["failure_categories"]:
            print("Failure categories:")
            for category, count in summary["failure_categories"].items():
                print(f"- {category}: {count}")
        if summary["result_classifications"]:
            print("Result classifications:")
            for category, count in summary["result_classifications"].items():
                print(f"- {category}: {count}")
        if summary["tier_summary"]:
            print("Tier summary:")
            for tier_name, tier_counts in summary["tier_summary"].items():
                print(
                    f"- {tier_name}: total={tier_counts['total']} passed={tier_counts['passed']} "
                    f"failed={tier_counts['failed']} blocking_failed={tier_counts['blocking_failed']}"
                )
        for result in summary["results"]:
            status = "PASS" if result["passed"] else "FAIL"
            issues = ",".join(result["issue_categories"]) or "none"
            checks = ",".join(result["failed_checks"]) or "none"
            print(
                f"- {status} {result['case_id']} "
                f"category={result['category']} tier={result['tier']} "
                f"blocking={'yes' if result['release_blocker'] else 'no'} "
                f"upstream={'yes' if result['requires_upstream'] else 'no'} "
                f"result_type={result['document_result_type'] or 'none'} "
                f"classification={result['result_classification']} "
                f"degraded={'yes' if result['degraded'] else 'no'} "
                f"retry_used={'yes' if result['retry_used'] else 'no'} "
                f"upstream_failure={'yes' if result['upstream_failure'] else 'no'} "
                f"upstream_failure_types={','.join(result['upstream_failure_types']) or 'none'} "
                f"processing_failure_categories={','.join(result['processing_failure_categories']) or 'none'} "
                f"issues={issues} failed_checks={checks}"
            )

    return 0 if summary["blocking_cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
