"""Gold-dataset-based evaluation harness for extraction quality.

This module runs the production-faithful extraction payload path on sanitized
or synthetic fixtures, normalizes the response, and compares it against a
versioned gold dataset. The goal is to make extraction quality measurable in a
way that is useful for product regressions rather than only schema checks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.jurisdictions import detect_legal_form
from config.runtime import UploadedFilePayload
from domain.normalization import (
    canonicalize_name,
    company_core_name,
    normalize_whitespace,
    person_core_name,
    transliterate_text,
)
from services.extraction_service import extract_payload_from_uploads
from services.parser_service import strip_person_birth_details

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "extraction_quality_v1.json"
REQUIRED_PAYLOAD_KEYS = {"entities", "relationships", "ubo_analysis", "graph"}


@dataclass
class CaseMetrics:
    entity_expected: int = 0
    entity_found: int = 0
    entity_missed: int = 0
    entity_extra: int = 0
    relationship_expected: int = 0
    relationship_found: int = 0
    relationship_missed: int = 0
    relationship_extra: int = 0
    ownership_expected: int = 0
    ownership_correct: int = 0
    ownership_mismatched: int = 0
    target_expected: int = 0
    target_correct: int = 0
    ubo_expected: int = 0
    ubo_found: int = 0
    ubo_missed: int = 0
    ubo_extra: int = 0
    valid_runs: int = 0
    stable_runs: int = 0
    cases: int = 0
    passed_cases: int = 0

    def add(self, other: "CaseMetrics") -> None:
        for field_name in self.__dataclass_fields__:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))


def _round_percent(value: float | int | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _normalize_address(value: str | None) -> str:
    return canonicalize_name(transliterate_text(normalize_whitespace(value or "")))


def _normalize_reference_name(value: str | None) -> str:
    cleaned = normalize_whitespace(value or "")
    if not cleaned:
        return ""
    cleaned = strip_person_birth_details(cleaned)
    if detect_legal_form(cleaned):
        return company_core_name(cleaned)
    if any(char.isdigit() for char in cleaned) and "," in cleaned:
        return _normalize_address(cleaned)
    normalized_person = person_core_name(cleaned)
    return normalized_person or canonicalize_name(transliterate_text(cleaned))


def _normalize_entity_name(entity_type: str, name: str | None) -> str:
    cleaned = normalize_whitespace(name or "")
    if entity_type in {"company", "foundation", "trust"}:
        return company_core_name(cleaned)
    if entity_type == "person":
        cleaned = strip_person_birth_details(cleaned)
        return person_core_name(cleaned) or canonicalize_name(transliterate_text(cleaned))
    if entity_type == "document":
        cleaned = cleaned.split(",", 1)[0]
        return canonicalize_name(transliterate_text(cleaned))
    if entity_type == "address":
        return _normalize_address(cleaned)
    return canonicalize_name(transliterate_text(cleaned))


def _normalize_entity_record(entity: dict[str, Any]) -> dict[str, Any]:
    entity_type = entity["type"]
    return {
        "type": entity_type,
        "name_key": _normalize_entity_name(entity_type, entity.get("name")),
        "registration_number": normalize_whitespace(
            entity.get("registration_number") or entity.get("document_number") or ""
        ).lower()
        or None,
        "address_key": _normalize_address(entity.get("address")) if entity.get("address") else None,
    }


def _normalize_expected_entity(entity: dict[str, Any]) -> dict[str, Any]:
    entity_type = entity["type"]
    return {
        "type": entity_type,
        "name_key": _normalize_entity_name(entity_type, entity.get("name")),
        "registration_number": normalize_whitespace(
            entity.get("registration_number") or entity.get("document_number") or ""
        ).lower()
        or None,
        "address_key": _normalize_address(entity.get("address")) if entity.get("address") else None,
    }


def _normalize_relationship_record(relationship: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": relationship["type"],
        "from_key": _normalize_reference_name(relationship.get("from")),
        "to_key": _normalize_reference_name(relationship.get("to")),
        "ownership_percent": _round_percent(relationship.get("ownership_percent")),
    }


def _normalize_expected_relationship(relationship: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": relationship["type"],
        "from_key": _normalize_reference_name(relationship.get("from")),
        "to_key": _normalize_reference_name(relationship.get("to")),
        "ownership_percent": _round_percent(relationship.get("ownership_percent")),
    }


def _normalize_ubo_record(ubo: dict[str, Any]) -> dict[str, Any]:
    return {
        "person_key": _normalize_entity_name("person", ubo.get("person_name")),
        "ownership_percent": _round_percent(ubo.get("total_effective_ownership_percent")),
        "is_fallback_ubo": bool(ubo.get("is_fallback_ubo", False)),
    }


def _normalize_expected_ubo(ubo: dict[str, Any]) -> dict[str, Any]:
    return {
        "person_key": _normalize_entity_name("person", ubo.get("person_name")),
        "ownership_percent": _round_percent(ubo.get("total_effective_ownership_percent")),
        "is_fallback_ubo": bool(ubo.get("is_fallback_ubo", False)),
    }


def _entity_counter(records: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    return Counter((record["type"], record["name_key"]) for record in records)


def _structure_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (record["type"], record["from_key"], record["to_key"])


def _relationship_counter(records: list[dict[str, Any]]) -> Counter[tuple[str, str, str]]:
    return Counter(_structure_key(record) for record in records)


def _ubo_counter(records: list[dict[str, Any]]) -> Counter[tuple[str, bool]]:
    return Counter((record["person_key"], record["is_fallback_ubo"]) for record in records)


def _precision(tp: int, fp: int) -> float:
    return round(tp / (tp + fp), 4) if tp + fp else 1.0


def _recall(tp: int, fn: int) -> float:
    return round(tp / (tp + fn), 4) if tp + fn else 1.0


def _f1_score(precision: float, recall: float) -> float:
    return round((2 * precision * recall) / (precision + recall), 4) if precision + recall else 0.0


def _load_dataset(dataset_path: Path) -> dict[str, Any]:
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def _empty_graph_payload() -> dict[str, Any]:
    return {
        "entities": [],
        "relationships": [],
        "ubo_analysis": {"target_entity": None, "target_entity_id": None, "ubo_list": []},
        "graph": {"target_entity_id": None},
    }


def _coerce_payload_for_eval(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten class-specific API responses into one comparison view.

    The production API intentionally returns narrower wrappers for identity-only
    and mixed-class uploads. Evals still compare product-critical correctness in
    one normalized surface, so we flatten those wrappers here without changing
    the public API contract.
    """

    result_type = payload.get("document_result_type")
    if result_type in {None, "corporate", "other"} and REQUIRED_PAYLOAD_KEYS.issubset(payload):
        return payload
    if result_type == "identity":
        identity = payload.get("identity_result") or {}
        entities: list[dict[str, Any]] = []
        for holder in identity.get("holders", []):
            entities.append(
                {
                    "type": "person",
                    "name": holder.get("name"),
                    "canonical_name": holder.get("canonical_name"),
                    "jurisdiction": holder.get("jurisdiction"),
                }
            )
        for document in identity.get("documents", []):
            entities.append(
                {
                    "type": "document",
                    "name": document.get("name"),
                    "registration_number": document.get("document_number"),
                    "document_number": document.get("document_number"),
                    "address": document.get("issuing_authority"),
                    "jurisdiction": document.get("jurisdiction"),
                }
            )
        flattened = _empty_graph_payload()
        flattened["entities"] = entities
        return flattened
    if result_type == "mixed":
        flattened = payload.get("corporate_result") or payload.get("other_result") or _empty_graph_payload()
        identity = payload.get("identity_result") or {}
        entities = list(flattened.get("entities", []))
        for holder in identity.get("holders", []):
            entities.append(
                {
                    "type": "person",
                    "name": holder.get("name"),
                    "canonical_name": holder.get("canonical_name"),
                    "jurisdiction": holder.get("jurisdiction"),
                }
            )
        for document in identity.get("documents", []):
            entities.append(
                {
                    "type": "document",
                    "name": document.get("name"),
                    "registration_number": document.get("document_number"),
                    "document_number": document.get("document_number"),
                    "address": document.get("issuing_authority"),
                    "jurisdiction": document.get("jurisdiction"),
                }
            )
        return {
            "entities": entities,
            "relationships": list(flattened.get("relationships", [])),
            "ubo_analysis": dict(flattened.get("ubo_analysis", {})),
            "graph": dict(flattened.get("graph", {})),
        }
    return payload


def _resolve_fixture_payloads(case: dict[str, Any], repo_root: Path) -> list[UploadedFilePayload]:
    payloads: list[UploadedFilePayload] = []
    for fixture in case["fixtures"]:
        path = repo_root / fixture["path"]
        payloads.append(
            UploadedFilePayload(
                filename=path.name,
                content_type=fixture.get("content_type", "text/plain"),
                raw=path.read_bytes(),
            )
        )
    return payloads


def _run_extraction(case: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    payloads = _resolve_fixture_payloads(case, repo_root)
    return asyncio.run(extract_payload_from_uploads(payloads))


def _build_normalized_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    payload = _coerce_payload_for_eval(payload)
    entities = [_normalize_entity_record(entity) for entity in payload.get("entities", [])]
    relationships = [_normalize_relationship_record(relationship) for relationship in payload.get("relationships", [])]
    ubos = [_normalize_ubo_record(ubo) for ubo in payload.get("ubo_analysis", {}).get("ubo_list", [])]
    return {
        "entities": sorted(
            entities,
            key=lambda item: (
                item["type"],
                item["name_key"],
                item.get("registration_number") or "",
                item.get("address_key") or "",
            ),
        ),
        "relationships": sorted(
            relationships,
            key=lambda item: (
                item["type"],
                item["to_key"],
                item["from_key"],
                item.get("ownership_percent") if item.get("ownership_percent") is not None else -1.0,
            ),
        ),
        "target_entity_key": _normalize_reference_name(payload.get("ubo_analysis", {}).get("target_entity")),
        "ubos": sorted(
            ubos,
            key=lambda item: (
                item["person_key"],
                item["ownership_percent"] if item["ownership_percent"] is not None else -1.0,
                item["is_fallback_ubo"],
            ),
        ),
    }


def _validate_payload(payload: dict[str, Any]) -> list[str]:
    result_type = payload.get("document_result_type")
    if result_type == "identity":
        identity = payload.get("identity_result")
        if not isinstance(identity, dict):
            return ["identity_result wrapper is missing"]
        issues: list[str] = []
        if "holders" not in identity:
            issues.append("identity_result.holders is missing")
        if "documents" not in identity:
            issues.append("identity_result.documents is missing")
        return issues
    if result_type == "mixed":
        issues: list[str] = []
        if "corporate_result" not in payload and "other_result" not in payload:
            issues.append("mixed payload is missing corporate_result/other_result")
        if "identity_result" not in payload:
            issues.append("mixed payload is missing identity_result")
        return issues
    payload = _coerce_payload_for_eval(payload)
    issues: list[str] = []
    missing_keys = REQUIRED_PAYLOAD_KEYS - set(payload)
    if missing_keys:
        issues.append(f"payload missing top-level keys: {sorted(missing_keys)}")
    entity_ids = [entity.get("id") for entity in payload.get("entities", [])]
    if any(not entity_id for entity_id in entity_ids):
        issues.append("entity ids must all be present")
    if len(entity_ids) != len(set(entity_ids)):
        issues.append("entity ids must be unique")
    relationship_ids = [relationship.get("id") for relationship in payload.get("relationships", [])]
    if any(not relationship_id for relationship_id in relationship_ids):
        issues.append("relationship ids must all be present")
    if len(relationship_ids) != len(set(relationship_ids)):
        issues.append("relationship ids must be unique")
    if "target_entity_id" not in payload.get("graph", {}):
        issues.append("graph.target_entity_id is missing")
    if "target_entity_id" not in payload.get("ubo_analysis", {}):
        issues.append("ubo_analysis.target_entity_id is missing")
    return issues


def _diff_counter(counter_expected: Counter[Any], counter_actual: Counter[Any]) -> tuple[list[Any], list[Any], int]:
    missing: list[Any] = []
    extra: list[Any] = []
    found = 0
    all_keys = set(counter_expected) | set(counter_actual)
    for key in sorted(all_keys, key=lambda item: repr(item)):
        expected_count = counter_expected.get(key, 0)
        actual_count = counter_actual.get(key, 0)
        found += min(expected_count, actual_count)
        if expected_count > actual_count:
            missing.extend([key] * (expected_count - actual_count))
        elif actual_count > expected_count:
            extra.extend([key] * (actual_count - expected_count))
    return missing, extra, found


def _compare_ownership_percentages(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    tolerance: float,
) -> tuple[int, list[str]]:
    actual_by_structure: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for relationship in actual:
        actual_by_structure[_structure_key(relationship)].append(relationship)

    checked = 0
    mismatches: list[str] = []
    for expected_relationship in expected:
        expected_percent = expected_relationship.get("ownership_percent")
        if expected_percent is None:
            continue
        checked += 1
        candidates = actual_by_structure.get(_structure_key(expected_relationship), [])
        if not candidates:
            mismatches.append(
                f"{expected_relationship['type']} {expected_relationship['from_key']} -> "
                f"{expected_relationship['to_key']} missing entirely"
            )
            continue
        closest = min(
            candidates,
            key=lambda candidate: abs((candidate.get("ownership_percent") or 0.0) - expected_percent),
        )
        actual_percent = closest.get("ownership_percent")
        if actual_percent is None or abs(actual_percent - expected_percent) > tolerance:
            mismatches.append(
                f"{expected_relationship['type']} {expected_relationship['from_key']} -> "
                f"{expected_relationship['to_key']} expected {expected_percent:.4f}, got {actual_percent}"
            )
    return checked, mismatches


def _compare_case(
    case: dict[str, Any],
    payload: dict[str, Any],
    stable: bool,
) -> tuple[dict[str, Any], CaseMetrics]:
    raw_payload = payload
    payload = _coerce_payload_for_eval(payload)
    expectations = case["expectations"]
    tolerance = float(case.get("ownership_tolerance_pct", 0.01))
    ignored_entity_types = set(case.get("ignore_predicted_entity_types", []))
    ignored_relationship_types = set(case.get("ignore_predicted_relationship_types", []))

    normalized_entities = [
        _normalize_entity_record(entity)
        for entity in payload.get("entities", [])
        if entity.get("type") not in ignored_entity_types
    ]
    expected_entities = [_normalize_expected_entity(entity) for entity in expectations.get("entities", [])]
    missing_entities, extra_entities, found_entities = _diff_counter(
        _entity_counter(expected_entities),
        _entity_counter(normalized_entities),
    )

    normalized_relationships = [
        _normalize_relationship_record(relationship)
        for relationship in payload.get("relationships", [])
        if relationship.get("type") not in ignored_relationship_types
    ]
    expected_relationships = [
        _normalize_expected_relationship(relationship) for relationship in expectations.get("relationships", [])
    ]
    missing_relationships, extra_relationships, found_relationships = _diff_counter(
        _relationship_counter(expected_relationships),
        _relationship_counter(normalized_relationships),
    )
    ownership_expected, ownership_mismatches = _compare_ownership_percentages(
        expected_relationships,
        normalized_relationships,
        tolerance,
    )

    expected_target = _normalize_reference_name(expectations.get("target_entity"))
    actual_target = _normalize_reference_name(payload.get("ubo_analysis", {}).get("target_entity"))
    target_correct = expected_target == actual_target

    normalized_ubos = [_normalize_ubo_record(ubo) for ubo in payload.get("ubo_analysis", {}).get("ubo_list", [])]
    expected_ubos = [_normalize_expected_ubo(ubo) for ubo in expectations.get("ubos", [])]
    missing_ubos, extra_ubos, found_ubos = _diff_counter(
        _ubo_counter(expected_ubos),
        _ubo_counter(normalized_ubos),
    )
    ubo_percent_expected, ubo_percent_mismatches = _compare_ownership_percentages(
        [
            {
                "type": "ubo",
                "from_key": item["person_key"],
                "to_key": expected_target,
                "ownership_percent": item["ownership_percent"],
            }
            for item in expected_ubos
        ],
        [
            {
                "type": "ubo",
                "from_key": item["person_key"],
                "to_key": actual_target,
                "ownership_percent": item["ownership_percent"],
            }
            for item in normalized_ubos
        ],
        tolerance,
    )
    payload_issues = _validate_payload(raw_payload)
    passed = not any(
        [
            missing_entities,
            extra_entities,
            missing_relationships,
            extra_relationships,
            ownership_mismatches,
            expected_target != actual_target,
            missing_ubos,
            extra_ubos,
            ubo_percent_mismatches,
            payload_issues,
            not stable,
        ]
    )

    metrics = CaseMetrics(
        entity_expected=len(expected_entities),
        entity_found=found_entities,
        entity_missed=len(missing_entities),
        entity_extra=len(extra_entities),
        relationship_expected=len(expected_relationships),
        relationship_found=found_relationships,
        relationship_missed=len(missing_relationships),
        relationship_extra=len(extra_relationships),
        ownership_expected=ownership_expected + ubo_percent_expected,
        ownership_correct=(ownership_expected - len(ownership_mismatches)) + (ubo_percent_expected - len(ubo_percent_mismatches)),
        ownership_mismatched=len(ownership_mismatches) + len(ubo_percent_mismatches),
        target_expected=1,
        target_correct=1 if target_correct else 0,
        ubo_expected=len(expected_ubos),
        ubo_found=found_ubos,
        ubo_missed=len(missing_ubos),
        ubo_extra=len(extra_ubos),
        valid_runs=1 if not payload_issues else 0,
        stable_runs=1 if stable else 0,
        cases=1,
        passed_cases=1 if passed else 0,
    )

    return (
        {
            "case_id": case["case_id"],
            "description": case.get("description", ""),
            "passed": passed,
            "stable": stable,
            "payload_valid": not payload_issues,
            "target_expected": expectations.get("target_entity"),
            "target_actual": payload.get("ubo_analysis", {}).get("target_entity"),
            "entity_missing": missing_entities,
            "entity_extra": extra_entities,
            "relationship_missing": missing_relationships,
            "relationship_extra": extra_relationships,
            "ownership_mismatches": ownership_mismatches,
            "ubo_missing": missing_ubos,
            "ubo_extra": extra_ubos,
            "ubo_percent_mismatches": ubo_percent_mismatches,
            "payload_issues": payload_issues,
            "failure_categories": _categorize_failures(
                missing_entities=missing_entities,
                extra_entities=extra_entities,
                missing_relationships=missing_relationships,
                extra_relationships=extra_relationships,
                ownership_mismatches=ownership_mismatches,
                target_mismatch=(expected_target != actual_target),
                missing_ubos=missing_ubos,
                extra_ubos=extra_ubos,
                ubo_percent_mismatches=ubo_percent_mismatches,
                payload_issues=payload_issues,
            ),
        },
        metrics,
    )


def _categorize_failures(
    *,
    missing_entities: list[Any],
    extra_entities: list[Any],
    missing_relationships: list[Any],
    extra_relationships: list[Any],
    ownership_mismatches: list[str],
    target_mismatch: bool,
    missing_ubos: list[Any],
    extra_ubos: list[Any],
    ubo_percent_mismatches: list[str],
    payload_issues: list[str],
) -> list[str]:
    categories: list[str] = []
    if payload_issues:
        categories.append("payload_shape")
    if target_mismatch:
        categories.append("target_resolution")
    if ownership_mismatches:
        categories.append("ownership_percentage")
    if missing_relationships or extra_relationships:
        categories.append("relationship_extraction")
    if missing_entities or extra_entities:
        categories.append("entity_extraction")
    if missing_ubos or extra_ubos or ubo_percent_mismatches:
        categories.append("ubo_derivation")
    if extra_entities and any(item[0] == "person" for item in extra_entities if isinstance(item, tuple) and item):
        categories.append("alias_dedupe")
    return sorted(set(categories))


def _format_counter_key(key: Any) -> str:
    if isinstance(key, tuple):
        return " | ".join("" if part is None else str(part) for part in key)
    return str(key)


def _print_human_summary(dataset: dict[str, Any], results: list[dict[str, Any]], totals: CaseMetrics) -> None:
    print(f"Dataset: {dataset['dataset_id']} ({dataset['dataset_version']})")
    print(f"Cases: {totals.cases}  Passed: {totals.passed_cases}/{totals.cases}")
    print("")
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['case_id']}: {result['description']}")
        if result["passed"]:
            continue
        detail_lines = [
            ("entity_missing", result["entity_missing"]),
            ("entity_extra", result["entity_extra"]),
            ("relationship_missing", result["relationship_missing"]),
            ("relationship_extra", result["relationship_extra"]),
            ("ownership_mismatches", result["ownership_mismatches"]),
            ("ubo_missing", result["ubo_missing"]),
            ("ubo_extra", result["ubo_extra"]),
            ("ubo_percent_mismatches", result["ubo_percent_mismatches"]),
            ("payload_issues", result["payload_issues"]),
        ]
        if result["target_expected"] != result["target_actual"]:
            print(f"  - target mismatch: expected={result['target_expected']!r} actual={result['target_actual']!r}")
        if not result["stable"]:
            print("  - normalized output changed across repeated runs")
        for label, values in detail_lines:
            if not values:
                continue
            if isinstance(values, list):
                for value in values[:5]:
                    print(f"  - {label}: {_format_counter_key(value)}")
                if len(values) > 5:
                    print(f"  - {label}: ... {len(values) - 5} more")
            else:
                print(f"  - {label}: {values}")
    print("")
    entity_precision = _precision(totals.entity_found, totals.entity_extra)
    entity_recall = _recall(totals.entity_found, totals.entity_missed)
    relationship_precision = _precision(totals.relationship_found, totals.relationship_extra)
    relationship_recall = _recall(totals.relationship_found, totals.relationship_missed)
    ubo_precision = _precision(totals.ubo_found, totals.ubo_extra)
    ubo_recall = _recall(totals.ubo_found, totals.ubo_missed)
    ownership_accuracy = round(totals.ownership_correct / totals.ownership_expected, 4) if totals.ownership_expected else 1.0
    target_accuracy = round(totals.target_correct / totals.target_expected, 4) if totals.target_expected else 1.0
    validity_rate = round(totals.valid_runs / totals.cases, 4) if totals.cases else 1.0
    stability_rate = round(totals.stable_runs / totals.cases, 4) if totals.cases else 1.0
    pass_rate = round(totals.passed_cases / totals.cases, 4) if totals.cases else 1.0

    print("Aggregate Metrics")
    print(
        f"  Entity precision={entity_precision:.4f} recall={entity_recall:.4f} "
        f"f1={_f1_score(entity_precision, entity_recall):.4f}"
    )
    print(
        f"  Relationship precision={relationship_precision:.4f} recall={relationship_recall:.4f} "
        f"f1={_f1_score(relationship_precision, relationship_recall):.4f}"
    )
    print(f"  Ownership accuracy={ownership_accuracy:.4f}")
    print(f"  Target accuracy={target_accuracy:.4f}")
    print(f"  UBO precision={ubo_precision:.4f} recall={ubo_recall:.4f} f1={_f1_score(ubo_precision, ubo_recall):.4f}")
    print(f"  Output validity rate={validity_rate:.4f}")
    print(f"  Stability rate={stability_rate:.4f}")
    print(f"  Case pass rate={pass_rate:.4f}")

    failure_categories: Counter[str] = Counter()
    for result in results:
        failure_categories.update(result.get("failure_categories", []))
    if failure_categories:
        print("  Failure categories:")
        for category, count in sorted(failure_categories.items()):
            print(f"    {category}={count}")


def run_dataset(
    *,
    dataset_path: Path = DATASET_PATH,
    case_id: str | None = None,
    repo_root: Path | None = None,
    stability_check: bool = True,
) -> dict[str, Any]:
    repo_root = repo_root or dataset_path.resolve().parents[2]
    dataset = _load_dataset(dataset_path)
    selected_cases = dataset["cases"]
    if case_id:
        selected_cases = [case for case in selected_cases if case["case_id"] == case_id]
        if not selected_cases:
            raise ValueError(f"Unknown case_id: {case_id}")

    logger = logging.getLogger("kyclarity")
    previous_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        results: list[dict[str, Any]] = []
        totals = CaseMetrics()
        for case in selected_cases:
            payload = _run_extraction(case, repo_root)
            stable = True
            if stability_check:
                second_payload = _run_extraction(case, repo_root)
                stable = _build_normalized_snapshot(payload) == _build_normalized_snapshot(second_payload)
            result, case_metrics = _compare_case(case, payload, stable)
            results.append(result)
            totals.add(case_metrics)
    finally:
        logger.setLevel(previous_level)

    aggregate = {
        "entity_precision": _precision(totals.entity_found, totals.entity_extra),
        "entity_recall": _recall(totals.entity_found, totals.entity_missed),
        "entity_f1": _f1_score(
            _precision(totals.entity_found, totals.entity_extra),
            _recall(totals.entity_found, totals.entity_missed),
        ),
        "relationship_precision": _precision(totals.relationship_found, totals.relationship_extra),
        "relationship_recall": _recall(totals.relationship_found, totals.relationship_missed),
        "relationship_f1": _f1_score(
            _precision(totals.relationship_found, totals.relationship_extra),
            _recall(totals.relationship_found, totals.relationship_missed),
        ),
        "ownership_accuracy": round(totals.ownership_correct / totals.ownership_expected, 4)
        if totals.ownership_expected
        else 1.0,
        "target_accuracy": round(totals.target_correct / totals.target_expected, 4) if totals.target_expected else 1.0,
        "ubo_precision": _precision(totals.ubo_found, totals.ubo_extra),
        "ubo_recall": _recall(totals.ubo_found, totals.ubo_missed),
        "ubo_f1": _f1_score(
            _precision(totals.ubo_found, totals.ubo_extra),
            _recall(totals.ubo_found, totals.ubo_missed),
        ),
        "output_validity_rate": round(totals.valid_runs / totals.cases, 4) if totals.cases else 1.0,
        "stability_rate": round(totals.stable_runs / totals.cases, 4) if totals.cases else 1.0,
        "case_pass_rate": round(totals.passed_cases / totals.cases, 4) if totals.cases else 1.0,
    }
    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["dataset_version"],
        "results": results,
        "totals": totals.__dict__,
        "aggregate_metrics": aggregate,
        "failure_category_counts": dict(
            sorted(Counter(category for result in results for category in result.get("failure_categories", [])).items())
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run extraction quality evals against the gold dataset.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Path to the eval dataset JSON file.")
    parser.add_argument("--case", dest="case_id", help="Run only one case by case_id.")
    parser.add_argument("--json", action="store_true", help="Emit the full eval report as JSON.")
    parser.add_argument(
        "--no-stability-check",
        action="store_true",
        help="Skip the second execution used to detect output instability.",
    )
    args = parser.parse_args(argv)

    report = run_dataset(
        dataset_path=args.dataset,
        case_id=args.case_id,
        stability_check=not args.no_stability_check,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        dataset_meta = {
            "dataset_id": report["dataset_id"],
            "dataset_version": report["dataset_version"],
        }
        totals = CaseMetrics(**report["totals"])
        _print_human_summary(dataset_meta, report["results"], totals)
    return 0 if report["totals"]["passed_cases"] == report["totals"]["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
