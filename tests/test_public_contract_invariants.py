"""Synthetic regressions for additive public corporate contract invariants."""

from __future__ import annotations

import copy
import unittest

from pydantic import ValidationError

from api.response_schemas import (
    CorporateDocumentContract,
    CorporateExtractionResultContract,
    CorporateTargetContract,
    ExtractionStatusEventContract,
    ExtractionResultContract,
    ExtractionUBOAnalysisContract,
    IdentityHolderContract,
)


_ADDITIVE_UBO_FIELDS = (
    "fallback_candidates",
    "direct_ownership_layer_complete",
    "ultimate_ownership_chain_complete",
    "resolved_direct_ownership_percent",
    "resolved_ultimate_ownership_percent",
    "unresolved_upstream_entities",
    "ubo_resolution_status",
)


def _ubo_item(
    *,
    entity_id: str | None = "person_local",
    control_basis: str = "direct_ownership",
) -> dict:
    item = {
        "person_name": "Synthetic Owner",
        "control_basis": [control_basis],
        "chains": ["Synthetic Owner -> Synthetic Target GmbH"],
        "is_fallback_ubo": False,
    }
    if entity_id is not None:
        item["ubo_entity_id"] = entity_id
    return item


def _single_target_payload() -> dict:
    ubo_analysis = {
        "target_entity": "Synthetic Target GmbH",
        "target_entity_id": "company_local",
        "ubo_list": [_ubo_item()],
        "ownership_ubos": [_ubo_item()],
        "fallback_candidates": [],
        "direct_ownership_layer_complete": True,
        "ultimate_ownership_chain_complete": True,
        "resolved_direct_ownership_percent": 100.0,
        "resolved_ultimate_ownership_percent": 100.0,
        "unresolved_upstream_entities": [],
        "ubo_resolution_status": "historical_only",
    }
    return {
        "entities": [
            {
                "id": "document_synthetic::company_local",
                "type": "company",
                "name": "Synthetic Target GmbH",
            },
            {
                "id": "document_synthetic::person_local",
                "type": "person",
                "name": "Synthetic Owner",
            },
        ],
        "relationships": [],
        "targets": [
            {
                "target_entity_id": "company_local",
                "target_scope_id": "document_synthetic::company_local",
                "source_document_ids": ["document_synthetic"],
                "entities": [
                    {
                        "id": "company_local",
                        "type": "company",
                        "name": "Synthetic Target GmbH",
                    },
                    {
                        "id": "person_local",
                        "type": "person",
                        "name": "Synthetic Owner",
                    },
                ],
                "relationships": [],
                "graph": {"target_entity_id": "company_local"},
                "ubo_analysis": copy.deepcopy(ubo_analysis),
                "quality": {"confidence": "medium"},
                "result_status": "review",
            }
        ],
        "documents": [
            {
                "source_document_id": "document_synthetic",
                "target_entity_ids": ["company_local"],
                "target_scope_ids": ["document_synthetic::company_local"],
            }
        ],
        "dossier": {
            "source_document_ids": ["document_synthetic"],
            "target_entity_ids": ["company_local"],
            "target_scope_ids": ["document_synthetic::company_local"],
            "unresolved_source_document_ids": [],
            "target_count": 1,
            "entity_count": 2,
            "relationship_count": 0,
            "result_scope_count": 1,
            "result_status": "review",
            "result_counts": {
                "complete": 0,
                "partial": 0,
                "review": 1,
                "failed": 0,
            },
            "confidence_counts": {
                "high": 0,
                "medium": 1,
                "low": 0,
                "unknown": 0,
            },
        },
        "graph": {"target_entity_id": "company_local"},
        "ubo_analysis": copy.deepcopy(ubo_analysis),
    }


class SingleTargetUBOMirrorTests(unittest.TestCase):
    def test_all_additive_global_ubo_fields_match_target_projection(self) -> None:
        mutations = {
            "fallback_candidates": [_ubo_item()],
            "direct_ownership_layer_complete": False,
            "ultimate_ownership_chain_complete": True,
            "resolved_direct_ownership_percent": 99.75,
            "resolved_ultimate_ownership_percent": 80.0,
            "unresolved_upstream_entities": ["Synthetic Upstream GmbH"],
            "ubo_resolution_status": "partial",
        }

        for field_name, mismatching_value in mutations.items():
            with self.subTest(field_name=field_name), self.assertRaisesRegex(
                ValidationError,
                (
                    "single-target global UBO basis"
                    if field_name == "fallback_candidates"
                    else f"global UBO field {field_name}"
                ),
            ):
                payload = _single_target_payload()
                # Keep each projection internally valid so this test reaches
                # the independent root/target mirror invariant.
                payload["ubo_analysis"]["ultimate_ownership_chain_complete"] = False
                payload["targets"][0]["ubo_analysis"][
                    "ultimate_ownership_chain_complete"
                ] = False
                payload["ubo_analysis"][field_name] = mismatching_value
                CorporateExtractionResultContract.model_validate(payload)

    def test_legacy_payload_without_additive_ubo_fields_remains_valid(self) -> None:
        payload = _single_target_payload()
        for ubo_analysis in (
            payload["ubo_analysis"],
            payload["targets"][0]["ubo_analysis"],
        ):
            for field_name in _ADDITIVE_UBO_FIELDS:
                ubo_analysis.pop(field_name, None)

        CorporateExtractionResultContract.model_validate(payload)


class UBOResolutionContractTests(unittest.TestCase):
    def test_explicit_complete_direct_layer_requires_near_full_resolution(self) -> None:
        for resolved_percent in (0.0, 75.0, 99.4999):
            with self.subTest(resolved_percent=resolved_percent), self.assertRaisesRegex(
                ValidationError,
                "complete direct ownership requires resolved direct ownership near 100 percent",
            ):
                ExtractionUBOAnalysisContract.model_validate(
                    {
                        "direct_ownership_layer_complete": True,
                        "resolved_direct_ownership_percent": resolved_percent,
                    }
                )

    def test_explicit_complete_ultimate_chain_requires_consistent_coverage(self) -> None:
        invalid_payloads = (
            {
                "direct_ownership_layer_complete": False,
                "resolved_direct_ownership_percent": 100.0,
                "ultimate_ownership_chain_complete": True,
                "resolved_ultimate_ownership_percent": 100.0,
            },
            {
                "direct_ownership_layer_complete": True,
                "resolved_direct_ownership_percent": 100.0,
                "ultimate_ownership_chain_complete": True,
                "resolved_ultimate_ownership_percent": 99.4999,
            },
            {
                "direct_ownership_layer_complete": True,
                "resolved_direct_ownership_percent": 100.0,
                "ultimate_ownership_chain_complete": True,
                "resolved_ultimate_ownership_percent": 100.0,
                "unresolved_upstream_entities": ["Synthetic Upstream GmbH"],
            },
        )
        expected_messages = (
            "complete ultimate ownership requires a complete direct ownership layer",
            "complete ultimate ownership requires resolved ultimate ownership near 100 percent",
            "complete ultimate ownership cannot contain unresolved upstream entities",
        )

        for payload, expected_message in zip(invalid_payloads, expected_messages):
            with self.subTest(payload=payload), self.assertRaisesRegex(
                ValidationError,
                expected_message,
            ):
                ExtractionUBOAnalysisContract.model_validate(payload)

    def test_explicit_complete_coverage_accepts_rounding_tolerance(self) -> None:
        for resolved_percent in (99.5, 100.0, 100.5):
            with self.subTest(resolved_percent=resolved_percent):
                item = _ubo_item(entity_id=None)
                validated = ExtractionUBOAnalysisContract.model_validate(
                    {
                        "ubo_list": [item],
                        "ownership_ubos": [item],
                        "direct_ownership_layer_complete": True,
                        "resolved_direct_ownership_percent": resolved_percent,
                        "ultimate_ownership_chain_complete": True,
                        "resolved_ultimate_ownership_percent": resolved_percent,
                        "unresolved_upstream_entities": [],
                        "ubo_resolution_status": "determined",
                    }
                )

                self.assertTrue(validated.direct_ownership_layer_complete)
                self.assertTrue(validated.ultimate_ownership_chain_complete)

    def test_legacy_omission_does_not_activate_completeness_invariants(self) -> None:
        validated = ExtractionUBOAnalysisContract.model_validate(
            {
                "ubo_list": [_ubo_item(entity_id=None)],
                "resolved_direct_ownership_percent": 80.0,
                "resolved_ultimate_ownership_percent": 70.0,
            }
        )

        self.assertNotIn("direct_ownership_layer_complete", validated.model_fields_set)
        self.assertNotIn("ultimate_ownership_chain_complete", validated.model_fields_set)

    def test_determined_resolution_requires_a_categorized_final_basis(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "determined resolution requires a categorized final UBO basis",
        ):
            ExtractionUBOAnalysisContract.model_validate(
                {
                    "ubo_list": [_ubo_item(entity_id=None)],
                    "direct_ownership_layer_complete": False,
                    "ultimate_ownership_chain_complete": False,
                    "resolved_direct_ownership_percent": 0.0,
                    "resolved_ultimate_ownership_percent": 0.0,
                    "ubo_resolution_status": "determined",
                }
            )

    def test_determined_ownership_basis_requires_complete_ultimate_chain(self) -> None:
        item = _ubo_item(entity_id=None)
        with self.assertRaisesRegex(
            ValidationError,
            "determined ownership basis requires a complete ultimate ownership chain",
        ):
            ExtractionUBOAnalysisContract.model_validate(
                {
                    "ubo_list": [item],
                    "ownership_ubos": [item],
                    "direct_ownership_layer_complete": False,
                    "ultimate_ownership_chain_complete": False,
                    "resolved_direct_ownership_percent": 0.0,
                    "resolved_ultimate_ownership_percent": 0.0,
                    "ubo_resolution_status": "determined",
                }
            )

    def test_determined_nonownership_basis_does_not_require_ownership_coverage(self) -> None:
        cases = (
            ("control_ubos", "other_control"),
            ("foundation_ubos", "foundation_control"),
        )
        for list_name, control_basis in cases:
            with self.subTest(list_name=list_name):
                item = _ubo_item(entity_id=None, control_basis=control_basis)
                validated = ExtractionUBOAnalysisContract.model_validate(
                    {
                        "ubo_list": [item],
                        list_name: [item],
                        "direct_ownership_layer_complete": False,
                        "ultimate_ownership_chain_complete": False,
                        "resolved_direct_ownership_percent": 0.0,
                        "resolved_ultimate_ownership_percent": 0.0,
                        "ubo_resolution_status": "determined",
                    }
                )

                self.assertEqual(len(getattr(validated, list_name)), 1)

    def test_legacy_determined_ownership_can_omit_completeness_fields(self) -> None:
        item = _ubo_item(entity_id=None)
        validated = ExtractionUBOAnalysisContract.model_validate(
            {
                "ubo_list": [item],
                "ownership_ubos": [item],
                "ubo_resolution_status": "determined",
            }
        )

        self.assertNotIn("ultimate_ownership_chain_complete", validated.model_fields_set)

    def test_fallback_candidate_state_requires_non_final_candidate(self) -> None:
        valid = ExtractionUBOAnalysisContract.model_validate(
            {
                "fallback_candidates": [_ubo_item(entity_id=None)],
                "ubo_resolution_status": "fallback_candidate",
            }
        )
        self.assertEqual(len(valid.fallback_candidates), 1)

        invalid_payloads = (
            {"ubo_resolution_status": "fallback_candidate"},
            {
                "ubo_resolution_status": "fallback_candidate",
                "fallback_candidates": [_ubo_item(entity_id=None)],
                "ubo_list": [_ubo_item(entity_id=None)],
            },
            {
                "ubo_resolution_status": "fallback_candidate",
                "fallback_candidates": [
                    {**_ubo_item(entity_id=None), "is_fallback_ubo": True}
                ],
            },
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                ExtractionUBOAnalysisContract.model_validate(payload)

    def test_explicit_resolution_states_reject_contradictory_finalization(self) -> None:
        invalid_payloads = (
            {
                "ubo_resolution_status": "unresolved",
                "ubo_list": [_ubo_item(entity_id=None)],
            },
            {"ubo_resolution_status": "determined"},
            {"ubo_resolution_status": "partial"},
            {
                "ubo_resolution_status": "determined",
                "ubo_list": [_ubo_item(entity_id=None)],
                "fallback_candidates": [_ubo_item(entity_id=None)],
            },
            {
                "ubo_resolution_status": "not_applicable",
                "resolved_direct_ownership_percent": 50.0,
            },
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                ExtractionUBOAnalysisContract.model_validate(payload)

    def test_legacy_lists_without_explicit_resolution_status_remain_valid(self) -> None:
        validated = ExtractionUBOAnalysisContract.model_validate(
            {
                "ubo_list": [_ubo_item(entity_id=None)],
                "chains": [{"path": ["Synthetic Owner", "Synthetic Target GmbH"]}],
            }
        )

        self.assertEqual(len(validated.ubo_list), 1)

    def test_explicit_unresolved_state_rejects_chains_without_finalized_list(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "unresolved resolution cannot expose finalized UBO conclusions or chains",
        ):
            ExtractionUBOAnalysisContract.model_validate(
                {
                    "ubo_resolution_status": "unresolved",
                    "chains": [
                        {"path": ["Synthetic Owner", "Synthetic Target GmbH"]}
                    ],
                }
            )

    def test_fallback_candidate_id_must_reference_scoped_person(self) -> None:
        valid = _single_target_payload()
        candidate = _ubo_item()
        valid["targets"][0]["ubo_analysis"]["fallback_candidates"] = [candidate]
        valid["ubo_analysis"]["fallback_candidates"] = [copy.deepcopy(candidate)]
        CorporateExtractionResultContract.model_validate(valid)

        for invalid_id in ("missing_person", "company_local"):
            with self.subTest(invalid_id=invalid_id), self.assertRaisesRegex(
                ValidationError,
                "must reference exactly one scoped person entity",
            ):
                invalid = copy.deepcopy(valid)
                invalid["targets"][0]["ubo_analysis"]["fallback_candidates"][0][
                    "ubo_entity_id"
                ] = invalid_id
                invalid["ubo_analysis"]["fallback_candidates"][0][
                    "ubo_entity_id"
                ] = invalid_id
                CorporateExtractionResultContract.model_validate(invalid)

    def test_legacy_candidate_without_person_id_remains_valid(self) -> None:
        payload = _single_target_payload()
        candidate = _ubo_item(entity_id=None)
        payload["targets"][0]["ubo_analysis"]["fallback_candidates"] = [candidate]
        payload["ubo_analysis"]["fallback_candidates"] = [copy.deepcopy(candidate)]

        CorporateExtractionResultContract.model_validate(payload)

    def test_ubo_person_id_binds_item_names_to_referenced_person(self) -> None:
        for field_name in ("person_name", "canonical_name"):
            with self.subTest(field_name=field_name), self.assertRaisesRegex(
                ValidationError,
                f"{field_name} must match its referenced person entity",
            ):
                payload = _single_target_payload()
                for analysis in (
                    payload["ubo_analysis"],
                    payload["targets"][0]["ubo_analysis"],
                ):
                    analysis["ubo_list"][0][field_name] = "Different Synthetic Person"
                CorporateExtractionResultContract.model_validate(payload)

    def test_ubo_person_id_accepts_semantically_equivalent_item_names(self) -> None:
        payload = _single_target_payload()
        for analysis in (
            payload["ubo_analysis"],
            payload["targets"][0]["ubo_analysis"],
        ):
            analysis["ubo_list"][0].update(
                person_name="  SYNTHETIC owner ",
                canonical_name="synthetic owner",
            )

        CorporateExtractionResultContract.model_validate(payload)

    def test_legacy_item_without_person_id_does_not_require_entity_binding(self) -> None:
        payload = _single_target_payload()
        for analysis in (
            payload["ubo_analysis"],
            payload["targets"][0]["ubo_analysis"],
        ):
            analysis["ubo_list"][0].update(
                person_name="Legacy Stored Label",
                canonical_name="legacy stored label",
                ubo_entity_id=None,
            )

        CorporateExtractionResultContract.model_validate(payload)


class TargetUBOCompletenessContractTests(unittest.TestCase):
    @staticmethod
    def target_payload(ubo_analysis: dict) -> dict:
        return {
            "target_entity_id": "synthetic-company",
            "ubo_analysis": ubo_analysis,
            "quality": {"evidence_coverage": "partial"},
            "result_status": "partial",
        }

    def test_incomplete_ubo_state_rejects_complete_target_summary(self) -> None:
        item = _ubo_item(entity_id=None)
        incomplete_analyses = (
            {
                "ubo_list": [item],
                "ubo_resolution_status": "partial",
            },
            {"ubo_resolution_status": "unresolved"},
            {
                "fallback_candidates": [item],
                "ubo_resolution_status": "fallback_candidate",
            },
            {"ubo_resolution_status": "historical_only"},
            {"unresolved_upstream_entities": ["Synthetic Upstream GmbH"]},
            {
                "ubo_list": [item],
                "ownership_ubos": [item],
                "ultimate_ownership_chain_complete": False,
            },
        )
        for analysis in incomplete_analyses:
            for overstated_field in (
                "result_status",
                "evidence_coverage",
                "confidence",
            ):
                expected_message = (
                    "incomplete UBO resolution cannot have high overall confidence"
                    if overstated_field == "confidence"
                    else "incomplete UBO resolution cannot have complete"
                )
                with self.subTest(
                    analysis=analysis,
                    overstated_field=overstated_field,
                ), self.assertRaisesRegex(
                    ValidationError,
                    expected_message,
                ):
                    payload = self.target_payload(analysis)
                    if overstated_field == "result_status":
                        payload["result_status"] = "complete"
                    elif overstated_field == "evidence_coverage":
                        payload["quality"]["evidence_coverage"] = "complete"
                    else:
                        payload["quality"]["confidence"] = "high"
                    CorporateTargetContract.model_validate(payload)

    def test_incomplete_ubo_can_retain_high_factual_subdimensions(self) -> None:
        payload = self.target_payload({"ubo_resolution_status": "historical_only"})
        payload["quality"].update(
            confidence="medium",
            confidence_dimensions={
                "entity_factual_confidence": "high",
                "target_entity_factual_confidence": "high",
                "relationship_factual_confidence": "high",
            },
        )

        CorporateTargetContract.model_validate(payload)

    def test_determined_control_and_foundation_basis_can_be_target_complete(self) -> None:
        cases = (
            ("control_ubos", "other_control"),
            ("foundation_ubos", "foundation_control"),
        )
        for list_name, control_basis in cases:
            with self.subTest(list_name=list_name):
                item = _ubo_item(entity_id=None, control_basis=control_basis)
                payload = self.target_payload(
                    {
                        "ubo_list": [item],
                        list_name: [item],
                        "ultimate_ownership_chain_complete": False,
                        "ubo_resolution_status": "determined",
                    }
                )
                payload["quality"]["evidence_coverage"] = "complete"
                payload["result_status"] = "complete"

                CorporateTargetContract.model_validate(payload)


class DossierDistributionContractTests(unittest.TestCase):
    def test_valid_target_and_unresolved_document_distribution(self) -> None:
        payload = _single_target_payload()
        payload["documents"].append(
            {
                "source_document_id": "document_unresolved",
                "target_entity_ids": [],
                "target_scope_ids": [],
                "processing_errors": [
                    {
                        "code": "processing_error",
                        "stage": "ingestion",
                        "type": "local_processing_failure",
                    }
                ],
            }
        )
        payload["dossier"].update(
            {
                "source_document_ids": [
                    "document_synthetic",
                    "document_unresolved",
                ],
                "unresolved_source_document_ids": ["document_unresolved"],
                "result_scope_count": 2,
                "result_status": "mixed",
                "result_counts": {
                    "complete": 0,
                    "partial": 0,
                    "review": 1,
                    "failed": 1,
                },
            }
        )
        payload["graph"] = {
            "target_entity_id": None,
            "target_candidates": [
                {
                    "entity_id": "document_synthetic::company_local",
                    "target_entity_id": "company_local",
                    "target_scope_id": "document_synthetic::company_local",
                    "source_document_ids": ["document_synthetic"],
                    "name": "Synthetic Target GmbH",
                }
            ],
        }
        payload["ubo_analysis"] = {}

        CorporateExtractionResultContract.model_validate(payload)

        invalid = copy.deepcopy(payload)
        invalid["dossier"]["result_status"] = "review"
        invalid["dossier"]["result_counts"] = {
            "complete": 0,
            "partial": 0,
            "review": 2,
            "failed": 0,
        }
        with self.assertRaisesRegex(ValidationError, "known target and unresolved-document"):
            CorporateExtractionResultContract.model_validate(invalid)

    def test_result_scope_count_matches_targets_and_unresolved_documents(self) -> None:
        payload = _single_target_payload()
        payload["dossier"].update(
            {
                "result_scope_count": 2,
                "result_counts": {
                    "complete": 0,
                    "partial": 0,
                    "review": 2,
                    "failed": 0,
                },
            }
        )

        with self.assertRaisesRegex(ValidationError, "targets plus unresolved documents"):
            CorporateExtractionResultContract.model_validate(payload)

    def test_result_counts_and_status_match_known_target_statuses(self) -> None:
        payload = _single_target_payload()
        payload["dossier"].update(
            {
                "result_status": "complete",
                "result_counts": {
                    "complete": 1,
                    "partial": 0,
                    "review": 0,
                    "failed": 0,
                },
            }
        )

        with self.assertRaisesRegex(ValidationError, "known target"):
            CorporateExtractionResultContract.model_validate(payload)

    def test_explicit_dossier_summary_requires_every_target_status(self) -> None:
        for omitted_value in ("missing", None):
            with self.subTest(omitted_value=omitted_value), self.assertRaisesRegex(
                ValidationError,
                "explicit dossier result summary requires every target result_status",
            ):
                payload = _single_target_payload()
                if omitted_value == "missing":
                    payload["targets"][0].pop("result_status")
                else:
                    payload["targets"][0]["result_status"] = None
                CorporateExtractionResultContract.model_validate(payload)

    def test_result_counts_sum_and_status_are_internally_consistent(self) -> None:
        payload = _single_target_payload()
        payload["dossier"]["result_counts"]["review"] = 0
        with self.assertRaisesRegex(ValidationError, "sum to result_scope_count"):
            CorporateExtractionResultContract.model_validate(payload)

        payload = _single_target_payload()
        payload["dossier"]["result_status"] = "complete"
        with self.assertRaisesRegex(ValidationError, "summarize result_counts"):
            CorporateExtractionResultContract.model_validate(payload)

    def test_confidence_counts_match_target_confidence_values(self) -> None:
        payload = _single_target_payload()
        payload["dossier"]["confidence_counts"] = {
            "high": 1,
            "medium": 0,
            "low": 0,
            "unknown": 0,
        }

        with self.assertRaisesRegex(ValidationError, "match target confidence"):
            CorporateExtractionResultContract.model_validate(payload)

    def test_legacy_payload_without_additive_summary_fields_remains_valid(self) -> None:
        payload = _single_target_payload()
        payload["targets"][0].pop("result_status")
        for field_name in (
            "result_scope_count",
            "result_status",
            "result_counts",
            "confidence_counts",
        ):
            payload["dossier"].pop(field_name)

        CorporateExtractionResultContract.model_validate(payload)


class DocumentDateContractTests(unittest.TestCase):
    def test_document_dates_are_valid_iso_calendar_dates(self) -> None:
        validated = CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_synthetic",
                "issued_at": "2024-02-29",
                "as_of_date": "2026-09-06",
                "registration_date": None,
            }
        )
        self.assertEqual(validated.issued_at, "2024-02-29")

        invalid_values = (
            "2023-02-29",
            "2026-2-03",
            "03.02.2026",
            "2026-01-01T00:00:00Z",
            "2026-13-01",
        )
        for field_name in ("issued_at", "as_of_date", "registration_date"):
            for invalid_value in invalid_values:
                with self.subTest(
                    field_name=field_name,
                    invalid_value=invalid_value,
                ), self.assertRaises(ValidationError):
                    CorporateDocumentContract.model_validate(
                        {
                            "source_document_id": "document_synthetic",
                            field_name: invalid_value,
                        }
                    )

    def test_missing_and_null_document_dates_remain_valid(self) -> None:
        CorporateDocumentContract.model_validate(
            {"source_document_id": "document_synthetic"}
        )
        CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_synthetic",
                "issued_at": None,
                "as_of_date": None,
                "registration_date": None,
            }
        )

    def test_explicit_formation_deed_requires_consistent_history_metadata(self) -> None:
        CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_synthetic",
                "document_class": "formation_deed",
            }
        )
        CorporateDocumentContract.model_validate(
            {
                "source_document_id": "document_synthetic",
                "document_class": "formation_deed",
                "document_kind": "formation_deed",
                "is_historical": True,
                "freshness_status": "historical",
            }
        )

        invalid_payloads = (
            {
                "source_document_id": "document_synthetic",
                "document_class": "formation_deed",
                "is_historical": False,
            },
            {
                "source_document_id": "document_synthetic",
                "document_class": "formation_deed",
                "freshness_status": "current",
            },
            {
                "source_document_id": "document_synthetic",
                "document_class": "formation_deed",
                "document_kind": "commercial_register_excerpt",
            },
            {
                "source_document_id": "document_synthetic",
                "document_class": "corporate_register_excerpt",
                "document_kind": "formation_deed",
            },
            {
                "source_document_id": "document_synthetic",
                "document_kind": "formation_deed",
                "is_historical": False,
            },
            {
                "source_document_id": "document_synthetic",
                "is_historical": True,
                "freshness_status": "current",
            },
            {
                "source_document_id": "document_synthetic",
                "is_historical": False,
                "freshness_status": "historical",
            },
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                CorporateDocumentContract.model_validate(payload)

    def test_status_event_and_identity_dates_require_real_iso_dates(self) -> None:
        valid_cases = (
            (ExtractionStatusEventContract, "event_date"),
            (IdentityHolderContract, "birth_date"),
        )
        for contract, field_name in valid_cases:
            with self.subTest(contract=contract.__name__, valid=True):
                contract.model_validate({field_name: "2024-02-29"})
            for invalid_value in ("29.02.2024", "2023-02-29", "2026-02-30"):
                with self.subTest(
                    contract=contract.__name__,
                    invalid_value=invalid_value,
                ), self.assertRaises(ValidationError):
                    contract.model_validate({field_name: invalid_value})


class EmptyVariantCompatibilityTests(unittest.TestCase):
    def test_default_only_other_result_is_not_substantive(self) -> None:
        validated = ExtractionResultContract.model_validate(
            {
                "document_result_type": "identity",
                "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
                "other_result": {"ubo_analysis": {}},
            }
        )

        self.assertEqual(validated.document_result_type, "identity")


if __name__ == "__main__":
    unittest.main()
