"""Synthetic, model-validated examples for the public registry contract."""

from __future__ import annotations

from api.response_schemas import JobStatusResponse
from services.registry.schemas import RegistryCheckResult


_NOW = "2026-01-02T12:00:00+00:00"


def _source_snapshot(
    *, available: bool = True, failure_classification: str = "provider_unavailable"
) -> dict[str, object]:
    source = {
        "source_id": "firmenakte_at",
        "category": "commercial_registry_aggregator",
        "provider_name": "Firmenakte",
        "authority": "commercial",
        "retrieval_method": "api",
        "source_record_reference": "654321z",
        "environment": "test",
    }
    return {
        "snapshot_id": "synthetic-snapshot-1",
        "source": source,
        "subject_entity_reference": "synthetic-company-1",
        "retrieved_at": _NOW,
        "observations": [] if not available else [
            {
                "observation_id": "synthetic-registration-observation",
                "normalized_field": "company.registration_number",
                "normalized_value": "654321z",
                "display_value": "654321z",
                "value_type": "string",
                "source": source,
                "retrieved_at": _NOW,
                "extraction_method": "api_projection",
                "entity_match_confidence": 1.0,
            }
        ],
        "availability": "available" if available else "unavailable",
        "missing_fields": [],
        "failure_classification": None if available else failure_classification,
    }


def resolved_corrected_registry_example() -> RegistryCheckResult:
    """Unique synthetic company whose malformed document FNR is corrected."""

    return RegistryCheckResult.model_validate(
        {
            "overall_status": "mismatch_found",
            "confidence_score": 1.0,
            "registry_check_available": True,
            "matched_record": {
                "company_name": "Nordstern Beispieltechnik GmbH",
                "registration_number": "654321z",
                "legal_form": "GmbH",
                "address": "Musterweg 7 1010 Wien Österreich",
                "status": "active",
            },
            "field_comparisons": [
                {
                    "field_name": "registration_number",
                    "extracted_value": "FN 6543212",
                    "registry_value": "654321z",
                    "status": "mismatch",
                }
            ],
            "source_snapshot": _source_snapshot(),
            "contradictions": [
                {
                    "normalized_field": "company.registration_number",
                    "observation_references": ["document-registration", "synthetic-registration-observation"],
                    "source_authorities": [
                        {"source_id": "registry-check-submitted-facts", "authority": "derived"},
                        {"source_id": "firmenakte_at", "authority": "commercial"},
                    ],
                    "comparison_type": "value_mismatch",
                    "materiality": "review",
                    "temporal_relationship": "unknown",
                    "resolution_status": "resolved_by_explicit_policy",
                    "reason_code": "firmenakte_unique_exact_identity_v1",
                    "recommended_escalation": "no_action_required",
                },
                {
                    "normalized_field": "company.registered_address",
                    "observation_references": ["synthetic-address-observation"],
                    "source_authorities": [
                        {"source_id": "firmenakte_at", "authority": "commercial"}
                    ],
                    "comparison_type": "missing_from_one_source",
                    "materiality": "informational",
                    "temporal_relationship": "unknown",
                    "resolution_status": "no_action_required",
                    "reason_code": "provider_only_observation",
                    "recommended_escalation": "no_action_required",
                },
                {
                    "normalized_field": "company.status",
                    "observation_references": ["synthetic-status-observation"],
                    "source_authorities": [
                        {"source_id": "firmenakte_at", "authority": "commercial"}
                    ],
                    "comparison_type": "missing_from_one_source",
                    "materiality": "informational",
                    "temporal_relationship": "unknown",
                    "resolution_status": "no_action_required",
                    "reason_code": "provider_only_observation",
                    "recommended_escalation": "no_action_required",
                },
            ],
            "automatic_verification_attempted": True,
            "unique_company_resolved": True,
            "extracted_facts": {
                "company_name": "Nordstern Beispieltechnik GmbH",
                "registration_number": "FN 6543212",
                "legal_form": "GmbH",
            },
            "registry_observations": {
                "company_name": "Nordstern Beispieltechnik GmbH",
                "registration_number": "654321z",
                "legal_form": "GmbH",
                "status": "active",
                "address_or_seat": "Musterweg 7 1010 Wien Österreich",
            },
            "resolved_verified_facts": {
                "company_name": "Nordstern Beispieltechnik GmbH",
                "registration_number": "654321z",
                "legal_form": "GmbH",
                "status": "active",
                "address_or_seat": "Musterweg 7 1010 Wien Österreich",
            },
            "resolution_policy_id": "firmenakte_unique_exact_identity_v1",
            "resolution_reason": "unique_exact_name_no_identity_conflict",
            "manual_review_required": False,
            "provider_request_count": 1,
        }
    )


def ambiguous_registry_example() -> RegistryCheckResult:
    return RegistryCheckResult(
        overall_status="insufficient_data",
        confidence_score=0.0,
        registry_check_available=False,
        source_snapshot=_source_snapshot(
            available=False, failure_classification="incomplete_identity"
        ),
        automatic_verification_attempted=True,
        extracted_facts={"company_name": "Mehrdeutig Beispiel GmbH", "address_or_seat": "Wien"},
        resolved_verified_facts={
            "company_name": "Mehrdeutig Beispiel GmbH", "address_or_seat": "Wien"
        },
        resolution_reason="identity_ambiguous_or_conflicting",
        manual_review_required=True,
        provider_request_count=1,
    )


def agreement_registry_example() -> RegistryCheckResult:
    example = resolved_corrected_registry_example().model_dump(mode="json")
    example["overall_status"] = "verified"
    example["field_comparisons"][0].update(
        extracted_value="654321z", status="confirmed"
    )
    example["extracted_facts"]["registration_number"] = "654321z"
    example["contradictions"][0].update(
        comparison_type="agreement",
        materiality="informational",
        resolution_status="no_action_required",
        reason_code="normalized_values_agree",
    )
    example["resolution_reason"] = "valid_fnr_identity_consistent"
    return RegistryCheckResult.model_validate(example)


def unavailable_registry_example() -> RegistryCheckResult:
    return RegistryCheckResult(
        overall_status="insufficient_data",
        confidence_score=0.0,
        registry_check_available=False,
        source_snapshot=_source_snapshot(available=False),
        automatic_verification_attempted=True,
        extracted_facts={"company_name": "Ausfall Beispiel GmbH"},
        resolution_reason="direct_lookup_unavailable",
        manual_review_required=True,
        provider_request_count=1,
    )


def not_attempted_registry_example() -> RegistryCheckResult:
    return RegistryCheckResult(
        overall_status="insufficient_data",
        confidence_score=0.0,
        registry_check_available=False,
    )


def completed_job_example(*, registry_check: RegistryCheckResult | None = None) -> JobStatusResponse:
    result: dict[str, object] = {
        "document_result_type": "corporate",
        "entities": [],
        "relationships": [],
        "corporate_result": {
            "entities": [],
            "relationships": [],
            # A completed no-fact example still carries an explicit resolution
            # outcome; a wholly empty default model is not a substantive result.
            "graph": {"target_resolution_status": "unresolved"},
        },
    }
    if registry_check is not None:
        serialized = registry_check.model_dump(mode="json")
        result["registry_check"] = serialized
        result["corporate_result"]["registry_check"] = serialized
    return JobStatusResponse(
        job_id="synthetic-job-1",
        request_id="synthetic-request-1",
        status="completed",
        created_at=_NOW,
        updated_at=_NOW,
        files=["synthetic-register.pdf"],
        started_at=_NOW,
        completed_at=_NOW,
        failed_at=None,
        retry_count=0,
        result_version=None,
        extractor_version=None,
        response_schema_version=None,
        pipeline_version=None,
        postprocess_version=None,
        git_sha=None,
        result=result,
    )


def processing_job_example() -> JobStatusResponse:
    payload = completed_job_example().model_dump(mode="python")
    payload.update(status="processing", result=None, completed_at=None)
    return JobStatusResponse.model_validate(payload)


def failed_job_example() -> JobStatusResponse:
    payload = processing_job_example().model_dump(mode="python")
    error = {
        "code": "processing_error",
        "message": "Document processing failed.",
        "stage": "pipeline",
        "type": "processing_failure",
        "upstream_service": None,
        "request_id": "synthetic-request-1",
        "failure_category": "unknown_failure",
        "retryable": False,
    }
    payload.update(status="failed", failed_at=_NOW, error=error, last_error=error)
    return JobStatusResponse.model_validate(payload)
