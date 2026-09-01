"""Pydantic contracts for Austrian registry reconciliation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


PublicNormalizedField = Literal[
    "company_registration_number", "company_name", "legal_form",
    "registered_address_or_seat", "company_status", "managing_director_name",
    "company.registration_number", "company.name", "company.legal_form",
    "company.status", "company.registered_address", "company.managing_director",
]

class _PublicMappingModel(BaseModel):
    """Typed response object with backward-compatible internal mapping reads."""

    def __getitem__(self, key: str):
        return getattr(self, key)


class PublicSourceIdentity(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    category: Literal[
        "uploaded_official_document", "uploaded_non_official_document", "deterministic_parser",
        "llm_extraction", "commercial_registry_aggregator", "secondary_public_website",
        "official_registry", "mock_test",
    ]
    provider_name: str | None = None
    authority: Literal["official", "commercial", "secondary", "derived", "unknown"]
    retrieval_method: str
    source_record_reference: str | None = None
    environment: Literal["production", "test", "mock"] = "production"


class PublicEvidenceLocator(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int | None = None
    field_path: str | None = None
    record_identifier: str | None = None


class PublicObservationMetadata(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    jurisdiction: str | None = None
    language: str | None = None
    extractor_version: str | None = None
    correlation_id: str | None = None


class PublicSourceObservation(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    observation_id: str
    normalized_field: PublicNormalizedField
    normalized_value: str | int | float | bool | None
    display_value: str | None = None
    value_type: Literal["string", "integer", "number", "boolean"] = "string"
    source: PublicSourceIdentity
    retrieved_at: datetime
    effective_at: datetime | None = None
    extraction_method: str
    extraction_confidence: float | None = None
    entity_match_confidence: float | None = None
    evidence_locator: PublicEvidenceLocator | None = None
    expires_at: datetime | None = None
    metadata: PublicObservationMetadata | None = None


class PublicSourceSnapshot(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str
    source: PublicSourceIdentity
    subject_entity_reference: str
    retrieved_at: datetime
    effective_at: datetime | None = None
    observations: list[PublicSourceObservation] = Field(default_factory=list)
    availability: Literal["available", "partial", "unavailable"] = "available"
    missing_fields: list[PublicNormalizedField] = Field(default_factory=list)
    failure_classification: Literal[
        "not_configured", "not_found", "timeout", "access_denied", "unauthorized",
        "rate_limited", "provider_unavailable", "provider_error", "invalid_response",
        "unexpected_provider_response", "unsupported_schema", "incomplete_identity", "unknown",
    ] | None = None


class PublicSourceAuthorityReference(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    authority: Literal["official", "commercial", "secondary", "derived", "unknown"]


class PublicContradiction(_PublicMappingModel):
    model_config = ConfigDict(extra="forbid")

    normalized_field: PublicNormalizedField
    observation_references: tuple[str, ...]
    source_authorities: tuple[PublicSourceAuthorityReference, ...]
    comparison_type: Literal[
        "agreement", "missing_from_one_source", "value_mismatch", "temporal_difference",
        "identity_ambiguity", "stale_observation", "source_unavailable", "incomparable_values",
    ]
    materiality: Literal["informational", "review", "material"]
    temporal_relationship: Literal["same_effective_time", "different_effective_time", "unknown"]
    resolution_status: Literal[
        "unresolved", "no_action_required", "resolved_by_explicit_policy", "resolved_by_user_decision"
    ]
    reason_code: str | None = None
    recommended_escalation: Literal[
        "no_action_required", "manual_review_recommended",
        "authoritative_verification_recommended", "unresolved",
    ]


ResolutionPolicyId = Literal["firmenakte_unique_exact_identity_v1"]
ResolutionReason = Literal[
    "provider_not_configured",
    "valid_fnr_identity_consistent",
    "direct_lookup_unavailable",
    "direct_lookup_identity_conflict",
    "company_name_missing",
    "search_unavailable",
    "search_pagination_incomplete",
    "search_pagination_inconsistent",
    "search_pagination_completeness_unproven",
    "identity_ambiguous_or_conflicting",
    "unique_exact_name_no_identity_conflict",
    "prior_attempt_outcome_unknown",
    "idempotency_state_unavailable",
]


class CompanyFactLayer(BaseModel):
    """Allowlisted company facts shared by extracted, observed, and resolved layers."""

    model_config = ConfigDict(extra="forbid")

    company_name: str | None = Field(default=None, max_length=300, exclude_if=lambda value: value is None)
    registration_number: str | None = Field(default=None, max_length=64, exclude_if=lambda value: value is None)
    legal_form: str | None = Field(default=None, max_length=80, exclude_if=lambda value: value is None)
    status: str | None = Field(default=None, max_length=80, exclude_if=lambda value: value is None)
    address_or_seat: str | None = Field(default=None, max_length=300, exclude_if=lambda value: value is None)

    def __getitem__(self, key: str) -> str | None:
        """Preserve existing internal read access while exposing a typed model."""

        return getattr(self, key)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return self.model_dump(exclude_none=True) == other
        return super().__eq__(other)


class ExtractedCompanyData(BaseModel):
    """Minimal extracted company facts suitable for privacy-safe registry lookup."""

    model_config = ConfigDict(extra="forbid")

    company_name: str | None = Field(default=None, max_length=300)
    registration_number: str | None = Field(default=None, max_length=64)
    legal_form: str | None = Field(default=None, max_length=80)
    address: str | None = Field(default=None, max_length=300)
    seat: str | None = Field(default=None, max_length=120)
    status: str | None = Field(default=None, max_length=80)
    managing_directors: list[str] = Field(default_factory=list)


class RegistryCompanyData(BaseModel):
    """Normalized register facts returned by a provider implementation."""

    model_config = ConfigDict(extra="forbid")

    company_name: str = Field(max_length=300)
    registration_number: str | None = Field(default=None, max_length=64)
    legal_form: str | None = Field(default=None, max_length=80)
    address: str | None = Field(default=None, max_length=300)
    seat: str | None = Field(default=None, max_length=120)
    status: str | None = Field(default=None, max_length=80)
    managing_directors: list[str] = Field(default_factory=list)
    shareholders: list[dict[str, str | float | None]] = Field(default_factory=list, exclude=True)
    raw_source: dict[str, str | list[str] | None] | None = Field(default=None, exclude=True)


class FieldComparison(BaseModel):
    """One deterministic field-by-field comparison result."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    extracted_value: str | list[str] | None = None
    registry_value: str | list[str] | None = None
    status: Literal["confirmed", "mismatch", "missing_in_extraction", "missing_in_registry"]


class RegistryCheckResult(BaseModel):
    """Public result contract for one Austrian registry verification run."""

    model_config = ConfigDict(extra="forbid")

    overall_status: Literal["verified", "partially_verified", "mismatch_found", "insufficient_data"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    registry_check_available: bool = True
    matched_record: RegistryCompanyData | None = None
    field_comparisons: list[FieldComparison] = Field(default_factory=list)
    suggested_enrichments: dict[str, str | list[str]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    # These additive fields expose provenance and unresolved comparisons while
    # preserving the established registry-check response fields above.
    source_snapshot: PublicSourceSnapshot | None = None
    contradictions: tuple[PublicContradiction, ...] = ()
    automatic_verification_attempted: bool = False
    unique_company_resolved: bool = False
    extracted_facts: CompanyFactLayer = Field(default_factory=CompanyFactLayer)
    registry_observations: CompanyFactLayer = Field(default_factory=CompanyFactLayer)
    resolved_verified_facts: CompanyFactLayer = Field(default_factory=CompanyFactLayer)
    resolution_policy_id: ResolutionPolicyId | None = None
    resolution_reason: ResolutionReason | None = None
    manual_review_required: bool = False
    provider_request_count: int = Field(default=0, ge=0, le=2)


class RegistryCheckRequest(BaseModel):
    """Endpoint request payload for Austrian registry verification."""

    model_config = ConfigDict(extra="forbid")

    company: ExtractedCompanyData
    lookup_registration_number: str | None = Field(default=None, max_length=64)
