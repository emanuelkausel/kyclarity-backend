"""Internal source-observation and deterministic comparison contracts.

This module is deliberately disconnected from extraction response assembly.  It
preserves what each source observed without selecting a source as truth or
mutating document-derived facts.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import Enum
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.registry.matching import (
    normalize_company_name,
    normalize_legal_form,
    normalize_location,
    normalize_person_name,
    normalize_registration_number,
)


class SourceCategory(str, Enum):
    UPLOADED_OFFICIAL_DOCUMENT = "uploaded_official_document"
    UPLOADED_NON_OFFICIAL_DOCUMENT = "uploaded_non_official_document"
    DETERMINISTIC_PARSER = "deterministic_parser"
    LLM_EXTRACTION = "llm_extraction"
    COMMERCIAL_REGISTRY_AGGREGATOR = "commercial_registry_aggregator"
    SECONDARY_PUBLIC_WEBSITE = "secondary_public_website"
    OFFICIAL_REGISTRY = "official_registry"
    MOCK_TEST = "mock_test"


class SourceAuthority(str, Enum):
    OFFICIAL = "official"
    COMMERCIAL = "commercial"
    SECONDARY = "secondary"
    DERIVED = "derived"
    UNKNOWN = "unknown"


class SourceEnvironment(str, Enum):
    PRODUCTION = "production"
    TEST = "test"
    MOCK = "mock"


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class ComparisonType(str, Enum):
    AGREEMENT = "agreement"
    MISSING_FROM_ONE_SOURCE = "missing_from_one_source"
    VALUE_MISMATCH = "value_mismatch"
    TEMPORAL_DIFFERENCE = "temporal_difference"
    IDENTITY_AMBIGUITY = "identity_ambiguity"
    STALE_OBSERVATION = "stale_observation"
    SOURCE_UNAVAILABLE = "source_unavailable"
    INCOMPARABLE_VALUES = "incomparable_values"


class Materiality(str, Enum):
    INFORMATIONAL = "informational"
    REVIEW = "review"
    MATERIAL = "material"


class TemporalRelationship(str, Enum):
    SAME_EFFECTIVE_TIME = "same_effective_time"
    DIFFERENT_EFFECTIVE_TIME = "different_effective_time"
    UNKNOWN = "unknown"


class ResolutionStatus(str, Enum):
    UNRESOLVED = "unresolved"
    NO_ACTION_REQUIRED = "no_action_required"
    RESOLVED_BY_POLICY = "resolved_by_explicit_policy"
    RESOLVED_BY_USER = "resolved_by_user_decision"


class EscalationCategory(str, Enum):
    NONE = "no_action_required"
    MANUAL_REVIEW = "manual_review_recommended"
    AUTHORITATIVE_VERIFICATION = "authoritative_verification_recommended"
    UNRESOLVED = "unresolved"


NormalizedField = Literal[
    "company_registration_number",
    "company_name",
    "legal_form",
    "registered_address_or_seat",
    "company_status",
    "managing_director_name",
    "company.registration_number",
    "company.name",
    "company.legal_form",
    "company.status",
    "company.registered_address",
    "company.managing_director",
]
ValueType = Literal["string", "integer", "number", "boolean"]
NormalizedValue = str | int | float | bool | None


def _require_non_empty(value: str | None) -> str | None:
    if value is not None and not value.strip():
        raise ValueError("missing text must be represented as null, not an empty string")
    if value is not None and re.search(
        r"(?i)(?:<!doctype\s+html|<html\b|authorization\s*:|bearer\s+[a-z0-9._~+/=-]{12,}|api[_ -]?key\s*[:=]|password\s*[:=]|cookie\s*:)",
        value,
    ):
        raise ValueError("secret-like or raw-response content is not permitted")
    return value


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("timestamp must be timezone-aware")
    return value


class SourceIdentity(BaseModel):
    """Stable identity and authority of an observation producer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1, max_length=160)
    category: SourceCategory
    provider_name: str | None = Field(default=None, max_length=160)
    authority: SourceAuthority
    retrieval_method: str = Field(min_length=1, max_length=80)
    source_record_reference: str | None = Field(default=None, max_length=240)
    environment: SourceEnvironment = SourceEnvironment.PRODUCTION

    _non_empty = field_validator(
        "source_id", "provider_name", "retrieval_method", "source_record_reference"
    )(_require_non_empty)


class EvidenceLocator(BaseModel):
    """Minimized evidence pointer; content itself is intentionally excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int | None = Field(default=None, ge=1)
    field_path: str | None = Field(default=None, max_length=240)
    record_identifier: str | None = Field(default=None, max_length=160)

    _non_empty = field_validator("field_path", "record_identifier")(_require_non_empty)

    @model_validator(mode="after")
    def require_locator(self) -> "EvidenceLocator":
        if self.page_number is None and self.field_path is None and self.record_identifier is None:
            raise ValueError("at least one minimized locator is required")
        return self


class ObservationMetadata(BaseModel):
    """Small allowlist of operational metadata that cannot hold provider payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    jurisdiction: str | None = Field(default=None, max_length=16)
    language: str | None = Field(default=None, max_length=16)
    extractor_version: str | None = Field(default=None, max_length=80)
    correlation_id: str | None = Field(default=None, max_length=160)

    _non_empty = field_validator(
        "jurisdiction", "language", "extractor_version", "correlation_id"
    )(_require_non_empty)


class SourceObservation(BaseModel):
    """One immutable field observation, including separate quality signals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation_id: str = Field(min_length=1, max_length=160)
    normalized_field: NormalizedField
    normalized_value: NormalizedValue
    display_value: str | None = Field(default=None, max_length=500)
    value_type: ValueType = "string"
    source: SourceIdentity
    retrieved_at: datetime
    effective_at: datetime | None = None
    extraction_method: str = Field(min_length=1, max_length=80)
    extraction_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    entity_match_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_locator: EvidenceLocator | None = None
    expires_at: datetime | None = None
    metadata: ObservationMetadata | None = None

    _non_empty = field_validator("observation_id", "display_value", "extraction_method")(
        _require_non_empty
    )
    _aware = field_validator("retrieved_at", "effective_at", "expires_at")(_require_aware)

    @model_validator(mode="after")
    def validate_value_type(self) -> "SourceObservation":
        value = self.normalized_value
        if isinstance(value, str):
            _require_non_empty(value)
        if value is not None:
            expected = {
                "string": str,
                "integer": int,
                "number": (int, float),
                "boolean": bool,
            }[self.value_type]
            if not isinstance(value, expected) or (
                self.value_type in {"integer", "number"} and isinstance(value, bool)
            ):
                raise ValueError("normalized value does not match value_type")
        if self.expires_at is not None and self.expires_at < self.retrieved_at:
            raise ValueError("expires_at cannot precede retrieved_at")
        return self


class SourceSnapshot(BaseModel):
    """Coherent output of one source lookup or document-processing event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str = Field(min_length=1, max_length=160)
    source: SourceIdentity
    subject_entity_reference: str = Field(min_length=1, max_length=240)
    retrieved_at: datetime
    effective_at: datetime | None = None
    observations: tuple[SourceObservation, ...] = ()
    availability: AvailabilityStatus = AvailabilityStatus.AVAILABLE
    missing_fields: tuple[NormalizedField, ...] = ()
    failure_classification: Literal[
        "not_configured",
        "not_found",
        "timeout",
        "access_denied",
        "unauthorized",
        "rate_limited",
        "provider_unavailable",
        "provider_error",
        "invalid_response",
        "unexpected_provider_response",
        "unsupported_schema",
        "incomplete_identity",
        "unknown",
    ] | None = None

    _non_empty = field_validator("snapshot_id", "subject_entity_reference")(_require_non_empty)
    _aware = field_validator("retrieved_at", "effective_at")(_require_aware)

    @model_validator(mode="after")
    def validate_coherence(self) -> "SourceSnapshot":
        if self.availability == AvailabilityStatus.UNAVAILABLE and self.observations:
            raise ValueError("an unavailable snapshot cannot contain observations")
        if self.availability == AvailabilityStatus.UNAVAILABLE and self.missing_fields:
            raise ValueError("an unavailable snapshot cannot represent lookup failure as missing fields")
        if self.availability == AvailabilityStatus.UNAVAILABLE and self.failure_classification is None:
            raise ValueError("an unavailable snapshot requires a non-sensitive failure classification")
        if self.availability != AvailabilityStatus.UNAVAILABLE and self.failure_classification is not None:
            raise ValueError("failure classification is reserved for unavailable snapshots")
        if self.availability == AvailabilityStatus.PARTIAL and not self.missing_fields:
            raise ValueError("a partial snapshot must identify absent expected fields")
        if self.availability == AvailabilityStatus.AVAILABLE and self.missing_fields:
            raise ValueError("a complete snapshot cannot identify missing fields")
        if any(observation.source != self.source for observation in self.observations):
            raise ValueError("all snapshot observations must have the snapshot source identity")
        return self


class SourceAuthorityReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    authority: SourceAuthority


class Contradiction(BaseModel):
    """Deterministic comparison outcome; it never designates a winning truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    normalized_field: NormalizedField
    observation_references: tuple[str, ...]
    source_authorities: tuple[SourceAuthorityReference, ...]
    comparison_type: ComparisonType
    materiality: Materiality
    temporal_relationship: TemporalRelationship
    resolution_status: ResolutionStatus
    reason_code: str | None = Field(default=None, max_length=80)
    recommended_escalation: EscalationCategory


class FreshnessPolicy(BaseModel):
    """Explicit comparison-time policy; no wall-clock access keeps results repeatable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_age_seconds: int = Field(gt=0)
    reference_time: datetime

    _aware = field_validator("reference_time")(_require_aware)


_NORMALIZERS = {
    "company_registration_number": normalize_registration_number,
    "company_name": normalize_company_name,
    "legal_form": normalize_legal_form,
    "registered_address_or_seat": normalize_location,
    "company_status": lambda value: " ".join(value.lower().split()),
    "managing_director_name": normalize_person_name,
    "company.registration_number": normalize_registration_number,
    "company.name": normalize_company_name,
    "company.legal_form": normalize_legal_form,
    "company.status": lambda value: " ".join(value.lower().split()),
    "company.registered_address": normalize_location,
    "company.managing_director": normalize_person_name,
}


def _authority_references(observations: tuple[SourceObservation, ...]) -> tuple[SourceAuthorityReference, ...]:
    return tuple(
        SourceAuthorityReference(source_id=item.source.source_id, authority=item.source.authority)
        for item in sorted(observations, key=lambda item: (item.source.source_id, item.observation_id))
    )


def _temporal_relationship(observations: tuple[SourceObservation, ...]) -> TemporalRelationship:
    effective_times = {item.effective_at for item in observations}
    if None in effective_times:
        return TemporalRelationship.UNKNOWN
    if len(effective_times) > 1:
        return TemporalRelationship.DIFFERENT_EFFECTIVE_TIME
    return TemporalRelationship.SAME_EFFECTIVE_TIME


def _result(
    field: NormalizedField,
    observations: tuple[SourceObservation, ...],
    comparison_type: ComparisonType,
    *,
    reason_code: str,
) -> Contradiction:
    no_action = comparison_type == ComparisonType.AGREEMENT
    escalation = EscalationCategory.NONE if no_action else EscalationCategory.MANUAL_REVIEW
    if comparison_type in {ComparisonType.VALUE_MISMATCH, ComparisonType.IDENTITY_AMBIGUITY}:
        escalation = EscalationCategory.AUTHORITATIVE_VERIFICATION
    return Contradiction(
        normalized_field=field,
        observation_references=tuple(sorted(item.observation_id for item in observations)),
        source_authorities=_authority_references(observations),
        comparison_type=comparison_type,
        materiality=Materiality.INFORMATIONAL if no_action else Materiality.REVIEW,
        temporal_relationship=_temporal_relationship(observations),
        resolution_status=ResolutionStatus.NO_ACTION_REQUIRED if no_action else ResolutionStatus.UNRESOLVED,
        reason_code=reason_code,
        recommended_escalation=escalation,
    )


def compare_observations(
    observations: list[SourceObservation] | tuple[SourceObservation, ...],
    *,
    freshness_policy: FreshnessPolicy | None = None,
    minimum_entity_match_confidence: float = 0.8,
) -> tuple[Contradiction, ...]:
    """Compare same-field observations pairwise without mutating or resolving them."""

    if not 0.0 <= minimum_entity_match_confidence <= 1.0:
        raise ValueError("minimum_entity_match_confidence must be between 0 and 1")
    ordered = tuple(sorted(observations, key=lambda item: item.observation_id))
    results: list[Contradiction] = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if left.normalized_field != right.normalized_field:
                continue
            pair = (left, right)
            field = left.normalized_field
            match_scores = [item.entity_match_confidence for item in pair if item.entity_match_confidence is not None]
            if match_scores and min(match_scores) < minimum_entity_match_confidence:
                results.append(_result(field, pair, ComparisonType.IDENTITY_AMBIGUITY, reason_code="entity_match_below_threshold"))
                continue
            if freshness_policy is not None and any(
                freshness_policy.reference_time - item.retrieved_at
                > timedelta(seconds=freshness_policy.maximum_age_seconds)
                or (item.expires_at is not None and item.expires_at < freshness_policy.reference_time)
                for item in pair
            ):
                results.append(_result(field, pair, ComparisonType.STALE_OBSERVATION, reason_code="explicit_freshness_policy"))
                continue
            if left.normalized_value is None or right.normalized_value is None:
                comparison_type = (
                    ComparisonType.AGREEMENT
                    if left.normalized_value is None and right.normalized_value is None
                    else ComparisonType.MISSING_FROM_ONE_SOURCE
                )
                results.append(_result(field, pair, comparison_type, reason_code="null_value_comparison"))
                continue
            if left.value_type != right.value_type or left.value_type != "string":
                results.append(_result(field, pair, ComparisonType.INCOMPARABLE_VALUES, reason_code="unsupported_or_different_value_types"))
                continue
            normalize = _NORMALIZERS[field]
            same_value = normalize(str(left.normalized_value)) == normalize(str(right.normalized_value))
            if same_value and _temporal_relationship(pair) == TemporalRelationship.DIFFERENT_EFFECTIVE_TIME:
                comparison_type = ComparisonType.TEMPORAL_DIFFERENCE
                reason = "same_value_different_effective_time"
            else:
                comparison_type = ComparisonType.AGREEMENT if same_value else ComparisonType.VALUE_MISMATCH
                reason = "normalized_values_agree" if same_value else "normalized_values_differ"
            results.append(_result(field, pair, comparison_type, reason_code=reason))
    return tuple(
        sorted(
            results,
            key=lambda item: (item.normalized_field, item.observation_references, item.comparison_type),
        )
    )


def compare_snapshots(
    snapshots: list[SourceSnapshot] | tuple[SourceSnapshot, ...],
    *,
    freshness_policy: FreshnessPolicy | None = None,
    minimum_entity_match_confidence: float = 0.8,
) -> tuple[Contradiction, ...]:
    """Compare available snapshots and preserve unavailable/missing distinctions."""

    ordered = tuple(sorted(snapshots, key=lambda item: item.snapshot_id))
    results: list[Contradiction] = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            for field in _NORMALIZERS:
                left_items = tuple(item for item in left.observations if item.normalized_field == field)
                right_items = tuple(item for item in right.observations if item.normalized_field == field)
                available_items = left_items + right_items
                if left.availability == AvailabilityStatus.UNAVAILABLE or right.availability == AvailabilityStatus.UNAVAILABLE:
                    # A failed lookup supplies no negative fact and therefore cannot contradict a value.
                    results.append(_result(field, available_items, ComparisonType.SOURCE_UNAVAILABLE, reason_code="source_lookup_unavailable"))
                elif not left_items and not right_items:
                    # Absence on both sides contains no field observation to compare.
                    continue
                elif not left_items or not right_items:
                    results.append(_result(field, available_items, ComparisonType.MISSING_FROM_ONE_SOURCE, reason_code="field_not_observed"))
                else:
                    # Only compare observations across snapshots. Multiple values
                    # from one source remain independent but are not contradictions
                    # with themselves in this cross-source operation.
                    for left_item in left_items:
                        for right_item in right_items:
                            results.extend(
                                compare_observations(
                                    (left_item, right_item),
                                    freshness_policy=freshness_policy,
                                    minimum_entity_match_confidence=minimum_entity_match_confidence,
                                )
                            )
    return tuple(
        sorted(results, key=lambda item: (item.normalized_field, item.observation_references, item.comparison_type))
    )
