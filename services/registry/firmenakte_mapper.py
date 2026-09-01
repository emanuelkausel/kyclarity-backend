"""Strict offline mapping from a sanitized Firmenakte contract to provenance.

There is intentionally no HTTP client or production integration here.  The
outer envelope ignores unknown fields for provider-version forward compatibility;
all mapped nested fields are strict and never retained after validation.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import hashlib
import re
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from domain.source_provenance import (
    AvailabilityStatus,
    EvidenceLocator,
    NormalizedField,
    SourceAuthority,
    SourceCategory,
    SourceEnvironment,
    SourceIdentity,
    SourceObservation,
    SourceSnapshot,
)
from services.registry.matching import normalize_company_name, normalize_location, normalize_person_name


FIRMENAKTE_SOURCE_ID = "firmenakte_at"
FIRMENAKTE_SCHEMA_VERSION = "1"


class FirmenakteOutcome(str, Enum):
    SUCCESS = "success"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    RATE_LIMITED = "rate_limited"
    UNAUTHORIZED = "unauthorized"


class FirmenakteManagingDirectorDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=300)
    role: Literal["managing_director"]

    @field_validator("name")
    @classmethod
    def reject_blank_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("director name cannot be blank")
        return value


class FirmenakteCompanyDTO(BaseModel):
    """Allowlisted subset of a future Firmenakte company response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str | None = Field(default=None, min_length=1, max_length=120)
    registration_number: str = Field(min_length=1, max_length=32)
    company_name: str = Field(min_length=1, max_length=300)
    legal_form: Literal["GMBH", "AG", "OG", "KG"] | None = None
    status: Literal["ACTIVE", "INACTIVE"] | None = None
    registered_address: str | None = Field(default=None, min_length=1, max_length=400)
    managing_directors: tuple[FirmenakteManagingDirectorDTO, ...] | None = None
    updated_at: datetime | None = None

    @field_validator("record_id", "company_name", "registered_address")
    @classmethod
    def reject_blank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("missing text must be null, not blank")
        return value

    @field_validator("updated_at")
    @classmethod
    def require_aware_update_time(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("updated_at must be timezone-aware")
        return value


class FirmenakteEnvelopeDTO(BaseModel):
    """Provider boundary; unknown envelope fields are ignored and never copied."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: str
    outcome: FirmenakteOutcome
    company: FirmenakteCompanyDTO | None = None

    @model_validator(mode="after")
    def validate_outcome_payload(self) -> "FirmenakteEnvelopeDTO":
        if self.outcome == FirmenakteOutcome.SUCCESS and self.company is None:
            raise ValueError("successful response requires company data")
        if self.outcome != FirmenakteOutcome.SUCCESS and self.company is not None:
            raise ValueError("failure response cannot contain company data")
        return self


_LEGAL_FORMS = {"GMBH": "GmbH", "AG": "AG", "OG": "OG", "KG": "KG"}
_STATUSES = {"ACTIVE": "active", "INACTIVE": "inactive"}
_EXPECTED_FIELDS: tuple[NormalizedField, ...] = (
    "company.registration_number",
    "company.name",
    "company.legal_form",
    "company.status",
    "company.registered_address",
    "company.managing_director",
)
_OUTCOME_FAILURES = {
    FirmenakteOutcome.NOT_FOUND: "not_found",
    FirmenakteOutcome.UNAVAILABLE: "provider_unavailable",
    FirmenakteOutcome.RATE_LIMITED: "rate_limited",
    FirmenakteOutcome.UNAUTHORIZED: "unauthorized",
}


def firmenakte_source_identity(*, record_reference: str | None = None) -> SourceIdentity:
    """Return the fixed non-official Firmenakte source classification."""

    return SourceIdentity(
        source_id=FIRMENAKTE_SOURCE_ID,
        category=SourceCategory.COMMERCIAL_REGISTRY_AGGREGATOR,
        provider_name="Firmenakte",
        authority=SourceAuthority.COMMERCIAL,
        retrieval_method="api",
        source_record_reference=record_reference,
        environment=SourceEnvironment.PRODUCTION,
    )


def normalize_austrian_registration_number(value: str) -> str:
    """Normalize only the explicit Austrian FN syntax accepted at this boundary."""

    match = re.fullmatch(r"(?i)\s*FN\s*([1-9]\d{0,8})\s*([a-z])\s*", value)
    if match is None:
        raise ValueError("registration_number must use Austrian FN number and check-letter syntax")
    return f"FN {match.group(1)}{match.group(2).lower()}"


def _stable_id(*parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:20]
    return f"firmenakte:{digest}"


def _failure_snapshot(
    *, retrieved_at: datetime, subject_entity_reference: str, failure_classification: str
) -> SourceSnapshot:
    return SourceSnapshot(
        snapshot_id=_stable_id(subject_entity_reference, retrieved_at.isoformat(), failure_classification),
        source=firmenakte_source_identity(),
        subject_entity_reference=subject_entity_reference,
        retrieved_at=retrieved_at,
        availability=AvailabilityStatus.UNAVAILABLE,
        failure_classification=failure_classification,
    )


def _record_reference(company: FirmenakteCompanyDTO, registration_number: str) -> str:
    # The reference contains only safe record identifiers, never URLs or request data.
    return f"record:{company.record_id}" if company.record_id else f"registration:{registration_number}"


def _observation(
    *,
    field: NormalizedField,
    normalized_value: str,
    display_value: str,
    source: SourceIdentity,
    record_reference: str,
    retrieved_at: datetime,
    effective_at: datetime | None,
    discriminator: str = "",
) -> SourceObservation:
    return SourceObservation(
        observation_id=_stable_id(record_reference, field, normalized_value, discriminator),
        normalized_field=field,
        normalized_value=normalized_value,
        display_value=display_value,
        value_type="string",
        source=source,
        retrieved_at=retrieved_at,
        effective_at=effective_at,
        extraction_method="deterministic_api_mapping",
        evidence_locator=EvidenceLocator(record_identifier=record_reference),
    )


def _map_company(company: FirmenakteCompanyDTO, *, retrieved_at: datetime, subject_entity_reference: str) -> SourceSnapshot:
    try:
        registration_number = normalize_austrian_registration_number(company.registration_number)
    except ValueError:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    company_name = company.company_name.strip()
    if not normalize_company_name(company_name):
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="incomplete_identity",
        )

    record_reference = _record_reference(company, registration_number)
    source = firmenakte_source_identity(record_reference=record_reference)
    effective_at = company.updated_at
    observations = [
        _observation(
            field="company.registration_number",
            normalized_value=registration_number,
            display_value=registration_number,
            source=source,
            record_reference=record_reference,
            retrieved_at=retrieved_at,
            effective_at=effective_at,
        ),
        _observation(
            field="company.name",
            normalized_value=normalize_company_name(company_name),
            display_value=company_name,
            source=source,
            record_reference=record_reference,
            retrieved_at=retrieved_at,
            effective_at=effective_at,
        ),
    ]
    present_fields: set[NormalizedField] = {"company.registration_number", "company.name"}

    optional_values = (
        ("company.legal_form", _LEGAL_FORMS.get(company.legal_form), _LEGAL_FORMS.get(company.legal_form)),
        ("company.status", _STATUSES.get(company.status), _STATUSES.get(company.status)),
        (
            "company.registered_address",
            normalize_location(company.registered_address) if company.registered_address else None,
            company.registered_address,
        ),
    )
    for field, normalized_value, display_value in optional_values:
        if normalized_value is None or display_value is None:
            continue
        present_fields.add(field)
        observations.append(
            _observation(
                field=field,
                normalized_value=normalized_value,
                display_value=display_value,
                source=source,
                record_reference=record_reference,
                retrieved_at=retrieved_at,
                effective_at=effective_at,
            )
        )

    directors = sorted(company.managing_directors or (), key=lambda item: normalize_person_name(item.name))
    for director in directors:
        normalized_name = normalize_person_name(director.name)
        observations.append(
            _observation(
                field="company.managing_director",
                normalized_value=normalized_name,
                display_value=director.name.strip(),
                source=source,
                record_reference=record_reference,
                retrieved_at=retrieved_at,
                effective_at=effective_at,
                discriminator=normalized_name,
            )
        )
    if directors:
        present_fields.add("company.managing_director")

    missing_fields = tuple(field for field in _EXPECTED_FIELDS if field not in present_fields)
    availability = AvailabilityStatus.PARTIAL if missing_fields else AvailabilityStatus.AVAILABLE
    snapshot_id = _stable_id(record_reference, registration_number, retrieved_at.isoformat(), effective_at.isoformat() if effective_at else "")
    return SourceSnapshot(
        snapshot_id=snapshot_id,
        source=source,
        subject_entity_reference=subject_entity_reference,
        retrieved_at=retrieved_at,
        effective_at=effective_at,
        observations=tuple(observations),
        availability=availability,
        missing_fields=missing_fields,
    )


def map_firmenakte_response(
    payload: Mapping[str, Any], *, retrieved_at: datetime, subject_entity_reference: str
) -> SourceSnapshot:
    """Validate and map one in-memory response without retaining or mutating it."""

    if not isinstance(payload, Mapping):
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    if payload.get("schema_version") != FIRMENAKTE_SCHEMA_VERSION:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="unsupported_schema",
        )
    # Missing essential identity is a distinct provider result; malformed types
    # still flow through strict DTO validation as invalid responses.
    if payload.get("outcome") == FirmenakteOutcome.SUCCESS.value:
        company_payload = payload.get("company")
        if isinstance(company_payload, Mapping) and any(
            company_payload.get(field) is None or company_payload.get(field) == ""
            for field in ("registration_number", "company_name")
        ):
            return _failure_snapshot(
                retrieved_at=retrieved_at,
                subject_entity_reference=subject_entity_reference,
                failure_classification="incomplete_identity",
            )
    try:
        envelope = FirmenakteEnvelopeDTO.model_validate(payload)
    except ValidationError:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    if envelope.outcome != FirmenakteOutcome.SUCCESS:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification=_OUTCOME_FAILURES[envelope.outcome],
        )
    return _map_company(envelope.company, retrieved_at=retrieved_at, subject_entity_reference=subject_entity_reference)
