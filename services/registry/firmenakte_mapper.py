"""Offline Firmenakte contract validation and provenance mapping.

Contract trace (accessed 2026-09-01):
- https://docs.firmenakte.at/openapi.json — ``UnternehmensScreener API``,
  OpenAPI 3.0.1, version ``v1``.
- ``GET /api/v1/businesses/{fnr}`` with ``BusinessDetailResponse``.
- Components used here: ``LegalForm``, ``Address``, ``ApiError`` and
  ``ProblemDetails``.

Mapped fields are fnr, name, legalForm, isActive, the first address, and
lastCrawledAt. An explicit projection discards assignments before validation:
the documented detail array contains current and historic functions and
supplies no safe current-role discriminator. Financial, ownership, document,
GISA, Edikt and other response fields are also ignored and never retained.

The company-search endpoint uses the same allowlisted identity projection.
Search-only fields outside that projection are discarded before validation.
This module performs no HTTP requests; transport remains isolated in the
Firmenakte client.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import re
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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
from services.registry.matching import normalize_company_name, normalize_legal_form, normalize_location


FIRMENAKTE_SOURCE_ID = "firmenakte_at"
FIRMENAKTE_OPENAPI_VERSION = "v1"


class _FirmenakteDTO(BaseModel):
    # BusinessDetailResponse contains many documented fields outside this
    # mapper's scope. Extras are ignored so they are not retained, while every
    # field that this mapper reads keeps a strict type.
    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)


class FirmenakteLegalFormDTO(_FirmenakteDTO):
    code: str | None = Field(default=None, min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=200)


class FirmenakteAddressDTO(_FirmenakteDTO):
    street: str | None = Field(default=None, min_length=1, max_length=200)
    house_number: str | None = Field(default=None, alias="houseNumber", min_length=1, max_length=80)
    zip_code: str | None = Field(default=None, alias="zipCode", min_length=1, max_length=32)
    city: str | None = Field(default=None, min_length=1, max_length=160)
    country: str | None = Field(default=None, min_length=1, max_length=120)


class FirmenakteBusinessDetailDTO(_FirmenakteDTO):
    """Allowlisted projection of the official ``BusinessDetailResponse``."""

    fnr: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=300)
    legal_form: FirmenakteLegalFormDTO | None = Field(default=None, alias="legalForm")
    last_crawled_at: datetime | None = Field(default=None, alias="lastCrawledAt")
    is_active: bool | None = Field(default=None, alias="isActive", strict=True)
    addresses: tuple[FirmenakteAddressDTO, ...] = ()

    @field_validator("last_crawled_at")
    @classmethod
    def require_aware_crawl_time(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("lastCrawledAt must be timezone-aware")
        return value


class FirmenakteSearchPageDTO(_FirmenakteDTO):
    """Strict envelope for ``GET /api/v1/businesses``."""

    data: tuple[FirmenakteBusinessDetailDTO, ...]
    page_number: int = Field(alias="pageNumber", ge=1, strict=True)
    page_size: int = Field(alias="pageSize", ge=1, strict=True)
    total_records: int = Field(alias="totalRecords", ge=0, strict=True)
    total_pages: int | None = Field(default=None, alias="totalPages", ge=0, strict=True)


@dataclass(frozen=True)
class FirmenakteSearchPageProjection:
    """Minimized search rows plus pagination needed for completeness checks."""

    candidates: tuple[dict[str, Any], ...]
    page_number: int
    page_size: int
    total_records: int
    total_pages: int | None


def _project_business_detail(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy only mapped fields so unrelated provider sections cannot be retained."""

    projected = {
        key: payload[key]
        for key in ("fnr", "name", "lastCrawledAt", "isActive")
        if key in payload
    }

    legal_form = payload.get("legalForm")
    if isinstance(legal_form, Mapping):
        projected["legalForm"] = {
            key: legal_form[key]
            for key in ("code", "text")
            if key in legal_form
        }
    elif "legalForm" in payload:
        # Preserve invalid container types so strict DTO validation rejects
        # them instead of silently treating malformed mapped data as absent.
        projected["legalForm"] = legal_form

    addresses = payload.get("addresses")
    if isinstance(addresses, (list, tuple)):
        projected_addresses: list[Any] = []
        for address in addresses:
            if isinstance(address, Mapping):
                projected_addresses.append(
                    {
                        key: address[key]
                        for key in ("street", "houseNumber", "zipCode", "city", "country")
                        if key in address
                    }
                )
            else:
                projected_addresses.append(address)
        projected["addresses"] = projected_addresses
    elif "addresses" in payload:
        projected["addresses"] = addresses
    return projected


def project_firmenakte_search_response(payload: Any) -> FirmenakteSearchPageProjection:
    """Validate a search page and return only minimized company identities."""

    if not isinstance(payload, Mapping):
        raise ValueError("Firmenakte search response must be an object")
    data = payload.get("data")
    projected_data = (
        [_project_business_detail(item) if isinstance(item, Mapping) else item for item in data]
        if isinstance(data, (list, tuple))
        else data
    )
    projected = {
        key: payload[key]
        for key in ("pageNumber", "pageSize", "totalRecords", "totalPages")
        if key in payload
    }
    projected["data"] = projected_data
    try:
        page = FirmenakteSearchPageDTO.model_validate(projected)
    except ValidationError as exc:
        raise ValueError("Firmenakte search response failed validation") from exc
    return FirmenakteSearchPageProjection(
        candidates=tuple(
            {
                "fnr": item.fnr,
                "name": item.name,
                "legalForm": item.legal_form.model_dump(by_alias=True, exclude_none=True) if item.legal_form else None,
                "isActive": item.is_active,
                "addresses": [address.model_dump(by_alias=True, exclude_none=True) for address in item.addresses],
            }
            for item in page.data
        ),
        page_number=page.page_number,
        page_size=page.page_size,
        total_records=page.total_records,
        total_pages=page.total_pages,
    )


class FirmenakteApiErrorDTO(_FirmenakteDTO):
    """Official JSON body for HTTP 401 and 429."""

    error: str = Field(min_length=1, max_length=500)


class FirmenakteProblemDetailsDTO(_FirmenakteDTO):
    """Official RFC 7807 body for HTTP 400, 404 and 500."""

    title: str | None = Field(default=None, max_length=300)
    status: int | None = None
    detail: str | None = Field(default=None, max_length=1000)
    instance: str | None = Field(default=None, max_length=500)
    trace_id: str | None = Field(default=None, alias="traceId", max_length=200)
    correlation_id: str | None = Field(default=None, alias="correlationId", max_length=200)
    errors: dict[str, list[str]] | None = Field(default=None, exclude=True)


_EXPECTED_FIELDS: tuple[NormalizedField, ...] = (
    "company.registration_number",
    "company.name",
    "company.legal_form",
    "company.status",
    "company.registered_address",
)
_ERROR_STATUS_CLASSIFICATIONS = {
    400: "invalid_response",
    401: "unauthorized",
    403: "access_denied",
    404: "not_found",
    429: "rate_limited",
    500: "provider_unavailable",
}


def firmenakte_source_identity(*, record_reference: str | None = None) -> SourceIdentity:
    """Return the fixed commercial, non-official Firmenakte classification."""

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
    """Validate the canonical FNR format documented for detail responses."""

    if re.fullmatch(r"[1-9]\d{0,8}[a-z]", value) is None:
        raise ValueError("fnr must be lower-case with no FN prefix, spaces or leading zeros")
    return value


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


def _observation(
    *,
    field: NormalizedField,
    normalized_value: str,
    display_value: str,
    source: SourceIdentity,
    record_reference: str,
    retrieved_at: datetime,
    as_of: datetime | None,
) -> SourceObservation:
    return SourceObservation(
        observation_id=_stable_id(record_reference, field, normalized_value),
        normalized_field=field,
        normalized_value=normalized_value,
        display_value=display_value,
        value_type="string",
        source=source,
        retrieved_at=retrieved_at,
        # lastCrawledAt is a provider fetch/as-of timestamp, not a legal
        # effective date. This limitation is explicitly retained here.
        effective_at=as_of,
        extraction_method="deterministic_api_mapping",
        evidence_locator=EvidenceLocator(record_identifier=record_reference),
    )


def _format_address(address: FirmenakteAddressDTO) -> str | None:
    street_line = " ".join(part for part in (address.street, address.house_number) if part)
    locality = " ".join(part for part in (address.zip_code, address.city) if part)
    parts = [part for part in (street_line, locality, address.country) if part]
    return ", ".join(parts) or None


def _map_company(
    company: FirmenakteBusinessDetailDTO, *, retrieved_at: datetime, subject_entity_reference: str
) -> SourceSnapshot:
    try:
        registration_number = normalize_austrian_registration_number(company.fnr)
    except ValueError:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    company_name = company.name.strip()
    if not normalize_company_name(company_name):
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="incomplete_identity",
        )

    record_reference = f"business:{registration_number}"
    source = firmenakte_source_identity(record_reference=record_reference)
    as_of = company.last_crawled_at
    observations = [
        _observation(
            field="company.registration_number",
            normalized_value=registration_number,
            display_value=registration_number,
            source=source,
            record_reference=record_reference,
            retrieved_at=retrieved_at,
            as_of=as_of,
        ),
        _observation(
            field="company.name",
            normalized_value=normalize_company_name(company_name),
            display_value=company_name,
            source=source,
            record_reference=record_reference,
            retrieved_at=retrieved_at,
            as_of=as_of,
        ),
    ]
    present_fields: set[NormalizedField] = {"company.registration_number", "company.name"}

    if company.legal_form is not None:
        legal_form_value = company.legal_form.code or company.legal_form.text
        observations.append(
            _observation(
                field="company.legal_form",
                normalized_value=normalize_legal_form(legal_form_value),
                display_value=company.legal_form.text,
                source=source,
                record_reference=record_reference,
                retrieved_at=retrieved_at,
                as_of=as_of,
            )
        )
        present_fields.add("company.legal_form")

    if company.is_active is not None:
        status = "active" if company.is_active else "inactive"
        observations.append(
            _observation(
                field="company.status",
                normalized_value=status,
                display_value=status,
                source=source,
                record_reference=record_reference,
                retrieved_at=retrieved_at,
                as_of=as_of,
            )
        )
        present_fields.add("company.status")

    if company.addresses:
        address = _format_address(company.addresses[0])
        if address:
            observations.append(
                _observation(
                    field="company.registered_address",
                    normalized_value=normalize_location(address),
                    display_value=address,
                    source=source,
                    record_reference=record_reference,
                    retrieved_at=retrieved_at,
                    as_of=as_of,
                )
            )
            present_fields.add("company.registered_address")

    missing_fields = tuple(field for field in _EXPECTED_FIELDS if field not in present_fields)
    availability = AvailabilityStatus.PARTIAL if missing_fields else AvailabilityStatus.AVAILABLE
    snapshot_id = _stable_id(
        record_reference,
        retrieved_at.isoformat(),
        as_of.isoformat() if as_of else "",
    )
    return SourceSnapshot(
        snapshot_id=snapshot_id,
        source=source,
        subject_entity_reference=subject_entity_reference,
        retrieved_at=retrieved_at,
        effective_at=as_of,
        observations=tuple(observations),
        availability=availability,
        missing_fields=missing_fields,
    )


def _validate_error_body(payload: Mapping[str, Any], http_status: int) -> bool:
    model = FirmenakteApiErrorDTO if http_status in {401, 429} else FirmenakteProblemDetailsDTO
    try:
        model.model_validate(payload)
    except ValidationError:
        return False
    return True


def map_firmenakte_response(
    payload: Mapping[str, Any],
    *,
    http_status: int = 200,
    retrieved_at: datetime,
    subject_entity_reference: str,
) -> SourceSnapshot:
    """Validate one documented HTTP body and map it without retaining input."""

    if not isinstance(payload, Mapping):
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    if http_status != 200:
        failure = _ERROR_STATUS_CLASSIFICATIONS.get(http_status)
        if failure is None:
            failure = "unexpected_provider_response"
        # HTTP 403 is produced by the provider's Cloudflare edge rather than
        # the documented API DTOs, so its body is deliberately ignored.
        elif http_status != 403 and not _validate_error_body(payload, http_status):
            failure = "invalid_response"
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification=failure,
        )

    if any(payload.get(field) is None or payload.get(field) == "" for field in ("fnr", "name")):
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="incomplete_identity",
        )
    try:
        company = FirmenakteBusinessDetailDTO.model_validate(_project_business_detail(payload))
    except ValidationError:
        return _failure_snapshot(
            retrieved_at=retrieved_at,
            subject_entity_reference=subject_entity_reference,
            failure_classification="invalid_response",
        )
    return _map_company(company, retrieved_at=retrieved_at, subject_entity_reference=subject_entity_reference)
