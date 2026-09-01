"""Pydantic contracts for Austrian registry reconciliation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
    source_snapshot: dict[str, object] | None = None
    contradictions: tuple[dict[str, object], ...] = ()


class RegistryCheckRequest(BaseModel):
    """Endpoint request payload for Austrian registry verification."""

    model_config = ConfigDict(extra="forbid")

    company: ExtractedCompanyData
    lookup_registration_number: str | None = Field(default=None, max_length=64)
