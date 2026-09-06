"""Pydantic schemas for the strict extraction and response contracts.

These models serve two roles:
- they define the internal validation boundary for LLM output
- they guarantee the shape used by the deterministic post-processing stages

The external API payload is derived from these models, so changes here should
be treated as contract changes even when the endpoint path stays the same.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ENTITY_TYPES = (
    "person",
    "company",
    "trust",
    "foundation",
    "government_body",
    "address",
    "document",
)
RELATIONSHIP_TYPES = (
    "owns",
    "controls",
    "manages",
    "director_of",
    "managing_director_of",
    "shareholder_of",
    "limited_partner_of",
    "general_partner_of",
    "foundation_board_member_of",
    "founder_of_foundation",
    "beneficiary_of_foundation",
    "supervisory_board_member_of",
    "beneficiary_of",
    "trustee_of",
    "settlor_of",
    "registered_at",
    "registered_address",
    "registered_seat",
    "insolvency_administrator_of",
    "deputy_insolvency_administrator_of",
    "auditor_of",
    "authorized_representative_of",
    "mentioned_in",
    "merged_with",
    "absorbed_entity_of",
    "other_role",
)
CONFIDENCE_LEVELS = ("high", "medium", "low")
OWNERSHIP_BASIS = ("direct", "indirect", "unknown")
CONTROL_BASIS = (
    "direct_ownership",
    "indirect_ownership",
    "foundation_control",
    "other_control",
    "senior_managing_official",
)
CHAIN_BASIS = ("direct", "indirect", "control_only")


class EvidenceReference(BaseModel):
    """Document-scoped support for one extracted or derived fact.

    Fields remain nullable so legacy and deterministically derived facts can be
    represented while the extraction pipeline is migrated to complete source
    references. The pipeline, rather than this compatibility model, is
    responsible for bounding evidence text before it reaches a public payload.
    """

    model_config = ConfigDict(extra="forbid")

    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str | None = None
    extraction_method: str | None = None
    provenance_type: str | None = None


class CompanyStatusEvent(BaseModel):
    """One explicitly sourced lifecycle or insolvency event."""

    model_config = ConfigDict(extra="forbid")

    status_type: str | None = None
    status: str | None = None
    event_date: str | None = Field(
        default=None,
        description="Explicit documentary event date; emit ISO YYYY-MM-DD when normalized.",
    )
    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str | None = None
    confidence: Literal["high", "medium", "low"] | None = None


class CompanyStatusDetails(BaseModel):
    """Closed status schema suitable for strict structured extraction."""

    model_config = ConfigDict(extra="forbid")

    events: list[CompanyStatusEvent] = Field(default_factory=list)
    observed_statuses: list[str] = Field(default_factory=list)
    status_conflict: bool = False
    status_resolution: str | None = None


class Entity(BaseModel):
    """One extracted entity with mandatory provenance and confidence."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    entity_type: Literal[
        "person",
        "company",
        "trust",
        "foundation",
        "government_body",
        "address",
        "document",
    ]
    name: str
    canonical_name: str
    jurisdiction: str | None = None
    registration_number: str | None = None
    address: str | None = None
    registered_seat: str | None = None
    registered_address: str | None = None
    status: str | None = None
    status_details: CompanyStatusDetails | None = None
    source_file: str | None = None
    source_document_id: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str
    extraction_method: str | None = None
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]


class Relationship(BaseModel):
    """One extracted relationship between two entity names.

    Relationships are keyed by names rather than IDs because the model often
    emits edges before deduplication has reconciled entity identity.
    """

    model_config = ConfigDict(extra="forbid")

    relationship_id: str
    from_entity_name: str
    to_entity_name: str
    relationship_type: Literal[
        "owns",
        "controls",
        "manages",
        "director_of",
        "managing_director_of",
        "shareholder_of",
        "limited_partner_of",
        "general_partner_of",
        "foundation_board_member_of",
        "founder_of_foundation",
        "beneficiary_of_foundation",
        "supervisory_board_member_of",
        "beneficiary_of",
        "trustee_of",
        "settlor_of",
        "registered_at",
        "registered_address",
        "registered_seat",
        "insolvency_administrator_of",
        "deputy_insolvency_administrator_of",
        "auditor_of",
        "authorized_representative_of",
        "mentioned_in",
        "merged_with",
        "absorbed_entity_of",
        "other_role",
    ]
    ownership_percent: float | None = None
    ownership_basis: Literal["direct", "indirect", "unknown"]
    amount: float | None = Field(default=None, ge=0)
    paid_amount: float | None = Field(default=None, ge=0)
    currency: str | None = None
    amount_kind: str | None = None
    source_file: str | None = None
    source_document_id: str | None = None
    page: int | None = Field(default=None, ge=1)
    evidence_text: str
    extraction_method: str | None = None
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]

    @model_validator(mode="after")
    def validate_economic_fields(self) -> "Relationship":
        """Keep capital and liability amounts on their applicable legal roles."""

        economic_fields_present = any(
            value is not None
            for value in (self.amount, self.paid_amount, self.currency, self.amount_kind)
        )
        if not economic_fields_present:
            return self

        if self.relationship_type not in {"owns", "shareholder_of", "limited_partner_of"}:
            raise ValueError(
                "amount, paid_amount, currency, and amount_kind are only valid on "
                "ownership or limited-partner relationships"
            )
        if self.amount is not None and self.paid_amount is not None and self.paid_amount > self.amount + 0.01:
            raise ValueError("paid_amount must not exceed amount")

        if self.relationship_type == "limited_partner_of":
            if self.paid_amount is not None:
                raise ValueError("limited-partner liability must not be represented as paid capital")
            if self.amount_kind not in {None, "liability_amount"}:
                raise ValueError("limited-partner amounts must use amount_kind='liability_amount'")
            if (self.amount is not None or self.currency is not None) and self.amount_kind != "liability_amount":
                raise ValueError("limited-partner economic fields require amount_kind='liability_amount'")
            if self.amount_kind == "liability_amount" and self.amount is None:
                raise ValueError("limited-partner liability metadata requires an explicit amount")
        elif self.amount_kind not in {None, "subscribed_capital", "capital_contribution"}:
            raise ValueError("ownership amounts must describe subscribed capital")
        return self


class ChunkExtractionResult(BaseModel):
    """Structured fact extraction output produced directly by the LLM."""

    model_config = ConfigDict(extra="forbid")

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


class UBOListItem(BaseModel):
    """Normalized UBO record returned after deterministic graph analysis."""

    model_config = ConfigDict(extra="forbid")

    person_name: str
    canonical_name: str
    total_effective_ownership_percent: float | None = None
    control_basis: list[
        Literal[
            "direct_ownership",
            "indirect_ownership",
            "foundation_control",
            "other_control",
            "senior_managing_official",
        ]
    ] = Field(default_factory=list)
    chains: list[str] = Field(default_factory=list)
    is_fallback_ubo: bool = False
    confidence: Literal["high", "medium", "low"]


class UBOChain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ubo_name: str
    path: list[str] = Field(default_factory=list)
    effective_ownership_percent: float | None = None
    basis: Literal["direct", "indirect", "control_only"]


class UBOAnalysis(BaseModel):
    """Deterministic UBO analysis built from normalized entities and relationships."""

    model_config = ConfigDict(extra="forbid")

    target_entity: str | None = None
    methodology_version: str = "python-ubo-engine-v2"
    ubo_list: list[UBOListItem] = Field(default_factory=list)
    ownership_ubos: list[UBOListItem] = Field(default_factory=list)
    foundation_ubos: list[UBOListItem] = Field(default_factory=list)
    control_ubos: list[UBOListItem] = Field(default_factory=list)
    fallback_ubos: list[UBOListItem] = Field(default_factory=list)
    fallback_candidates: list[UBOListItem] = Field(default_factory=list)
    direct_ownership_layer_complete: bool = False
    ultimate_ownership_chain_complete: bool = False
    resolved_direct_ownership_percent: float = Field(default=0.0, ge=0)
    resolved_ultimate_ownership_percent: float = Field(default=0.0, ge=0)
    unresolved_upstream_entities: list[str] = Field(default_factory=list)
    ubo_resolution_status: Literal[
        "determined",
        "partial",
        "unresolved",
        "fallback_candidate",
        "historical_only",
        "not_applicable",
    ] = "unresolved"
    chains: list[UBOChain] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)
    ambiguous_entities: list[str] = Field(default_factory=list)
    ambiguous_edges: list[str] = Field(default_factory=list)
    unresolved_percentages: list[str] = Field(default_factory=list)
    unresolved_directions: list[str] = Field(default_factory=list)
    unsupported_regions: list[str] = Field(default_factory=list)
    weak_evidence_flags: list[str] = Field(default_factory=list)


class FinalUBOResult(BaseModel):
    """Final internal result before conversion to the frontend response shape."""

    model_config = ConfigDict(extra="forbid")

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    ubo_analysis: UBOAnalysis
