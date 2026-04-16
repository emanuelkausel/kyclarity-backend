"""Pydantic schemas for the strict extraction and response contracts.

These models serve two roles:
- they define the internal validation boundary for LLM output
- they guarantee the shape used by the deterministic post-processing stages

The external API payload is derived from these models, so changes here should
be treated as contract changes even when the endpoint path stays the same.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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
    source_file: str | None = None
    page: int | None = None
    evidence_text: str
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
        "mentioned_in",
        "merged_with",
        "absorbed_entity_of",
        "other_role",
    ]
    ownership_percent: float | None = None
    ownership_basis: Literal["direct", "indirect", "unknown"]
    source_file: str | None = None
    page: int | None = None
    evidence_text: str
    confidence: Literal["high", "medium", "low"]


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
