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
    "beneficiary_of",
    "trustee_of",
    "settlor_of",
    "registered_at",
    "mentioned_in",
    "merged_with",
    "absorbed_entity_of",
)
CONFIDENCE_LEVELS = ("high", "medium", "low")
OWNERSHIP_BASIS = ("direct", "indirect", "unknown")
CONTROL_BASIS = ("ownership", "voting_rights", "management_control", "other")
CHAIN_BASIS = ("direct", "indirect", "control_only")


class Entity(BaseModel):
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
        "beneficiary_of",
        "trustee_of",
        "settlor_of",
        "registered_at",
        "mentioned_in",
        "merged_with",
        "absorbed_entity_of",
    ]
    ownership_percent: float | None = None
    ownership_basis: Literal["direct", "indirect", "unknown"]
    source_file: str | None = None
    page: int | None = None
    evidence_text: str
    confidence: Literal["high", "medium", "low"]


class ChunkExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


class UBOListItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person_name: str
    canonical_name: str
    total_effective_ownership_percent: float | None = None
    control_basis: list[Literal["ownership", "voting_rights", "management_control", "other"]] = Field(
        default_factory=list
    )
    chains: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]


class UBOChain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ubo_name: str
    path: list[str] = Field(default_factory=list)
    effective_ownership_percent: float | None = None
    basis: Literal["direct", "indirect", "control_only"]


class UBOAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ubo_list: list[UBOListItem] = Field(default_factory=list)
    chains: list[UBOChain] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)


class FinalUBOResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    ubo_analysis: UBOAnalysis
