"""Local chart candidate models used before deterministic graph assembly.

These lightweight dataclasses deliberately keep page-local uncertainty intact.
The chart path should accumulate candidate evidence first and only collapse it
once cross-page alias resolution and deterministic graph rules have run.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChartRegionRef:
    page: int | None
    line_start: int
    line_end: int
    snippet: str
    cluster_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    region_type: str | None = None


@dataclass(frozen=True)
class ChartEntityCandidate:
    name: str
    entity_type: str
    page: int | None
    confidence: str
    provenance_type: str
    region: ChartRegionRef
    registration_number: str | None = None
    jurisdiction: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChartEdgeCandidate:
    from_name: str | None
    to_name: str | None
    relationship_type: str
    ownership_percent: float | None
    ownership_basis: str
    page: int | None
    confidence: str
    provenance_type: str
    direction_resolved: bool
    region: ChartRegionRef
    source_cluster_id: str | None = None
    target_cluster_id: str | None = None


@dataclass(frozen=True)
class ChartRoleCandidate:
    person_name: str
    target_name: str | None
    relationship_type: str
    page: int | None
    confidence: str
    provenance_type: str
    region: ChartRegionRef
    role_label: str | None = None


@dataclass(frozen=True)
class ChartPercentageCandidate:
    value: float | None
    page: int | None
    confidence: str
    provenance_type: str
    region: ChartRegionRef
    label: str | None = None


@dataclass
class ChartPageCandidates:
    page: int | None
    entities: list[ChartEntityCandidate] = field(default_factory=list)
    edges: list[ChartEdgeCandidate] = field(default_factory=list)
    roles: list[ChartRoleCandidate] = field(default_factory=list)
    percentages: list[ChartPercentageCandidate] = field(default_factory=list)
    ambiguous_entities: list[str] = field(default_factory=list)
    ambiguous_edges: list[str] = field(default_factory=list)
    unresolved_percentages: list[str] = field(default_factory=list)
    unresolved_directions: list[str] = field(default_factory=list)
    unsupported_regions: list[str] = field(default_factory=list)
    weak_evidence_flags: list[str] = field(default_factory=list)
    microcase_regions: list[ChartRegionRef] = field(default_factory=list)
    local_subgraph_count: int = 0
