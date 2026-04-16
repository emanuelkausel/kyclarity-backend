"""Deterministic helpers for resolving chart candidates across pages."""

from __future__ import annotations

from dataclasses import dataclass

from domain.deduplication import deduplicate_entities, merge_entities
from domain.normalization import company_matching_aliases, normalize_whitespace
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference_detailed
from schemas import Entity


@dataclass(frozen=True)
class ChartEntityResolution:
    resolved_name: str | None
    status: str
    confidence: str


def resolve_chart_entity_name(name: str, entities: list[Entity]) -> ChartEntityResolution:
    """Resolve one chart candidate name conservatively against assembled entities."""

    if not name or not entities:
        return ChartEntityResolution(resolved_name=None, status="unresolved", confidence="low")
    alias_index = build_entity_alias_index(entities)
    result = resolve_entity_reference_detailed(
        name,
        alias_index=alias_index,
        preferred_types=("company", "foundation", "trust", "person"),
    )
    if result.entity is not None:
        return ChartEntityResolution(
            resolved_name=result.entity.name,
            status=result.status,
            confidence=result.confidence,
        )
    return ChartEntityResolution(resolved_name=None, status=result.status, confidence=result.confidence)


def merge_chart_entities(entities: list[Entity]) -> list[Entity]:
    """Reuse conservative core dedupe/merge rules for chart entity candidates."""

    return merge_entities(deduplicate_entities(entities))


def chart_alias_overlap(left: str, right: str) -> bool:
    """Check whether two company names share a deterministic chart alias."""

    return bool(company_matching_aliases(left) & company_matching_aliases(right))


def normalize_chart_snippet(text: str) -> str:
    return normalize_whitespace(text).strip()
