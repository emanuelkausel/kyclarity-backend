"""Compatibility facade for ownership and relationship repair logic."""

from __future__ import annotations


def _core():
    from services import backend_service as core

    return core


def filter_irrelevant_relationships(relationships, entities):
    return _core().filter_irrelevant_relationships(relationships, entities)


def repair_relationship_targets(entities, relationships, *, share_capital, contributions):
    return _core().repair_relationship_targets(
        entities,
        relationships,
        share_capital=share_capital,
        contributions=contributions,
    )


def normalize_ownership_graph(
    entities,
    relationships,
    *,
    share_capital,
    contributions,
    repaired_relationship_keys=None,
):
    return _core().normalize_ownership_graph(
        entities,
        relationships,
        share_capital=share_capital,
        contributions=contributions,
        repaired_relationship_keys=repaired_relationship_keys,
    )


def validate_relationship_graph(entities, relationships):
    return _core().validate_relationship_graph(entities, relationships)


def build_ownership_consistency_notes(entities, relationships, *, share_capital, contributions):
    return _core().build_ownership_consistency_notes(
        entities,
        relationships,
        share_capital=share_capital,
        contributions=contributions,
    )
