"""Compatibility facade for deterministic entity and relationship cleanup.

The core implementations still live in the backend facade while extraction of
the remaining pure helpers continues incrementally. New code should import from
this module so future moves do not affect call sites.
"""

from __future__ import annotations


def _core():
    from services import backend_service as core

    return core


def normalize_entity(entity):
    return _core().normalize_entity(entity)


def normalize_relationship(relationship):
    return _core().normalize_relationship(relationship)


def deduplicate_entities(entities):
    return _core().deduplicate_entities(entities)


def deduplicate_relationships(relationships):
    return _core().deduplicate_relationships(relationships)


def merge_entities(entities):
    return _core().merge_entities(entities)


def merge_relationships(relationships):
    return _core().merge_relationships(relationships)
