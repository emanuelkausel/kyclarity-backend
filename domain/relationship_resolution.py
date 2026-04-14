"""Ownership and relationship repair helpers.

This module now imports the extracted graph-normalization helpers directly so
callers do not need to route through the backend orchestration facade.
"""

from __future__ import annotations

from services.relationship_service import (
    build_ownership_consistency_notes,
    filter_irrelevant_relationships,
    normalize_ownership_graph,
    repair_relationship_targets,
    validate_relationship_graph,
)
