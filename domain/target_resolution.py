"""Deterministic target entity resolution helpers.

These functions are split out of the backend facade so ownership enrichment,
graph normalization, and UBO derivation can depend on a dedicated domain
module instead of the monolithic orchestration file.
"""

from __future__ import annotations

from schemas import Entity, Relationship


def _core():
    from services import backend_service as core

    return core


def resolve_shareholder_target_entity(
    entities: list[Entity],
    relationships: list[Relationship],
) -> Entity | None:
    """Choose the most plausible target company for share-capital enrichment."""

    core = _core()

    # When the document subject can already be identified from target-facing
    # roles (registered office, managing director, etc.), prefer that company
    # over whichever company noisy shareholder rows currently point to.
    document_subject = resolve_target_entity(entities, relationships)
    if document_subject is not None and document_subject.entity_type == "company":
        return document_subject

    candidate_counts: dict[str, int] = {}
    for relationship in relationships:
        if relationship.relationship_type not in {"shareholder_of", "owns"}:
            continue
        if core.normalize_ownership_percent(relationship.ownership_percent) is not None:
            continue
        key = core.canonicalize_name(relationship.to_entity_name)
        if key:
            candidate_counts[key] = candidate_counts.get(key, 0) + 1

    if candidate_counts:
        entity_by_name = {
            core.canonicalize_name(entity.name): entity
            for entity in entities
            if entity.entity_type == "company"
        }
        ranked_targets = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        for target_name, _count in ranked_targets:
            target_entity = entity_by_name.get(target_name)
            if target_entity is not None:
                return target_entity

    return core.resolve_company_entity(entities)


def resolve_target_entity(entities: list[Entity], relationships: list[Relationship]) -> Entity | None:
    """Resolve the primary subject company/foundation described by the document."""

    core = _core()

    preferred_types = {"company", "foundation", "trust"}
    entity_by_name = {
        core.canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type in preferred_types
    }
    candidate_scores: dict[str, int] = {}
    relationship_weights = {
        # The document subject is usually the entity being owned/managed/registered,
        # not an upstream shareholder that itself happens to have owners. Roles that
        # are inherently target-facing therefore get the strongest weight.
        "general_partner_of": 6,
        "limited_partner_of": 5,
        "managing_director_of": 6,
        "director_of": 6,
        "registered_at": 7,
        "owns": 2,
        "shareholder_of": 2,
        "controls": 3,
        "foundation_board_member_of": 4,
        "founder_of_foundation": 4,
        "beneficiary_of_foundation": 4,
        "supervisory_board_member_of": 4,
    }

    for relationship in relationships:
        normalized = core.normalize_relationship(relationship)
        weight = relationship_weights.get(normalized.relationship_type)
        if weight is None:
            continue
        candidate_keys: list[str] = []
        if normalized.relationship_type == "registered_at":
            candidate_keys.append(core.canonicalize_name(normalized.from_entity_name))
        else:
            candidate_keys.append(core.canonicalize_name(normalized.to_entity_name))
        for candidate_key in candidate_keys:
            if not candidate_key:
                continue
            target_entity = entity_by_name.get(candidate_key)
            if target_entity is None:
                continue
            if (
                normalized.relationship_type in {"owns", "shareholder_of"}
                and core.normalize_relationship_endpoint_name(normalized.from_entity_name)
                == core.normalize_relationship_endpoint_name(normalized.to_entity_name)
            ):
                continue
            candidate_scores[candidate_key] = candidate_scores.get(candidate_key, 0) + weight

    if candidate_scores:
        ranked_candidates = sorted(
            candidate_scores.items(),
            key=lambda item: (
                item[1],
                entity_by_name[item[0]].entity_type == "company",
                entity_by_name[item[0]].registration_number is not None,
                len(entity_by_name[item[0]].evidence_text or ""),
                core.confidence_rank(entity_by_name[item[0]].confidence),
            ),
            reverse=True,
        )
        return entity_by_name[ranked_candidates[0][0]]

    candidates = list(entity_by_name.values())
    if not candidates:
        return None
    candidates.sort(
        key=lambda entity: (
            entity.entity_type == "company",
            entity.registration_number is not None,
            len(entity.evidence_text or ""),
            core.confidence_rank(entity.confidence),
        ),
        reverse=True,
    )
    return candidates[0]
