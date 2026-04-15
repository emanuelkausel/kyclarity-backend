"""Deterministic target entity resolution helpers.

These helpers choose the primary subject company/foundation/trust described by
the document without depending on the backend orchestration facade.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from domain.deduplication import normalize_relationship
from domain.normalization import canonicalize_name, confidence_rank, normalize_relationship_endpoint_name
from domain.relationship_patterns import PARTNERSHIP_LEGAL_FORM_PATTERN
from schemas import Entity, Relationship
from services.parser_service import normalize_ownership_percent


@dataclass
class TargetResolutionResult:
    entity: Entity | None
    status: str
    candidates: list[str]
    reason: str | None = None


def resolve_company_entity(entities: list[Entity]) -> Entity | None:
    companies = [entity for entity in entities if entity.entity_type == "company"]
    if not companies:
        return None
    companies.sort(
        key=lambda entity: (
            entity.registration_number is not None,
            len(entity.evidence_text),
            confidence_rank(entity.confidence),
        ),
        reverse=True,
    )
    return companies[0]


def resolve_shareholder_target_entity(
    entities: list[Entity],
    relationships: list[Relationship],
) -> Entity | None:
    """Choose the most plausible target company for share-capital enrichment."""

    document_subject = resolve_target_entity(entities, relationships)
    if document_subject is not None and document_subject.entity_type == "company":
        return document_subject

    candidate_counts: dict[str, int] = {}
    for relationship in relationships:
        if relationship.relationship_type not in {"shareholder_of", "owns"}:
            continue
        if normalize_ownership_percent(relationship.ownership_percent) is not None:
            continue
        key = canonicalize_name(relationship.to_entity_name)
        if key:
            candidate_counts[key] = candidate_counts.get(key, 0) + 1

    if candidate_counts:
        entity_by_name = {
            canonicalize_name(entity.name): entity
            for entity in entities
            if entity.entity_type == "company"
        }
        ranked_targets = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        for target_name, _count in ranked_targets:
            target_entity = entity_by_name.get(target_name)
            if target_entity is not None:
                return target_entity

    return resolve_company_entity(entities)


def resolve_target_entity_detailed(entities: list[Entity], relationships: list[Relationship]) -> TargetResolutionResult:
    """Resolve the primary subject company/foundation described by the document."""

    preferred_types = {"company", "foundation", "trust"}
    entity_by_name = {
        canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type in preferred_types
    }
    candidate_scores: dict[str, int] = {}
    incoming_owns: defaultdict[str, int] = defaultdict(int)
    outgoing_owns: defaultdict[str, int] = defaultdict(int)
    relationship_weights = {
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
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type == "owns" and normalize_ownership_percent(normalized.ownership_percent) is not None:
            incoming_owns[canonicalize_name(normalized.to_entity_name)] += 1
            outgoing_owns[canonicalize_name(normalized.from_entity_name)] += 1
        weight = relationship_weights.get(normalized.relationship_type)
        if weight is None:
            continue
        if normalized.relationship_type in {"general_partner_of", "limited_partner_of"}:
            partnership_target = entity_by_name.get(canonicalize_name(normalized.to_entity_name))
            partnership_context = (
                " ".join(
                    part
                    for part in [
                        partnership_target.name,
                        partnership_target.canonical_name,
                        partnership_target.evidence_text or "",
                    ]
                    if part
                )
                if partnership_target is not None
                else normalized.to_entity_name
            )
            if not PARTNERSHIP_LEGAL_FORM_PATTERN.search(partnership_context):
                continue
        candidate_keys = [
            canonicalize_name(normalized.from_entity_name)
            if normalized.relationship_type == "registered_at"
            else canonicalize_name(normalized.to_entity_name)
        ]
        for candidate_key in candidate_keys:
            if not candidate_key:
                continue
            target_entity = entity_by_name.get(candidate_key)
            if target_entity is None:
                continue
            if (
                normalized.relationship_type in {"owns", "shareholder_of"}
                and normalize_relationship_endpoint_name(normalized.from_entity_name)
                == normalize_relationship_endpoint_name(normalized.to_entity_name)
            ):
                continue
            candidate_scores[candidate_key] = candidate_scores.get(candidate_key, 0) + weight

    # When a document contains a full ownership chain, the economically relevant
    # target is usually the terminal company that receives ownership from one or
    # more upstream entities but does not itself own another company in the same
    # extracted graph. Without this bias, a foundation with many governance
    # roles can incorrectly outrank the downstream operating company.
    for candidate_key, entity in entity_by_name.items():
        if entity.entity_type != "company":
            continue
        if incoming_owns.get(candidate_key, 0) and not outgoing_owns.get(candidate_key, 0):
            candidate_scores[candidate_key] = candidate_scores.get(candidate_key, 0) + 20

    if candidate_scores:
        ranked_candidates = sorted(
            candidate_scores.items(),
            key=lambda item: (
                item[1],
                entity_by_name[item[0]].entity_type == "company",
                entity_by_name[item[0]].registration_number is not None,
                len(entity_by_name[item[0]].evidence_text or ""),
                confidence_rank(entity_by_name[item[0]].confidence),
            ),
            reverse=True,
        )
        top_key, top_score = ranked_candidates[0]
        if len(ranked_candidates) > 1:
            second_key, second_score = ranked_candidates[1]
            top_entity = entity_by_name[top_key]
            second_entity = entity_by_name[second_key]
            if (
                top_entity.entity_type == second_entity.entity_type
                and abs(top_score - second_score) <= 2
                and abs(confidence_rank(top_entity.confidence) - confidence_rank(second_entity.confidence)) <= 1
                and bool(top_entity.registration_number) == bool(second_entity.registration_number)
            ):
                return TargetResolutionResult(
                    entity=None,
                    status="ambiguous",
                    candidates=[top_entity.name, second_entity.name],
                    reason="multiple_plausible_targets",
                )
        return TargetResolutionResult(
            entity=entity_by_name[top_key],
            status="resolved",
            candidates=[entity_by_name[top_key].name],
        )

    candidates = list(entity_by_name.values())
    if not candidates:
        return TargetResolutionResult(entity=None, status="unresolved", candidates=[], reason="no_target_candidate")
    candidates.sort(
        key=lambda entity: (
            entity.entity_type == "company",
            entity.registration_number is not None,
            len(entity.evidence_text or ""),
            confidence_rank(entity.confidence),
        ),
        reverse=True,
    )
    if len(candidates) > 1:
        first, second = candidates[0], candidates[1]
        if (
            first.entity_type == second.entity_type
            and bool(first.registration_number) == bool(second.registration_number)
            and abs(confidence_rank(first.confidence) - confidence_rank(second.confidence)) <= 1
        ):
            return TargetResolutionResult(
                entity=None,
                status="ambiguous",
                candidates=[first.name, second.name],
                reason="fallback_target_ambiguous",
            )
    return TargetResolutionResult(entity=candidates[0], status="resolved", candidates=[candidates[0].name])


def resolve_target_entity(entities: list[Entity], relationships: list[Relationship]) -> Entity | None:
    return resolve_target_entity_detailed(entities, relationships).entity
