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
            -(1 if entity.registration_number is not None else 0),
            -len(entity.evidence_text),
            -confidence_rank(entity.confidence),
            canonicalize_name(entity.registration_number or ""),
            canonicalize_name(entity.name),
            entity.entity_id,
        ),
    )
    top = companies[0]
    same_name_registrations = {
        canonicalize_name(entity.registration_number or "")
        for entity in companies
        if canonicalize_name(entity.name) == canonicalize_name(top.name)
        and entity.registration_number
    }
    if len(same_name_registrations) > 1:
        # A display name cannot choose between distinct registered legal
        # persons. Callers must retain an unresolved target instead of using
        # the otherwise deterministic list order as an identity signal.
        return None
    return top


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
        entities_by_name: defaultdict[str, list[Entity]] = defaultdict(list)
        for entity in entities:
            if entity.entity_type == "company":
                entities_by_name[canonicalize_name(entity.name)].append(entity)
        ranked_targets = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        for target_name, _count in ranked_targets:
            target_entities = entities_by_name.get(target_name) or []
            if len(target_entities) == 1:
                return target_entities[0]

    return resolve_company_entity(entities)


def resolve_target_entity_detailed(entities: list[Entity], relationships: list[Relationship]) -> TargetResolutionResult:
    """Resolve the primary subject company/foundation described by the document."""

    preferred_types = {"company", "foundation", "trust"}
    candidate_entities = [entity for entity in entities if entity.entity_type in preferred_types]
    entities_by_name: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in candidate_entities:
        entities_by_name[canonicalize_name(entity.name)].append(entity)
    candidate_scores: defaultdict[int, int] = defaultdict(int)
    incoming_owns: defaultdict[str, int] = defaultdict(int)
    outgoing_owns: defaultdict[str, int] = defaultdict(int)
    outgoing_general_partner_roles: set[str] = set()
    relationship_weights = {
        "general_partner_of": 6,
        "limited_partner_of": 5,
        "managing_director_of": 6,
        "director_of": 6,
        "registered_at": 7,
        "registered_address": 7,
        "registered_seat": 7,
        "owns": 2,
        "shareholder_of": 2,
        "controls": 3,
        "insolvency_administrator_of": 6,
        "deputy_insolvency_administrator_of": 5,
        "auditor_of": 4,
        "authorized_representative_of": 4,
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
        if normalized.relationship_type == "general_partner_of":
            outgoing_general_partner_roles.add(canonicalize_name(normalized.from_entity_name))
        weight = relationship_weights.get(normalized.relationship_type)
        if weight is None:
            continue
        if normalized.relationship_type in {"general_partner_of", "limited_partner_of"}:
            partnership_matches = entities_by_name.get(canonicalize_name(normalized.to_entity_name)) or []
            partnership_target = partnership_matches[0] if len(partnership_matches) == 1 else None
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
        # Address facts point outwards from the registered subject; organ,
        # ownership and insolvency roles point inwards to it.
        candidate_keys = [
            canonicalize_name(normalized.from_entity_name)
            if normalized.relationship_type in {"registered_at", "registered_address", "registered_seat"}
            else canonicalize_name(normalized.to_entity_name)
        ]
        for candidate_key in candidate_keys:
            if not candidate_key:
                continue
            target_matches = entities_by_name.get(candidate_key) or []
            if len(target_matches) != 1:
                # A name-only endpoint cannot choose between different legal
                # persons. Keep both candidates for the explicit ambiguous
                # fallback below instead of assigning the edge by list order.
                continue
            target_entity = target_matches[0]
            if (
                normalized.relationship_type in {"owns", "shareholder_of"}
                and normalize_relationship_endpoint_name(normalized.from_entity_name)
                == normalize_relationship_endpoint_name(normalized.to_entity_name)
            ):
                continue
            candidate_scores[id(target_entity)] += weight

    # When a document contains a full ownership chain, the economically relevant
    # target is usually the terminal company that receives ownership from one or
    # more upstream entities but does not itself own another company in the same
    # extracted graph. Without this bias, a foundation with many governance
    # roles can incorrectly outrank the downstream operating company. A corporate
    # general partner is not terminal for this purpose: its outgoing role points
    # to the partnership whose control is being analysed.
    for candidate_key, matches in entities_by_name.items():
        if len(matches) != 1:
            continue
        entity = matches[0]
        if entity.entity_type != "company":
            continue
        if (
            incoming_owns.get(candidate_key, 0)
            and not outgoing_owns.get(candidate_key, 0)
            and candidate_key not in outgoing_general_partner_roles
        ):
            candidate_scores[id(entity)] += 20

    if candidate_scores:
        entity_by_object_id = {id(entity): entity for entity in candidate_entities}
        ranked_candidates = sorted(
            candidate_scores.items(),
            key=lambda item: (
                -item[1],
                -(1 if entity_by_object_id[item[0]].entity_type == "company" else 0),
                -(1 if entity_by_object_id[item[0]].registration_number is not None else 0),
                -len(entity_by_object_id[item[0]].evidence_text or ""),
                -confidence_rank(entity_by_object_id[item[0]].confidence),
                canonicalize_name(entity_by_object_id[item[0]].registration_number or ""),
                canonicalize_name(entity_by_object_id[item[0]].name),
                entity_by_object_id[item[0]].entity_id,
            ),
        )
        top_key, top_score = ranked_candidates[0]
        if len(ranked_candidates) > 1:
            second_key, second_score = ranked_candidates[1]
            top_entity = entity_by_object_id[top_key]
            second_entity = entity_by_object_id[second_key]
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
            entity=entity_by_object_id[top_key],
            status="resolved",
            candidates=[entity_by_object_id[top_key].name],
        )

    candidates = list(candidate_entities)
    if not candidates:
        return TargetResolutionResult(entity=None, status="unresolved", candidates=[], reason="no_target_candidate")
    candidates.sort(
        key=lambda entity: (
            -(1 if entity.entity_type == "company" else 0),
            -(1 if entity.registration_number is not None else 0),
            -len(entity.evidence_text or ""),
            -confidence_rank(entity.confidence),
            canonicalize_name(entity.registration_number or ""),
            canonicalize_name(entity.name),
            entity.entity_id,
        ),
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
