"""Deterministic UBO derivation helpers.

This module keeps legal classification logic out of the transport layer. The
LLM only extracts candidate facts; Python remains the truth-maintainer for UBO
chains, fallback handling, and audit notes.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from domain.deduplication import normalize_relationship
from domain.normalization import canonicalize_name, company_core_name, confidence_rank
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference
from domain.target_resolution import resolve_target_entity
from schemas import Entity, Relationship, UBOAnalysis


def add_fn_ambiguity_notes(entities: list[Entity], ambiguities: list[str]) -> list[str]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for entity in entities:
        if entity.entity_type != "company":
            continue
        grouped[company_core_name(entity.name)].add(entity.registration_number or "")
    notes = list(ambiguities)
    for core_name, reg_numbers in grouped.items():
        meaningful = {value for value in reg_numbers if value}
        if len(meaningful) > 1:
            notes.append(
                f"Mehrere Gesellschaften mit aehnlichem Namen und unterschiedlicher FN erkannt: {core_name}"
            )
    return sorted(set(note for note in notes if note))


def make_ubo_item(
    *,
    person_name: str,
    percent: float | None,
    control_basis: str,
    chains: list[str],
    confidence: str,
    is_fallback_ubo: bool = False,
) -> dict[str, Any]:
    return {
        "person_name": person_name,
        "canonical_name": canonicalize_name(person_name),
        "total_effective_ownership_percent": round(percent, 4) if percent is not None else None,
        "control_basis": [control_basis],
        "chains": sorted(set(chains)),
        "is_fallback_ubo": is_fallback_ubo,
        "confidence": confidence,
    }


def build_ubo_analysis(
    entities: list[Entity],
    relationships: list[Relationship],
    share_capital: float | None,
    capital_evidence: str | None,
    ambiguities: list[str],
) -> Any:
    """Derive UBOs deterministically from the normalized relationship graph."""

    if not any(entity.entity_type in {"company", "foundation", "trust"} for entity in entities):
        return UBOAnalysis.model_validate(
            {
                "target_entity": None,
                "methodology_version": "python-ubo-engine-v2",
                "ubo_list": [],
                "ownership_ubos": [],
                "foundation_ubos": [],
                "control_ubos": [],
                "fallback_ubos": [],
                "chains": [],
                "notes": [],
                "unresolved_ambiguities": [],
            }
        )

    entity_by_name = {entity.name: entity for entity in entities}
    alias_index = build_entity_alias_index(entities)
    incoming_ownership: dict[str, list[Relationship]] = defaultdict(list)
    outgoing_role_edges: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type == "owns" and normalized.ownership_percent is not None:
            incoming_ownership[normalized.to_entity_name].append(normalized)
        else:
            outgoing_role_edges[normalized.from_entity_name].append(normalized)

    target_entity = resolve_target_entity(entities, relationships)
    # A wholly owned corporate general partner can otherwise look like the
    # ownership target. The partnership role destination is stronger structural
    # evidence about the entity whose control is being analysed.
    partnership_targets = [
        resolve_entity_reference(
            normalize_relationship(relationship).to_entity_name,
            alias_index=alias_index,
            preferred_types=("company",),
        )
        for relationship in relationships
        if normalize_relationship(relationship).relationship_type == "general_partner_of"
    ]
    resolved_partnership_targets = [candidate for candidate in partnership_targets if candidate is not None]
    if len({candidate.name for candidate in resolved_partnership_targets}) == 1:
        target_entity = resolved_partnership_targets[0]
    chains: list[dict[str, Any]] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    foundation_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    control_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    foundation_exposure: dict[str, float | None] = {}

    def walk_ownership(target_name: str, current_percent: float | None, path: list[str], visited: set[str]) -> None:
        if target_name in visited:
            return
        visited = visited | {target_name}
        for relationship in incoming_ownership.get(target_name, []):
            owner_name = relationship.from_entity_name
            owner_entity = resolve_entity_reference(
                owner_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if not owner_entity:
                continue
            effective_percent = (
                relationship.ownership_percent
                if current_percent is None
                else round((current_percent * relationship.ownership_percent) / 100, 4)
            )
            next_path = [owner_name, *path]
            if owner_entity.entity_type == "person":
                person_name = owner_entity.name
                next_path = [person_name, *path]
                basis = "direct" if len(next_path) == 2 else "indirect"
                chains.append(
                    {
                        "ubo_name": person_name,
                        "path": next_path,
                        "effective_ownership_percent": effective_percent,
                        "basis": basis,
                    }
                )
                ownership_totals[person_name] += effective_percent
                ownership_chain_strings[person_name].append(" -> ".join(next_path))
            else:
                if owner_entity.entity_type in {"foundation", "trust"}:
                    existing = foundation_exposure.get(owner_name)
                    foundation_exposure[owner_name] = effective_percent if existing is None else max(existing, effective_percent)
                walk_ownership(owner_name, effective_percent, next_path, visited)

    if target_entity:
        walk_ownership(target_entity.name, None, [target_entity.name], set())

    ownership_ubos: list[dict[str, Any]] = []
    for person_name, total_percent in sorted(ownership_totals.items()):
        if total_percent < 25:
            continue
        basis = (
            "direct_ownership"
            if all(len(chain.split(" -> ")) == 2 for chain in ownership_chain_strings[person_name])
            else "indirect_ownership"
        )
        confidence = "high" if share_capital is not None and not ambiguities else ("medium" if not ambiguities else "low")
        ownership_ubos.append(
            make_ubo_item(
                person_name=person_name,
                percent=total_percent,
                control_basis=basis,
                chains=ownership_chain_strings[person_name],
                confidence=confidence,
            )
        )

    foundation_ubos: list[dict[str, Any]] = []
    foundation_role_types = {
        "foundation_board_member_of",
        "founder_of_foundation",
        "beneficiary_of_foundation",
        "supervisory_board_member_of",
        "controls",
    }
    relevant_foundations: set[str] = set()
    if target_entity and target_entity.entity_type == "foundation":
        relevant_foundations.add(target_entity.name)
    for foundation_name, exposure in foundation_exposure.items():
        if exposure is None or exposure >= 25:
            relevant_foundations.add(foundation_name)
    for foundation_name in relevant_foundations:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type not in foundation_role_types:
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(foundation_name):
                continue
            # Foundation diagrams often mix titled and untitled name variants
            # ("Dr. Robert Briem" vs "Robert Briem"). Resolve through the shared
            # alias index so those roles are not dropped from deterministic UBO
            # classification just because the raw strings differ.
            person = resolve_entity_reference(
                normalized.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person",),
            )
            if not person or person.entity_type != "person":
                continue
            chain_parts = [person.name, foundation_name]
            if target_entity and foundation_name != target_entity.name:
                chain_parts.append(target_entity.name)
            chain_str = " -> ".join(chain_parts)
            foundation_chain_strings[person.name].append(chain_str)
            chains.append(
                {
                    "ubo_name": person.name,
                    "path": chain_parts,
                    "effective_ownership_percent": foundation_exposure.get(foundation_name),
                    "basis": "control_only",
                }
            )
            foundation_ubos.append(
                make_ubo_item(
                    person_name=person.name,
                    percent=None,
                    control_basis="foundation_control",
                    chains=[chain_str],
                    confidence="medium" if ambiguities else "high",
                )
            )

    control_ubos: list[dict[str, Any]] = []
    control_role_types = {"controls", "general_partner_of"}
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type not in control_role_types:
            continue
        person = entity_by_name.get(normalized.from_entity_name)
        if not person or person.entity_type != "person":
            continue
        if target_entity and canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
            continue
        chain_str = f"{person.name} -> {normalized.to_entity_name}"
        control_chain_strings[person.name].append(chain_str)
        chains.append(
            {
                "ubo_name": person.name,
                "path": [person.name, normalized.to_entity_name],
                "effective_ownership_percent": None,
                "basis": "control_only",
            }
        )
        control_ubos.append(
            make_ubo_item(
                person_name=person.name,
                percent=None,
                control_basis="other_control",
                chains=[chain_str],
                confidence="low" if ambiguities else "medium",
            )
        )

    if target_entity:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type not in control_role_types:
                continue
            controller_entity = entity_by_name.get(normalized.from_entity_name)
            if not controller_entity or controller_entity.entity_type != "company":
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
                continue
            for owner_rel in incoming_ownership.get(controller_entity.name, []):
                owner_person = entity_by_name.get(owner_rel.from_entity_name)
                if not owner_person or owner_person.entity_type != "person":
                    continue
                if owner_rel.ownership_percent is None or owner_rel.ownership_percent < 25:
                    continue
                chain_str = f"{owner_person.name} -> {controller_entity.name} -> {target_entity.name}"
                control_chain_strings[owner_person.name].append(chain_str)
                chains.append(
                    {
                        "ubo_name": owner_person.name,
                        "path": [owner_person.name, controller_entity.name, target_entity.name],
                        "effective_ownership_percent": owner_rel.ownership_percent,
                        "basis": "control_only",
                    }
                )
                control_ubos.append(
                    make_ubo_item(
                        person_name=owner_person.name,
                        percent=None,
                        control_basis="other_control",
                        chains=[chain_str],
                        confidence="low" if ambiguities else "medium",
                    )
                )

    seen_ubo_keys = {canonicalize_name(item["person_name"]) for item in ownership_ubos + foundation_ubos + control_ubos}
    fallback_ubos: list[dict[str, Any]] = []
    if not seen_ubo_keys and target_entity and not ambiguities:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type != "managing_director_of":
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
                continue
            person = resolve_entity_reference(
                normalized.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person",),
            )
            if not person or person.entity_type != "person":
                continue
            chains.append(
                {
                    "ubo_name": person.name,
                    "path": [person.name, target_entity.name],
                    "effective_ownership_percent": None,
                    "basis": "control_only",
                }
            )
            fallback_ubos.append(
                make_ubo_item(
                    person_name=person.name,
                    percent=None,
                    control_basis="senior_managing_official",
                    chains=[f"{person.name} -> {target_entity.name}"],
                    confidence="low",
                    is_fallback_ubo=True,
                )
            )

    all_ubo_items = ownership_ubos + foundation_ubos + control_ubos + fallback_ubos
    deduped_ubo_items: dict[str, dict[str, Any]] = {}
    for item in all_ubo_items:
        key = canonicalize_name(item["person_name"])
        if key not in deduped_ubo_items:
            deduped_ubo_items[key] = item
            continue
        current = deduped_ubo_items[key]
        current["chains"] = sorted(set(current["chains"] + item["chains"]))
        if current["total_effective_ownership_percent"] is None:
            current["total_effective_ownership_percent"] = item["total_effective_ownership_percent"]
        current["is_fallback_ubo"] = current["is_fallback_ubo"] and item["is_fallback_ubo"]
        current["control_basis"] = sorted(set(current["control_basis"] + item["control_basis"]))
        if confidence_rank(item["confidence"]) > confidence_rank(current["confidence"]):
            current["confidence"] = item["confidence"]

    notes: list[str] = []
    if share_capital is None:
        notes.append("Stammkapital konnte nicht sicher erkannt werden; Prozentwerte bleiben teilweise null.")
    elif capital_evidence:
        notes.append(f"Stammkapital erkannt: {capital_evidence}")
    if foundation_ubos:
        notes.append("Foundation-related UBOs classified under WiEReG foundation control rules.")
    if fallback_ubos:
        notes.append(
            "Senior managing official fallback applied because no ownership or control UBO could be established."
        )

    unresolved = add_fn_ambiguity_notes(entities, ambiguities)
    return UBOAnalysis.model_validate(
        {
            "target_entity": target_entity.name if target_entity else None,
            "methodology_version": "python-ubo-engine-v2",
            "ubo_list": list(deduped_ubo_items.values()),
            "ownership_ubos": ownership_ubos,
            "foundation_ubos": foundation_ubos,
            "control_ubos": control_ubos,
            "fallback_ubos": fallback_ubos,
            "chains": chains,
            "notes": sorted(set(note for note in notes if note)),
            "unresolved_ambiguities": unresolved,
        }
    )
