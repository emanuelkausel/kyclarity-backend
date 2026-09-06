"""Deterministic UBO derivation helpers.

This module keeps legal classification logic out of the transport layer. The
LLM only extracts candidate facts; Python remains the truth-maintainer for UBO
chains, fallback handling, and audit notes.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

from domain.deduplication import normalize_relationship
from domain.normalization import canonicalize_name, company_core_name
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference
from domain.target_resolution import resolve_target_entity
from schemas import Entity, Relationship, UBOAnalysis


CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}
HISTORICAL_RELATIONSHIP_PATTERN = re.compile(
    r"\b(?:histor(?:ical|ic|isch)|former|previous|deleted|removed|ceased|terminated|"
    r"no\s+longer|ehemalig(?:e[rsnm]?)?|fr[uü]her(?:e[rsnm]?)?|gel[oö]scht|geloescht|"
    r"ausgeschieden|beendet|aufgehoben)\b",
    re.I,
)
OWNERSHIP_COMPLETENESS_AMBIGUITIES = frozenset(
    {
        "ownership:direct_layer_incomplete",
        "ownership:ultimate_chain_incomplete",
        "ownership:upstream_corporate_chain_unresolved",
    }
)


def _weakest_confidence(*values: str | None) -> str:
    """Return the weakest available fact confidence, defaulting safely low."""

    normalized = [value for value in values if value in CONFIDENCE_ORDER]
    return min(normalized, key=lambda value: CONFIDENCE_ORDER[value]) if normalized else "low"


def _is_explicitly_historical_relationship(relationship: Relationship) -> bool:
    """Recognize an edge that its own evidence explicitly marks as non-current."""

    evidence_parts = [relationship.evidence_text or ""]
    evidence_parts.extend(
        reference.evidence_text or ""
        for reference in relationship.evidence_references
    )
    return any(HISTORICAL_RELATIONSHIP_PATTERN.search(value) for value in evidence_parts if value)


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
    historical: bool = False,
    not_applicable: bool = False,
) -> Any:
    """Derive UBOs and ownership-chain completeness deterministically.

    ``historical`` and ``not_applicable`` are optional so existing callers keep
    their positional contract while document-aware callers can prevent a
    historical or inapplicable source from becoming a current UBO conclusion.
    """

    eligible_entities = [
        entity
        for entity in entities
        if entity.entity_type in {"company", "foundation", "trust"}
    ]
    if not eligible_entities or not_applicable:
        target_entity = resolve_target_entity(entities, relationships) if eligible_entities else None
        terminal_ambiguities = sorted(set(ambiguities))
        not_applicable_notes = (
            [
                "Partner liability amounts describe legal liability, not economic ownership; "
                "no ownership percentage was inferred."
            ]
            if not_applicable
            else []
        )
        return UBOAnalysis.model_validate(
            {
                "target_entity": target_entity.name if target_entity else None,
                "methodology_version": "python-ubo-engine-v2",
                "ubo_list": [],
                "ownership_ubos": [],
                "foundation_ubos": [],
                "control_ubos": [],
                "fallback_ubos": [],
                "fallback_candidates": [],
                "direct_ownership_layer_complete": False,
                "ultimate_ownership_chain_complete": False,
                "resolved_direct_ownership_percent": 0.0,
                "resolved_ultimate_ownership_percent": 0.0,
                "unresolved_upstream_entities": [],
                "ubo_resolution_status": (
                    "not_applicable" if not_applicable else "unresolved"
                ),
                "chains": [],
                "notes": not_applicable_notes,
                "unresolved_ambiguities": terminal_ambiguities,
            }
        )

    alias_index = build_entity_alias_index(entities)
    input_ambiguities = list(ambiguities)
    analysis_ambiguities = list(ambiguities)

    def has_fact_safety_ambiguities() -> bool:
        """Separate fact reliability from graph-completeness reporting."""

        return any(
            ambiguity not in OWNERSHIP_COMPLETENESS_AMBIGUITIES
            for ambiguity in analysis_ambiguities
        )
    normalized_relationships = [normalize_relationship(relationship) for relationship in relationships]
    historical_general_partner_relationships = [
        relationship
        for relationship in normalized_relationships
        if relationship.relationship_type == "general_partner_of"
        and _is_explicitly_historical_relationship(relationship)
    ]
    if historical_general_partner_relationships:
        # Deleted role rows remain useful audit facts in the public graph, but
        # they cannot establish present control or trigger a management fallback.
        analysis_ambiguities.append("control:historical_general_partner_edge_excluded")
    active_relationships = [
        relationship
        for relationship in normalized_relationships
        if relationship not in historical_general_partner_relationships
    ]
    ownership_relationships = [
        relationship
        for relationship in active_relationships
        if relationship.relationship_type == "owns" and relationship.ownership_percent is not None
    ]
    unknown_incoming_ownership: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in active_relationships:
        if relationship.relationship_type == "owns" and relationship.ownership_percent is None:
            unknown_incoming_ownership[canonicalize_name(relationship.to_entity_name)].append(relationship)

    # Some extractors emit both an effective indirect summary and every legal
    # link that proves it. The summary is useful when it is the only available
    # fact, but traversing it alongside the explicit chain counts the same
    # interest twice.
    explicit_outgoing: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in ownership_relationships:
        if relationship.ownership_basis != "indirect":
            explicit_outgoing[canonicalize_name(relationship.from_entity_name)].append(relationship)

    def explicit_multi_hop_exposures(summary: Relationship) -> list[float]:
        """Return effective percentages for every simple explicit summary path."""

        source_key = canonicalize_name(summary.from_entity_name)
        target_key = canonicalize_name(summary.to_entity_name)

        def walk(
            node_key: str,
            effective_percent: float,
            depth: int,
            visited: set[str],
        ) -> list[float]:
            if node_key in visited:
                return []
            visited = visited | {node_key}
            exposures: list[float] = []
            for edge in explicit_outgoing.get(node_key, []):
                next_key = canonicalize_name(edge.to_entity_name)
                next_depth = depth + 1
                next_percent = (effective_percent * float(edge.ownership_percent)) / 100
                if next_key == target_key:
                    # A direct edge is a separate legal interest, not the chain
                    # summarized by an ``indirect`` edge.
                    if next_depth >= 2:
                        exposures.append(next_percent)
                    continue
                exposures.extend(walk(next_key, next_percent, next_depth, visited))
            return exposures

        return walk(source_key, 100.0, 0, set())

    traversable_ownership: list[Relationship] = []
    conflicting_summary_source_keys: set[str] = set()
    for relationship in ownership_relationships:
        if relationship.ownership_basis != "indirect":
            traversable_ownership.append(relationship)
            continue

        explicit_exposures = explicit_multi_hop_exposures(relationship)
        if not explicit_exposures:
            traversable_ownership.append(relationship)
            continue

        # A matching summary is redundant and must not be traversed alongside
        # its legal chain. A conflicting summary makes that entire source
        # exposure unsafe: retain neither numeric interpretation in the UBO
        # conclusion and surface a deterministic ambiguity instead.
        explicit_total = sum(explicit_exposures)
        if abs(explicit_total - float(relationship.ownership_percent)) > 0.05:
            summary_source_key = canonicalize_name(relationship.from_entity_name)
            conflicting_summary_source_keys.add(summary_source_key)
            summary_source = resolve_entity_reference(
                relationship.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if summary_source is not None:
                conflicting_summary_source_keys.add(canonicalize_name(summary_source.name))
            analysis_ambiguities.append(
                "ownership:indirect_summary_explicit_chain_conflict"
            )

    incoming_ownership: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in traversable_ownership:
        incoming_ownership[canonicalize_name(relationship.to_entity_name)].append(relationship)

    # Historical role evidence can still identify which partnership a filing
    # describes and prevents its former corporate GP from looking like the
    # terminal operating target. It is excluded only from current-control
    # reasoning below.
    target_entity = resolve_target_entity(entities, normalized_relationships)
    # A wholly owned corporate general partner can otherwise look like the
    # ownership target. The partnership role destination is stronger structural
    # evidence about the entity whose control is being analysed.
    partnership_relationships = [
        relationship
        for relationship in active_relationships
        if relationship.relationship_type == "general_partner_of"
    ]
    resolved_partnership_pairs = [
        (
            relationship,
            resolve_entity_reference(
                relationship.to_entity_name,
                alias_index=alias_index,
                preferred_types=("company",),
            ),
        )
        for relationship in partnership_relationships
    ]
    resolved_partnership_targets = [
        candidate
        for _relationship, candidate in resolved_partnership_pairs
        if candidate is not None
    ]
    if len({candidate.name for candidate in resolved_partnership_targets}) == 1:
        partnership_target = resolved_partnership_targets[0]
        partnership_target_key = canonicalize_name(partnership_target.name)
        resolved_target_key = canonicalize_name(target_entity.name) if target_entity is not None else None
        if target_entity is None or resolved_target_key == partnership_target_key:
            target_entity = partnership_target

    def percentage_layer_is_complete(total: float) -> bool:
        """Accept only a narrow rounding tolerance around a complete 100%."""

        return 99.5 <= total <= 100.5

    unresolved_upstream_by_key: dict[str, str] = {}

    def mark_unresolved_upstream(entity_name: str) -> None:
        """Keep one stable display name for each unresolved corporate owner."""

        key = canonicalize_name(entity_name)
        if key:
            unresolved_upstream_by_key.setdefault(key, entity_name)

    resolved_direct_ownership_percent = 0.0
    direct_ownership_overallocated = False
    direct_ownership_layer_complete = False
    target_has_ownership_evidence = False
    direct_corporate_owners: list[Entity] = []
    target_key = canonicalize_name(target_entity.name) if target_entity else ""
    if target_entity and target_entity.entity_type == "company":
        target_numeric_edges = incoming_ownership.get(target_key, [])
        target_unknown_edges = unknown_incoming_ownership.get(target_key, [])
        target_has_ownership_evidence = bool(target_numeric_edges or target_unknown_edges)
        direct_layer_unsafe = bool(target_unknown_edges)

        for relationship in target_unknown_edges:
            owner = resolve_entity_reference(
                relationship.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if owner is not None and owner.entity_type == "company":
                mark_unresolved_upstream(owner.name)

        for relationship in target_numeric_edges:
            # An extracted effective-indirect summary can help resolve an
            # ultimate owner but does not prove the target's direct layer.
            if relationship.ownership_basis == "indirect":
                direct_layer_unsafe = True
                continue
            owner = resolve_entity_reference(
                relationship.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if owner is None:
                direct_layer_unsafe = True
                continue
            if canonicalize_name(owner.name) in conflicting_summary_source_keys:
                direct_layer_unsafe = True
                if owner.entity_type == "company":
                    mark_unresolved_upstream(owner.name)
                continue
            resolved_direct_ownership_percent += float(relationship.ownership_percent)
            if owner.entity_type == "company":
                direct_corporate_owners.append(owner)

        resolved_direct_ownership_percent = round(resolved_direct_ownership_percent, 4)
        direct_ownership_overallocated = resolved_direct_ownership_percent > 100.5
        if direct_ownership_overallocated:
            # Conflicting current ownership assertions remain available in the
            # graph, but their impossible aggregate is not a resolved fact.
            analysis_ambiguities.append("ownership:direct_layer_exceeds_100")
            direct_layer_unsafe = True
            resolved_direct_ownership_percent = 0.0
        direct_ownership_layer_complete = (
            target_has_ownership_evidence
            and not direct_layer_unsafe
            and percentage_layer_is_complete(resolved_direct_ownership_percent)
        )
        if not direct_ownership_layer_complete:
            analysis_ambiguities.append("ownership:direct_layer_incomplete")

    overallocated_corporate_layer_keys: set[str] = set()

    def inspect_corporate_upstream(company: Entity, active: set[str]) -> None:
        """Mark corporate branches whose natural-person ownership is incomplete."""

        company_key = canonicalize_name(company.name)
        if company_key in active:
            mark_unresolved_upstream(company.name)
            return

        active = active | {company_key}
        numeric_edges = incoming_ownership.get(company_key, [])
        unknown_edges = unknown_incoming_ownership.get(company_key, [])
        safe_direct_edges: list[tuple[Relationship, Entity]] = []
        branch_unsafe = bool(unknown_edges)

        for relationship in numeric_edges:
            owner = resolve_entity_reference(
                relationship.from_entity_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if owner is None:
                branch_unsafe = True
                continue
            if canonicalize_name(owner.name) in conflicting_summary_source_keys:
                branch_unsafe = True
                continue
            if relationship.ownership_basis == "indirect":
                # A collapsed summary does not expose every legal link in the
                # ultimate chain, even if its effective percentage is useful.
                branch_unsafe = True
            else:
                safe_direct_edges.append((relationship, owner))
            if owner.entity_type == "company":
                inspect_corporate_upstream(owner, active)

        safe_direct_total = sum(
            float(relationship.ownership_percent)
            for relationship, _owner in safe_direct_edges
        )
        if safe_direct_total > 100.5:
            # Keep the contradictory source edges in the graph, but do not let
            # a small downstream stake dilute their impossible allocation below
            # the final aggregate guard.
            overallocated_corporate_layer_keys.add(company_key)
            analysis_ambiguities.append("ownership:corporate_layer_exceeds_100")
            branch_unsafe = True
        if (
            branch_unsafe
            or not safe_direct_edges
            or not percentage_layer_is_complete(safe_direct_total)
        ):
            mark_unresolved_upstream(company.name)

    for direct_corporate_owner in direct_corporate_owners:
        inspect_corporate_upstream(direct_corporate_owner, set())

    if unresolved_upstream_by_key:
        analysis_ambiguities.append("ownership:upstream_corporate_chain_unresolved")

    chains: list[dict[str, Any]] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    ownership_chain_bases: defaultdict[str, list[str]] = defaultdict(list)
    ownership_chain_confidences: defaultdict[str, list[str]] = defaultdict(list)
    foundation_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    control_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    foundation_path_exposures: defaultdict[str, dict[tuple[str, ...], float]] = defaultdict(dict)
    foundation_names: dict[str, str] = {}
    ambiguous_foundation_keys: set[str] = set()

    def walk_ownership(
        target_name: str,
        current_percent: float | None,
        path: list[str],
        visited: set[str],
        path_confidence: str | None = None,
    ) -> None:
        target_key = canonicalize_name(target_name)
        if target_key in visited:
            return
        if target_key in overallocated_corporate_layer_keys:
            # This branch failed its own ownership-layer invariant. Publishing
            # derived people or paths from it would select contradictory facts.
            return
        visited = visited | {target_key}
        for relationship in incoming_ownership.get(target_key, []):
            owner_name = relationship.from_entity_name
            owner_entity = resolve_entity_reference(
                owner_name,
                alias_index=alias_index,
                preferred_types=("person", "company", "foundation", "trust"),
            )
            if not owner_entity:
                continue
            if canonicalize_name(owner_entity.name) in conflicting_summary_source_keys:
                # The explicit path and its extracted effective summary disagree.
                # Continuing through this source would publish one arbitrary
                # numeric interpretation as if the conflict did not exist.
                continue
            edge_confidence = _weakest_confidence(
                path_confidence or "high",
                relationship.confidence,
                owner_entity.confidence,
            )
            effective_percent = (
                relationship.ownership_percent
                if current_percent is None
                else round((current_percent * relationship.ownership_percent) / 100, 4)
            )
            next_path = [owner_name, *path]
            if owner_entity.entity_type == "person":
                person_name = owner_entity.name
                next_path = [person_name, *path]
                basis = (
                    "direct"
                    if len(next_path) == 2
                    and relationship.ownership_basis != "indirect"
                    else "indirect"
                )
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
                ownership_chain_bases[person_name].append(basis)
                ownership_chain_confidences[person_name].append(edge_confidence)
            else:
                if owner_entity.entity_type in {"foundation", "trust"}:
                    foundation_key = canonicalize_name(owner_entity.name)
                    foundation_names[foundation_key] = owner_entity.name
                    path_key = tuple(canonicalize_name(part) for part in next_path)
                    previous_exposure = foundation_path_exposures[foundation_key].get(path_key)
                    if previous_exposure is None:
                        foundation_path_exposures[foundation_key][path_key] = effective_percent
                    elif abs(previous_exposure - effective_percent) > 0.05:
                        # Two values for the same legal path are contradictory,
                        # unlike distinct paths whose exposures can be summed.
                        ambiguous_foundation_keys.add(foundation_key)
                        analysis_ambiguities.append(
                            "foundation:conflicting_duplicate_path_exposure"
                        )
                walk_ownership(
                    owner_entity.name,
                    effective_percent,
                    next_path,
                    visited,
                    edge_confidence,
                )

    def target_has_reachable_ownership_cycle(target_name: str) -> bool:
        completed: set[str] = set()
        active: set[str] = set()

        def walk(target_key: str) -> bool:
            if target_key in active:
                return True
            if target_key in completed:
                return False
            active.add(target_key)
            for relationship in incoming_ownership.get(target_key, []):
                owner_entity = resolve_entity_reference(
                    relationship.from_entity_name,
                    alias_index=alias_index,
                    preferred_types=("person", "company", "foundation", "trust"),
                )
                if owner_entity is None or owner_entity.entity_type == "person":
                    continue
                if walk(canonicalize_name(owner_entity.name)):
                    return True
            active.remove(target_key)
            completed.add(target_key)
            return False

        return walk(canonicalize_name(target_name))

    ownership_cycle_detected = bool(
        target_entity and target_has_reachable_ownership_cycle(target_entity.name)
    )
    if ownership_cycle_detected:
        analysis_ambiguities.append("ownership:reachable_cycle_numeric_analysis_suppressed")
    elif target_entity:
        walk_ownership(target_entity.name, None, [target_entity.name], set())

    foundation_exposure: dict[str, float] = {}
    for foundation_key, path_exposures in foundation_path_exposures.items():
        total_exposure = round(sum(path_exposures.values()), 4)
        if total_exposure > 100.0001:
            ambiguous_foundation_keys.add(foundation_key)
            analysis_ambiguities.append("foundation:path_exposure_exceeds_100")
            continue
        if foundation_key in ambiguous_foundation_keys:
            continue
        foundation_exposure[foundation_names[foundation_key]] = total_exposure

    resolved_ultimate_ownership_percent = round(sum(ownership_totals.values()), 4)
    ultimate_ownership_overallocated = resolved_ultimate_ownership_percent > 100.5
    if ultimate_ownership_overallocated:
        analysis_ambiguities.append("ownership:ultimate_chain_exceeds_100")
    if direct_ownership_overallocated or ultimate_ownership_overallocated:
        # An impossible allocation cannot support a current numeric UBO
        # conclusion. Preserve the source relationships in the graph and
        # abstain in the derived analysis instead of clamping or choosing one.
        resolved_ultimate_ownership_percent = 0.0
        ownership_totals.clear()
        ownership_chain_strings.clear()
        ownership_chain_bases.clear()
        ownership_chain_confidences.clear()
        chains.clear()
    ultimate_ownership_chain_complete = bool(
        target_entity
        and target_entity.entity_type == "company"
        and direct_ownership_layer_complete
        and not unresolved_upstream_by_key
        and not ownership_cycle_detected
        and not conflicting_summary_source_keys
        and percentage_layer_is_complete(resolved_ultimate_ownership_percent)
    )
    if (
        target_entity
        and target_entity.entity_type == "company"
        and not ultimate_ownership_chain_complete
    ):
        analysis_ambiguities.append("ownership:ultimate_chain_incomplete")

    ownership_ubos: list[dict[str, Any]] = []
    for person_name, total_percent in sorted(ownership_totals.items()):
        if total_percent < 25:
            continue
        basis = (
            "direct_ownership"
            if ownership_chain_bases[person_name]
            and all(chain_basis == "direct" for chain_basis in ownership_chain_bases[person_name])
            else "indirect_ownership"
        )
        fact_safety_ambiguities = has_fact_safety_ambiguities()
        policy_confidence = (
            "high"
            if share_capital is not None and not fact_safety_ambiguities
            else ("medium" if not fact_safety_ambiguities else "low")
        )
        confidence = _weakest_confidence(
            policy_confidence,
            *ownership_chain_confidences[person_name],
        )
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
    for foundation_name in sorted(relevant_foundations, key=canonicalize_name):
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
                    confidence=_weakest_confidence(
                        "medium" if has_fact_safety_ambiguities() else "high",
                        normalized.confidence,
                        person.confidence,
                    ),
                )
            )

    control_ubos: list[dict[str, Any]] = []
    control_role_types = {"controls", "general_partner_of"}
    active_control_relationships = [
        relationship
        for relationship in active_relationships
        if relationship.relationship_type in control_role_types
    ]
    for normalized in active_control_relationships:
        if normalized.relationship_type not in control_role_types:
            continue
        person = resolve_entity_reference(
            normalized.from_entity_name,
            alias_index=alias_index,
            preferred_types=("person",),
        )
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
                confidence=_weakest_confidence(
                    "low" if has_fact_safety_ambiguities() else "medium",
                    normalized.confidence,
                    person.confidence,
                ),
            )
        )

    def corporate_controller_paths(
        controller: Entity,
    ) -> tuple[dict[str, list[tuple[float, list[str], str]]], str | None]:
        """Resolve natural-person ownership through a corporate controller.

        Each recursion branch owns its visited set so independent legal paths
        aggregate, while a reachable cycle or unresolved percentage makes the
        complete corporate-control conclusion unsafe rather than selecting an
        arbitrary partial path.
        """

        person_paths: defaultdict[str, list[tuple[float, list[str], str]]] = defaultdict(list)
        seen_path_values: dict[tuple[str, ...], float] = {}
        unsafe_reason: str | None = None

        def walk(
            company: Entity,
            current_percent: float,
            path: list[str],
            active: set[str],
            path_confidence: str,
        ) -> None:
            nonlocal unsafe_reason
            company_key = canonicalize_name(company.name)
            if company_key in active:
                unsafe_reason = "control:corporate_general_partner_cycle"
                return
            active = active | {company_key}
            if unknown_incoming_ownership.get(company_key):
                unsafe_reason = unsafe_reason or "control:corporate_general_partner_percentage_unknown"
            # Reuse the summary-aware ownership graph so an extracted indirect
            # summary is not traversed alongside the explicit legal chain.
            incoming = incoming_ownership.get(company_key, [])
            for owner_rel in incoming:
                owner_entity = resolve_entity_reference(
                    owner_rel.from_entity_name,
                    alias_index=alias_index,
                    preferred_types=("person", "company", "foundation", "trust"),
                )
                if owner_entity is None:
                    unsafe_reason = unsafe_reason or "control:corporate_general_partner_owner_unresolved"
                    continue
                if canonicalize_name(owner_entity.name) in conflicting_summary_source_keys:
                    unsafe_reason = unsafe_reason or "control:corporate_general_partner_ownership_conflict"
                    continue
                effective_percent = round(
                    current_percent * float(owner_rel.ownership_percent) / 100,
                    4,
                )
                next_path = [owner_entity.name, *path]
                next_confidence = _weakest_confidence(
                    path_confidence,
                    owner_rel.confidence,
                    owner_entity.confidence,
                )
                if owner_entity.entity_type == "person":
                    path_key = tuple(canonicalize_name(part) for part in next_path)
                    previous = seen_path_values.get(path_key)
                    if previous is not None and abs(previous - effective_percent) > 0.05:
                        unsafe_reason = unsafe_reason or "control:corporate_general_partner_path_conflict"
                        continue
                    if previous is None:
                        seen_path_values[path_key] = effective_percent
                        person_paths[owner_entity.name].append(
                            (effective_percent, next_path, next_confidence)
                        )
                    continue
                walk(
                    owner_entity,
                    effective_percent,
                    next_path,
                    active,
                    next_confidence,
                )

        walk(controller, 100.0, [controller.name], set(), controller.confidence)
        return dict(person_paths), unsafe_reason

    if target_entity:
        for normalized in active_control_relationships:
            controller_entity = resolve_entity_reference(
                normalized.from_entity_name,
                alias_index=alias_index,
                preferred_types=("company",),
            )
            if not controller_entity or controller_entity.entity_type != "company":
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
                continue
            person_paths, unsafe_reason = corporate_controller_paths(controller_entity)
            if unsafe_reason:
                analysis_ambiguities.append(unsafe_reason)
                continue
            for person_name, paths in person_paths.items():
                total_percent = round(sum(item[0] for item in paths), 4)
                if total_percent > 100.0001:
                    analysis_ambiguities.append(
                        "control:corporate_general_partner_exposure_exceeds_100"
                    )
                    continue
                if total_percent < 25:
                    continue
                chain_strings: list[str] = []
                path_confidences: list[str] = []
                for effective_percent, path, path_confidence in paths:
                    full_path = [*path, target_entity.name]
                    chain_str = " -> ".join(full_path)
                    chain_strings.append(chain_str)
                    path_confidences.append(path_confidence)
                    control_chain_strings[person_name].append(chain_str)
                    chains.append(
                        {
                            "ubo_name": person_name,
                            "path": full_path,
                            "effective_ownership_percent": effective_percent,
                            "basis": "control_only",
                        }
                    )
                control_ubos.append(
                    make_ubo_item(
                        person_name=person_name,
                        percent=None,
                        control_basis="other_control",
                        chains=chain_strings,
                        confidence=_weakest_confidence(
                            "low" if has_fact_safety_ambiguities() else "medium",
                            normalized.confidence,
                            controller_entity.confidence,
                            *path_confidences,
                        ),
                    )
                )

    seen_ubo_keys = {
        canonicalize_name(item["person_name"])
        for item in ownership_ubos + foundation_ubos + control_ubos
    }
    fallback_candidates_by_key: dict[str, dict[str, Any]] = {}
    candidate_blockers = [
        ambiguity
        for ambiguity in analysis_ambiguities
        if ambiguity not in OWNERSHIP_COMPLETENESS_AMBIGUITIES
    ]
    if not seen_ubo_keys and target_entity and not input_ambiguities and not candidate_blockers:
        for normalized in active_relationships:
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
            candidate = make_ubo_item(
                person_name=person.name,
                percent=None,
                control_basis="senior_managing_official",
                chains=[f"{person.name} -> {target_entity.name}"],
                confidence="low",
                # The list location conveys candidate status. Marking this as
                # an actual fallback UBO would let legacy consumers finalize a
                # person whose legal fallback decision has not been made.
                is_fallback_ubo=False,
            )
            fallback_candidates_by_key.setdefault(
                canonicalize_name(person.name),
                candidate,
            )

    fallback_candidates = list(fallback_candidates_by_key.values())
    # Kept as an empty compatibility field: a senior managing official is a
    # review candidate until a separate legal decision finalizes the fallback.
    fallback_ubos: list[dict[str, Any]] = []
    all_ubo_items = ownership_ubos + foundation_ubos + control_ubos
    deduped_ubo_items: dict[str, dict[str, Any]] = {}
    for item in all_ubo_items:
        key = canonicalize_name(item["person_name"])
        if key not in deduped_ubo_items:
            # The categorized lists are part of the public result as well.
            # Aggregate into an independent object so adding another basis to
            # ``ubo_list`` cannot retroactively alter an ownership/control item.
            deduped_ubo_items[key] = {
                **item,
                "chains": list(item.get("chains") or []),
                "control_basis": list(item.get("control_basis") or []),
            }
            continue
        current = deduped_ubo_items[key]
        current["chains"] = sorted(set(current["chains"] + item["chains"]))
        if current["total_effective_ownership_percent"] is None:
            current["total_effective_ownership_percent"] = item["total_effective_ownership_percent"]
        current["is_fallback_ubo"] = current["is_fallback_ubo"] and item["is_fallback_ubo"]
        current["control_basis"] = sorted(set(current["control_basis"] + item["control_basis"]))
        # One person can qualify through several independent bases. The merged
        # item still exposes any ownership percentage, so a stronger control
        # assertion must not make that weaker numeric fact look more reliable.
        current["confidence"] = _weakest_confidence(
            current.get("confidence"),
            item.get("confidence"),
        )

    notes: list[str] = []
    if share_capital is None:
        notes.append("Stammkapital konnte nicht sicher erkannt werden; Prozentwerte bleiben teilweise null.")
    elif capital_evidence:
        # The supporting excerpt is exposed only through response fields that
        # honor the evidence-disclosure policy; notes must not bypass it.
        notes.append("Stammkapital erkannt.")
    if foundation_ubos:
        notes.append("Foundation-related UBOs classified under WiEReG foundation control rules.")
    if fallback_candidates:
        notes.append(
            "Senior managing official fallback candidate identified; no ownership or control UBO was finalized."
        )

    unresolved = add_fn_ambiguity_notes(entities, analysis_ambiguities)

    substantive_ubos = bool(ownership_ubos or foundation_ubos or control_ubos)
    resolution_blockers = [
        ambiguity
        for ambiguity in unresolved
        if ambiguity not in OWNERSHIP_COMPLETENESS_AMBIGUITIES
    ]
    if historical:
        ubo_resolution_status = "historical_only"
    elif substantive_ubos:
        ownership_conclusion_complete = (
            ultimate_ownership_chain_complete
            if target_has_ownership_evidence
            else True
        )
        ubo_resolution_status = (
            "determined"
            if ownership_conclusion_complete and not resolution_blockers
            else "partial"
        )
    elif fallback_candidates:
        ubo_resolution_status = "fallback_candidate"
    else:
        ubo_resolution_status = "unresolved"

    def ubo_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        return (
            canonicalize_name(item.get("person_name") or ""),
            item.get("total_effective_ownership_percent") is None,
            item.get("total_effective_ownership_percent") or 0,
            tuple(item.get("control_basis") or []),
        )

    ordered_chains = sorted(
        chains,
        key=lambda chain: (
            canonicalize_name(chain.get("ubo_name") or ""),
            tuple(canonicalize_name(part) for part in (chain.get("path") or [])),
            chain.get("basis") or "",
            chain.get("effective_ownership_percent") is None,
            chain.get("effective_ownership_percent") or 0,
        ),
    )
    return UBOAnalysis.model_validate(
        {
            "target_entity": target_entity.name if target_entity else None,
            "methodology_version": "python-ubo-engine-v2",
            "ubo_list": sorted(deduped_ubo_items.values(), key=ubo_sort_key),
            "ownership_ubos": sorted(ownership_ubos, key=ubo_sort_key),
            "foundation_ubos": sorted(foundation_ubos, key=ubo_sort_key),
            "control_ubos": sorted(control_ubos, key=ubo_sort_key),
            "fallback_ubos": sorted(fallback_ubos, key=ubo_sort_key),
            "fallback_candidates": sorted(fallback_candidates, key=ubo_sort_key),
            "direct_ownership_layer_complete": direct_ownership_layer_complete,
            "ultimate_ownership_chain_complete": ultimate_ownership_chain_complete,
            "resolved_direct_ownership_percent": resolved_direct_ownership_percent,
            "resolved_ultimate_ownership_percent": resolved_ultimate_ownership_percent,
            "unresolved_upstream_entities": sorted(
                unresolved_upstream_by_key.values(),
                key=canonicalize_name,
            ),
            "ubo_resolution_status": ubo_resolution_status,
            "chains": ordered_chains,
            "notes": sorted(set(note for note in notes if note)),
            "unresolved_ambiguities": unresolved,
        }
    )
