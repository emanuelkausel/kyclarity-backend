"""Deterministic ownership and relationship graph normalization helpers.

This module keeps relationship filtering, endpoint repair, ownership
normalization, and consistency validation together so the backend entrypoint
does not need to hold graph-maintenance details inline.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections import defaultdict
from typing import Any

from config.jurisdictions import strip_person_titles
from domain.deduplication import choose_preferred_value, deduplicate_relationships, normalize_relationship
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    confidence_rank,
    normalize_relationship_endpoint_name,
    normalize_whitespace,
    transliterate_text,
)
from domain.relationship_patterns import (
    PARTNERSHIP_GENERAL_PARTNER_PATTERN,
    PARTNERSHIP_LEGAL_FORM_PATTERN,
    PARTNERSHIP_LIMITED_PARTNER_PATTERN,
    partnership_role_from_evidence,
)
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference
from domain.target_resolution import resolve_company_entity, resolve_shareholder_target_entity, resolve_target_entity
from parsers import share_capital as share_capital_parser
from schemas import Entity, Relationship
from services.parser_service import (
    extract_ownership_row_hints,
    has_register_ownership_markers,
    looks_like_shareholder_name_line,
    normalize_ownership_percent,
    strip_person_birth_details,
    strip_registry_enumerator,
)


def _supports_partnership_roles(target_entity: Entity | None, target_name: str, evidence_text: str | None) -> bool:
    if target_entity and target_entity.entity_type == "company":
        target_context = " ".join(
            part for part in [target_entity.name, target_entity.canonical_name, target_entity.evidence_text or ""] if part
        )
    else:
        target_context = target_name
    combined = normalize_whitespace(target_context)
    return bool(PARTNERSHIP_LEGAL_FORM_PATTERN.search(transliterate_text(combined)))


def _is_plausible_partnership_role_source(source_entity: Entity | None, source_name: str, evidence_text: str | None) -> bool:
    if source_entity is not None and source_entity.entity_type in {"person", "company"}:
        return True
    if not share_capital_parser.is_valid_shareholder_candidate(source_name, evidence_text):
        return False
    compact = normalize_whitespace(source_name)
    if len(compact) > 120:
        return False
    if re.search(r"\b\d{2,}[%/|]\b", compact):
        return False
    return True


def filter_irrelevant_relationships(relationships: list[Relationship], entities: list[Entity]) -> list[Relationship]:
    """Remove noisy or low-value edges before percentage derivation and UBO reasoning."""

    entity_lookup = {entity.name: entity for entity in entities}
    filtered: list[Relationship] = []
    for relationship in relationships:
        target_entity = entity_lookup.get(relationship.to_entity_name)
        source_entity = entity_lookup.get(relationship.from_entity_name)
        evidence = (relationship.evidence_text or "").lower()
        if relationship.relationship_type == "mentioned_in":
            continue
        if target_entity and target_entity.entity_type == "government_body":
            continue
        if source_entity and source_entity.entity_type == "government_body":
            continue
        if relationship.relationship_type == "shareholder_of":
            if not share_capital_parser.is_valid_shareholder_candidate(relationship.from_entity_name, relationship.evidence_text):
                continue
            if relationship.ownership_percent is None and not share_capital_parser.has_ownership_context(relationship.evidence_text):
                continue
        payload = relationship.model_dump()
        partnership_role = partnership_role_from_evidence(relationship.evidence_text)
        if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
            payload["relationship_type"] = partnership_role
            payload["ownership_percent"] = None
        if relationship.relationship_type == "director_of" and re.search(r"geschäftsführer|geschaeftsfuehrer|managing director|g[ée]rant", evidence, re.I):
            payload["relationship_type"] = "managing_director_of"
        if relationship.relationship_type in {"director_of", "other_role"} and re.search(r"kommanditist|limited partner", evidence, re.I):
            payload["relationship_type"] = "limited_partner_of"
        if relationship.relationship_type in {"director_of", "other_role", "controls"} and re.search(r"komplement[aä]r|general partner", evidence, re.I):
            payload["relationship_type"] = "general_partner_of"
        if relationship.relationship_type == "director_of" and re.search(r"stiftungsvorstand|foundation board", evidence, re.I):
            payload["relationship_type"] = "foundation_board_member_of"
        if relationship.relationship_type == "director_of" and re.search(r"aufsichtsrat|supervisory board", evidence, re.I):
            payload["relationship_type"] = "supervisory_board_member_of"
        if relationship.relationship_type in {"beneficiary_of", "other_role"} and re.search(r"begünstig|beneficiar", evidence, re.I):
            payload["relationship_type"] = "beneficiary_of_foundation"
        if relationship.relationship_type in {"settlor_of", "other_role"} and re.search(r"stifter|founder", evidence, re.I):
            payload["relationship_type"] = "founder_of_foundation"
        if re.search(r"\bverschmelz", evidence, re.I):
            payload["relationship_type"] = "merged_with"
        if re.search(r"\buebertragende gesellschaft\b|\bübertragende gesellschaft\b", evidence, re.I):
            payload["relationship_type"] = "absorbed_entity_of"
        normalized_type = payload["relationship_type"]
        if normalized_type in {"general_partner_of", "limited_partner_of"}:
            if not _supports_partnership_roles(target_entity, relationship.to_entity_name, relationship.evidence_text):
                continue
            if not _is_plausible_partnership_role_source(source_entity, relationship.from_entity_name, relationship.evidence_text):
                continue
        filtered.append(Relationship.model_validate(payload))
    return filtered


def contribution_lookup_key(name: str | None) -> str:
    return canonicalize_name(strip_person_birth_details(strip_person_titles(name or "")))


def compute_share_percentages(
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> dict[str, float]:
    decisions = share_capital_parser.compute_share_percentage_decisions(share_capital, contributions)
    percentages: dict[str, float] = {}
    for contribution in contributions:
        key = contribution_lookup_key(contribution.get("name"))
        raw_key = canonicalize_name(contribution.get("name") or "")
        decision = decisions.get(raw_key)
        if key and decision is not None:
            percentages[key] = share_capital_parser.decimal_to_float(decision.percent)
    return percentages


def target_structure_kind(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list,
) -> str:
    """Classify the document subject so ownership derivation respects legal form."""

    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    candidate_texts = [segment.text for segment in segments]
    if target is not None:
        candidate_texts.extend([target.name, target.canonical_name, target.evidence_text or ""])
    full_text = normalize_whitespace(" ".join(text for text in candidate_texts if text))
    return "partnership" if PARTNERSHIP_LEGAL_FORM_PATTERN.search(full_text) else "capital_company"


def _extract_registry_role_name(line: str) -> str | None:
    compact = normalize_whitespace(line)
    if not compact:
        return None
    match = re.match(r"^(?:\d+\s+)?([A-Z])\s+(.+)$", compact)
    candidate = normalize_whitespace(match.group(2)) if match else compact
    candidate = strip_registry_enumerator(candidate, allow_alpha_marker=False)
    candidate = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*[\d.,' ]+\b.*$", "", candidate, flags=re.I).strip(" ,;:-")
    if not candidate:
        return None
    if re.match(r"^(vertritt|eingetragen|antrag|seite|geschaeftsfall|geschäftsfall)\b", candidate, re.I):
        return None
    if candidate.startswith(".") or re.fullmatch(r"[.\-_\s]+", candidate):
        return None
    if "..." in candidate or re.search(r"\.{3,}", compact):
        return None
    if re.fullmatch(r"\d+(?:[.,]\d+)?", candidate):
        return None
    if re.search(r"\b(?:eur|usd|chf|gbp)\b", compact, re.I) and not looks_like_shareholder_name_line(candidate):
        return None
    return candidate


def extract_partnership_role_relationships(
    segments: list,
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Recover KG/OG partner roles directly from register sections."""

    if target_structure_kind(entities, relationships, segments) != "partnership":
        return [], []

    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    if target is None or target.entity_type != "company":
        return [], []

    alias_index = build_entity_alias_index(entities)
    recovered: list[Relationship] = []
    notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    header_role: str | None = None
    pending_lines: list[str] = []

    def flush_role_block() -> None:
        nonlocal pending_lines
        if not header_role or not pending_lines:
            pending_lines = []
            return
        name_line = pending_lines[0]
        matched_entity = resolve_entity_reference(
            name_line,
            alias_index=alias_index,
            preferred_types=("person", "company"),
        )
        source_name = matched_entity.name if matched_entity is not None else name_line
        evidence_text = "\n".join(pending_lines)
        key = (canonicalize_name(source_name), canonicalize_name(target.name), header_role)
        if key not in seen:
            recovered.append(
                Relationship.model_validate(
                    {
                        "relationship_id": f"rel-{uuid.uuid4()}",
                        "from_entity_name": source_name,
                        "to_entity_name": target.name,
                        "relationship_type": header_role,
                        "ownership_percent": None,
                        "ownership_basis": "unknown",
                        "source_file": None,
                        "page": None,
                        "evidence_text": evidence_text,
                        "confidence": "high",
                    }
                )
            )
            seen.add(key)
        pending_lines = []

    for segment in segments:
        header_role = None
        pending_lines = []
        for raw_line in segment.text.splitlines():
            compact = normalize_whitespace(raw_line)
            transliterated = transliterate_text(compact)
            if not compact:
                continue
            if re.search(r"vollzugsübersicht|vollzugsuebersicht|personen|information der|business register", compact, re.I):
                flush_role_block()
                header_role = None
                continue
            if PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(compact) or PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(transliterated):
                flush_role_block()
                header_role = "general_partner_of"
                continue
            if PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(compact) or PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(transliterated):
                flush_role_block()
                header_role = "limited_partner_of"
                continue
            if header_role is None:
                continue
            extracted_name = _extract_registry_role_name(compact)
            if extracted_name:
                flush_role_block()
                pending_lines = [extracted_name]
                continue
            if pending_lines and (
                re.search(r"\b(?:eur|usd|chf|gbp|pln|czk|huf)\b|[€$£]", compact, re.I)
                or re.search(r"\bvertritt\b", compact, re.I)
            ):
                pending_lines.append(compact)
        flush_role_block()

    if recovered:
        notes.append(
            "Partnership register roles were extracted as partner relationships. Liability amounts were not converted into ownership percentages."
        )
    return recovered, notes


def apply_share_capital_relationship_updates(
    relationships: list[Relationship],
    entities: list[Entity],
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    *,
    structure_kind: str = "capital_company",
) -> list[Relationship]:
    """Reconcile parsed capital contributions with extracted ownership relationships."""

    if structure_kind == "partnership":
        return relationships
    if share_capital is None or share_capital <= 0:
        return relationships

    company = resolve_shareholder_target_entity(entities, relationships)
    if not company:
        return relationships

    contribution_by_name = {contribution_lookup_key(item["name"]): item for item in contributions}
    contribution_percentages = compute_share_percentages(share_capital, contributions)
    updated: list[Relationship] = []
    seen_keys: set[tuple[str, str]] = set()
    for relationship in relationships:
        payload = relationship.model_dump()
        evidence = payload.get("evidence_text") or ""
        explicit_percent = normalize_ownership_percent(payload.get("ownership_percent"))
        parsed_percent = explicit_percent or normalize_ownership_percent(evidence)
        if payload["relationship_type"] in {"owns", "shareholder_of"}:
            contribution = contribution_by_name.get(contribution_lookup_key(payload["from_entity_name"]))
            if contribution:
                derived = contribution_percentages.get(contribution_lookup_key(payload["from_entity_name"]))
                if derived is not None and parsed_percent is None:
                    payload["to_entity_name"] = company.name
                    payload["ownership_percent"] = derived
                    payload["relationship_type"] = "owns"
                    payload["ownership_basis"] = "direct"
                    payload["evidence_text"] = choose_preferred_value(evidence, contribution["evidence_text"])
                    payload["source_file"] = choose_preferred_value(payload.get("source_file"), contribution["source_file"])
                    payload["page"] = choose_preferred_value(payload.get("page"), contribution["page"])
            elif parsed_percent is not None:
                payload["ownership_percent"] = parsed_percent
                payload["relationship_type"] = "owns"
            seen_keys.add((canonicalize_name(payload["from_entity_name"]), canonicalize_name(payload["to_entity_name"])))
        updated.append(Relationship.model_validate(payload))

    for contribution in contributions:
        if not share_capital_parser.is_valid_shareholder_candidate(contribution.get("name"), contribution.get("evidence_text")):
            log_event(
                logging.INFO,
                f"Rejected synthetic shareholder candidate '{contribution.get('name')}' due to low-confidence contribution evidence",
                step="shareholder_parse",
                status="filtered",
            )
            continue
        contribution_key = (canonicalize_name(contribution["name"]), canonicalize_name(company.name))
        if contribution_key in seen_keys:
            continue
        derived = contribution_percentages.get(canonicalize_name(contribution["name"]))
        if derived is None:
            continue
        updated.append(
            Relationship.model_validate(
                {
                    "relationship_id": f"rel-{uuid.uuid4()}",
                    "from_entity_name": contribution["name"],
                    "to_entity_name": company.name,
                    "relationship_type": "owns",
                    "ownership_percent": derived,
                    "ownership_basis": "direct",
                    "source_file": contribution["source_file"],
                    "page": contribution["page"],
                    "evidence_text": contribution["evidence_text"],
                    "confidence": "high",
                }
            )
        )
    return updated


def relationship_endpoint_type_preferences(relationship_type: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if relationship_type == "registered_at":
        return ("company", "foundation", "trust", "person"), ("address",)
    if relationship_type in {"owns", "shareholder_of", "managing_director_of", "director_of", "general_partner_of", "limited_partner_of", "controls"}:
        return ("person", "company", "foundation", "trust"), ("company", "foundation", "trust")
    return (
        ("person", "company", "foundation", "trust", "government_body", "document", "address"),
        ("company", "foundation", "trust", "person", "government_body", "document", "address"),
    )


def relationship_repair_key(relationship: Relationship) -> str:
    return relationship.relationship_id


def repair_relationship_targets(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> tuple[list[Relationship], set[str]]:
    """Repair obviously wrong relationship endpoints without inventing new facts."""

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships)
    shareholder_target = resolve_shareholder_target_entity(entities, relationships)
    contribution_keys = {contribution_lookup_key(item.get("name")) for item in contributions}
    target_like_entity = target_entity or shareholder_target
    repaired: list[Relationship] = []
    repaired_keys: set[str] = set()

    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        payload = normalized.model_dump()
        original_state = (
            payload["from_entity_name"],
            payload["to_entity_name"],
            payload["relationship_type"],
            normalize_ownership_percent(payload.get("ownership_percent")),
        )
        source_types, target_types = relationship_endpoint_type_preferences(normalized.relationship_type)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index, preferred_types=source_types)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index, preferred_types=target_types)
        to_entity_any = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)
        if from_entity is not None and from_entity.entity_type in {"person", "company", "foundation", "trust"}:
            payload["from_entity_name"] = from_entity.name

        if (
            normalized.relationship_type in {"owns", "shareholder_of", "managing_director_of", "general_partner_of", "controls"}
            and to_entity_any is not None
            and to_entity_any.entity_type not in {"company", "foundation", "trust"}
            and target_like_entity is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        if normalized.relationship_type == "registered_at":
            if to_entity is None or to_entity.entity_type != "address":
                source_entity = from_entity or resolve_entity_reference(
                    normalized.from_entity_name,
                    alias_index=alias_index,
                    preferred_types=("company", "person", "foundation", "trust"),
                )
                if source_entity and source_entity.address:
                    address_entity = resolve_entity_reference(
                        source_entity.address,
                        alias_index=alias_index,
                        preferred_types=("address",),
                    )
                    payload["to_entity_name"] = address_entity.name if address_entity is not None else source_entity.address

        if (
            normalized.relationship_type in {"owns", "shareholder_of"}
            and target_like_entity is not None
            and contribution_lookup_key(normalized.from_entity_name) in contribution_keys
            and contribution_lookup_key(normalized.to_entity_name) != contribution_lookup_key(target_like_entity.name)
            and share_capital is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        percent = normalize_ownership_percent(payload.get("ownership_percent"))
        payload["ownership_percent"] = percent
        candidate = Relationship.model_validate(payload)
        if candidate.relationship_type in {"owns", "shareholder_of", "controls"}:
            if normalize_relationship_endpoint_name(candidate.from_entity_name) == normalize_relationship_endpoint_name(candidate.to_entity_name):
                continue
        candidate_state = (
            candidate.from_entity_name,
            candidate.to_entity_name,
            candidate.relationship_type,
            normalize_ownership_percent(candidate.ownership_percent),
        )
        if candidate_state != original_state:
            repaired_keys.add(relationship_repair_key(candidate))
        repaired.append(candidate)

    return deduplicate_relationships(repaired), repaired_keys


def validate_relationship_graph(
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Apply strict deterministic graph validation before final response assembly."""

    alias_index = build_entity_alias_index(entities)
    notes: list[str] = []
    validated: list[Relationship] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_pairs: defaultdict[tuple[str, str], set[float]] = defaultdict(set)
    adjacency: defaultdict[str, list[str]] = defaultdict(list)

    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        from_name = normalize_relationship_endpoint_name(normalized.from_entity_name)
        to_name = normalize_relationship_endpoint_name(normalized.to_entity_name)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index)

        if normalized.relationship_type in {"owns", "shareholder_of"}:
            if from_name == to_name:
                notes.append(f"Suppressed self-referential ownership edge on {normalized.to_entity_name}.")
                continue
            if to_entity is not None and to_entity.entity_type in {"address", "document", "government_body"}:
                notes.append(
                    f"Suppressed invalid ownership edge to non-ownable target: {normalized.from_entity_name} -> {normalized.to_entity_name}."
                )
                continue
            percent = normalize_ownership_percent(normalized.ownership_percent)
            if raw_percent_input is not None and percent is None:
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({raw_percent_input})."
                )
                continue
            if percent is not None and not (0 <= percent <= 100):
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({percent})."
                )
                continue
            if normalized.relationship_type == "owns" and percent is not None:
                ownership_totals[to_name] += percent
                ownership_pairs[(from_name, to_name)].add(round(percent, 4))
                if from_entity is not None and from_entity.entity_type in {"company", "foundation", "trust"}:
                    adjacency[from_name].append(to_name)

        if normalized.relationship_type == "registered_at":
            if to_entity is None or to_entity.entity_type != "address":
                notes.append(
                    f"Suppressed invalid registered_at edge that did not resolve to an address: {normalized.from_entity_name} -> {normalized.to_entity_name}."
                )
                continue

        validated.append(normalized)

    for (from_name, to_name), percentages in ownership_pairs.items():
        meaningful = {value for value in percentages if value is not None}
        if len(meaningful) > 1:
            notes.append(
                f"duplicate owner-target conflict: {from_name} -> {to_name} has conflicting ownership percentages {sorted(meaningful)}."
            )

    for target_name, total in ownership_totals.items():
        if total > 100.5:
            notes.append(f"target total > 100 on {target_name}: ownership percentages sum to {round(total, 4)}.")

    visited: set[str] = set()
    active: set[str] = set()

    def walk(node: str, path: list[str]) -> None:
        visited.add(node)
        active.add(node)
        for nxt in adjacency.get(node, []):
            if nxt in active:
                notes.append(f"circular ownership loop detected: {' -> '.join(path + [nxt])}.")
                continue
            if nxt not in visited:
                walk(nxt, path + [nxt])
        active.discard(node)

    for node in list(adjacency.keys()):
        if node not in visited:
            walk(node, [node])

    return validated, sorted(set(note for note in notes if note))


def build_ownership_consistency_notes(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> list[str]:
    """Emit deterministic audit notes for materially inconsistent ownership totals."""

    target_entity = resolve_target_entity(entities, relationships)
    if target_entity is None:
        return []

    incoming = [
        relationship
        for relationship in relationships
        if relationship.relationship_type == "owns"
        and normalize_relationship_endpoint_name(relationship.to_entity_name) == normalize_relationship_endpoint_name(target_entity.name)
        and relationship.ownership_percent is not None
    ]
    if not incoming:
        return []

    total_percent = round(sum(relationship.ownership_percent or 0 for relationship in incoming), 4)
    notes: list[str] = []
    if total_percent > 100.5:
        notes.append(f"Ownership percentages on target exceed 100% ({total_percent}).")
    elif total_percent < 99.5 and share_capital is not None and len(contributions) >= 2:
        notes.append(f"Ownership percentages on target do not sum to ~100% ({total_percent}).")
    return notes


def has_explicit_percent_evidence(relationship: Relationship) -> bool:
    evidence = relationship.evidence_text or ""
    return relationship.ownership_percent is not None and bool(re.search(r"\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)", evidence, re.I))


def relationship_structural_support_score(relationship: Relationship, *, repaired: bool) -> tuple[int, int, int, int]:
    """Rank ownership edges by deterministic support strength."""

    evidence = relationship.evidence_text or ""
    return (
        1 if has_explicit_percent_evidence(relationship) else 0,
        1 if has_register_ownership_markers(evidence) or bool(extract_ownership_row_hints(evidence)) else 0,
        1 if relationship.ownership_percent is not None else 0,
        0 if repaired else 1,
    )


def relationship_conflict_penalty(notes: list[str]) -> bool:
    return any(
        marker in note.lower()
        for note in notes
        for marker in ("target total > 100", "circular ownership loop", "inconsistent direct vs indirect chain")
    )


def reweight_relationship_confidence(
    relationship: Relationship,
    *,
    explicit_percent: bool = False,
    derived_percent: bool = False,
    repaired: bool = False,
    conflicting: bool = False,
) -> Relationship:
    """Reweight confidence after deterministic ownership normalization."""

    payload = relationship.model_dump()
    if relationship.relationship_type != "owns":
        return relationship
    if conflicting:
        payload["confidence"] = "low"
    elif explicit_percent and not repaired:
        payload["confidence"] = "high"
    elif explicit_percent and repaired:
        payload["confidence"] = "medium"
    elif derived_percent:
        payload["confidence"] = "low" if repaired else "medium"
    elif repaired:
        payload["confidence"] = "low"
    return Relationship.model_validate(payload)


def merge_ownership_relationship_pair(
    current: Relationship,
    candidate: Relationship,
    *,
    current_repaired: bool = False,
    candidate_repaired: bool = False,
) -> tuple[Relationship, bool]:
    """Choose one canonical ownership edge per owner/target pair."""

    current_explicit = has_explicit_percent_evidence(current)
    candidate_explicit = has_explicit_percent_evidence(candidate)
    if candidate_explicit != current_explicit:
        chosen, fallback = (candidate, current) if candidate_explicit else (current, candidate)
    elif relationship_structural_support_score(candidate, repaired=candidate_repaired) != relationship_structural_support_score(current, repaired=current_repaired):
        chosen, fallback = (
            (candidate, current)
            if relationship_structural_support_score(candidate, repaired=candidate_repaired)
            > relationship_structural_support_score(current, repaired=current_repaired)
            else (current, candidate)
        )
    elif (candidate.ownership_percent is not None) != (current.ownership_percent is not None):
        chosen, fallback = (candidate, current) if candidate.ownership_percent is not None else (current, candidate)
    elif confidence_rank(candidate.confidence) != confidence_rank(current.confidence):
        chosen, fallback = (
            (candidate, current)
            if confidence_rank(candidate.confidence) > confidence_rank(current.confidence)
            else (current, candidate)
        )
    else:
        chosen, fallback = (candidate, current) if len(candidate.evidence_text or "") >= len(current.evidence_text or "") else (current, candidate)

    payload = chosen.model_dump()
    fallback_percent = normalize_ownership_percent(fallback.ownership_percent)
    chosen_percent = normalize_ownership_percent(payload.get("ownership_percent"))
    if chosen_percent is None and fallback_percent is not None:
        payload["ownership_percent"] = fallback_percent
    payload["source_file"] = choose_preferred_value(payload.get("source_file"), fallback.source_file)
    payload["page"] = choose_preferred_value(payload.get("page"), fallback.page)
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["ownership_basis"] = (
        "direct"
        if payload.get("ownership_basis") == "direct" or fallback.ownership_basis == "direct"
        else choose_preferred_value(payload.get("ownership_basis"), fallback.ownership_basis)
    )
    merged_repaired = candidate_repaired if chosen is candidate else current_repaired
    merged_repaired = merged_repaired or fallback is not None and (candidate_repaired if fallback is candidate else current_repaired)
    return Relationship.model_validate(payload), merged_repaired


def validate_indirect_ownership_consistency(
    entities: list[Entity],
    relationships: list[Relationship],
) -> list[str]:
    """Add audit notes when direct edges materially disagree with indirect chains."""

    entity_by_name = {canonicalize_name(entity.name): entity for entity in entities}
    outgoing: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        outgoing[source_key].append(relationship)

    notes: set[str] = set()

    def walk(current_key: str, target_key: str, percent: float, path: list[str], visited: set[str]) -> None:
        if current_key in visited:
            return
        visited = visited | {current_key}
        for relationship in outgoing.get(current_key, []):
            next_key = canonicalize_name(relationship.to_entity_name)
            if relationship.ownership_percent is None:
                continue
            effective = round((percent * relationship.ownership_percent) / 100, 4)
            next_path = [*path, relationship.to_entity_name]
            if next_key == target_key and len(next_path) > 2:
                direct_edge = next(
                    (
                        edge
                        for edge in outgoing.get(canonicalize_name(path[0]), [])
                        if canonicalize_name(edge.to_entity_name) == target_key
                    ),
                    None,
                )
                if direct_edge and direct_edge.ownership_percent is not None:
                    if abs(direct_edge.ownership_percent - effective) > 1.0:
                        notes.add(
                            "Indirect ownership chain materially disagrees with a direct edge: "
                            f"{' -> '.join(next_path)} ({effective}%) vs direct {direct_edge.ownership_percent}%."
                        )
            next_entity = entity_by_name.get(next_key)
            if next_entity and next_entity.entity_type in {"company", "foundation", "trust"}:
                walk(next_key, target_key, effective, next_path, visited)

    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        source_entity = entity_by_name.get(source_key)
        if not source_entity or source_entity.entity_type not in {"company", "foundation", "trust"}:
            continue
        walk(source_key, target_key, 100.0, [relationship.from_entity_name], set())

    return sorted(notes)


def normalize_ownership_graph(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    repaired_relationship_keys: set[str] | None = None,
) -> tuple[list[Relationship], list[str]]:
    """Normalize ownership edges into a unique, auditable, deterministic graph."""

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships) or resolve_shareholder_target_entity(entities, relationships)
    repaired_relationship_keys = repaired_relationship_keys or set()
    notes: list[str] = []
    non_ownership: list[Relationship] = []
    ownership_by_pair: dict[tuple[str, str], Relationship] = {}
    ownership_pair_repaired: dict[tuple[str, str], bool] = {}

    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type != "owns":
            non_ownership.append(normalized)
            continue

        owner_entity = resolve_entity_reference(
            normalized.from_entity_name,
            alias_index=alias_index,
            preferred_types=("person", "company", "foundation", "trust"),
        )
        target = resolve_entity_reference(
            normalized.to_entity_name,
            alias_index=alias_index,
            preferred_types=("company", "foundation", "trust"),
        )

        owner_name = normalized.from_entity_name
        if owner_entity is not None and owner_entity.entity_type in {"company", "foundation", "trust"}:
            owner_name = owner_entity.name
        if target is None and target_entity is not None and contribution_lookup_key(normalized.from_entity_name) in {
            contribution_lookup_key(item.get("name")) for item in contributions
        }:
            target = target_entity
        if owner_entity is not None and owner_entity.entity_type == "address":
            continue
        if target is None or target.entity_type not in {"company", "foundation", "trust"}:
            continue
        if normalize_relationship_endpoint_name(owner_name) == normalize_relationship_endpoint_name(target.name):
            continue

        payload = normalized.model_dump()
        payload["from_entity_name"] = owner_name
        payload["to_entity_name"] = target.name
        payload["ownership_percent"] = normalize_ownership_percent(payload.get("ownership_percent"))
        candidate = Relationship.model_validate(payload)
        if candidate.ownership_percent is None and candidate.relationship_type == "owns":
            non_ownership.append(candidate)
            continue
        if candidate.ownership_percent is None or not (0 <= candidate.ownership_percent <= 100):
            continue

        pair_key = (
            normalize_relationship_endpoint_name(candidate.from_entity_name),
            normalize_relationship_endpoint_name(candidate.to_entity_name),
        )
        current = ownership_by_pair.get(pair_key)
        candidate_repaired = relationship_repair_key(candidate) in repaired_relationship_keys
        if current:
            current_percent = normalize_ownership_percent(current.ownership_percent)
            candidate_percent = normalize_ownership_percent(candidate.ownership_percent)
            if current_percent is not None and candidate_percent is not None and abs(current_percent - candidate_percent) > 0.5:
                notes.append(
                    f"duplicate owner-target conflict on {candidate.to_entity_name}: {candidate.from_entity_name} has conflicting percentages {current_percent} and {candidate_percent}."
                )
            merged_relationship, merged_repaired = merge_ownership_relationship_pair(
                current,
                candidate,
                current_repaired=ownership_pair_repaired.get(pair_key, False),
                candidate_repaired=candidate_repaired,
            )
            ownership_by_pair[pair_key] = merged_relationship
            ownership_pair_repaired[pair_key] = merged_repaired
        else:
            ownership_by_pair[pair_key] = candidate
            ownership_pair_repaired[pair_key] = candidate_repaired

    grouped_by_target: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in ownership_by_pair.values():
        grouped_by_target[normalize_relationship_endpoint_name(relationship.to_entity_name)].append(relationship)

    normalized_ownership: list[Relationship] = []
    for _target_key, edges in grouped_by_target.items():
        explicit_edges = [edge for edge in edges if has_explicit_percent_evidence(edge)]
        derived_edges = [edge for edge in edges if edge not in explicit_edges]
        total_explicit = round(sum(edge.ownership_percent or 0 for edge in explicit_edges), 4)
        total_derived = round(sum(edge.ownership_percent or 0 for edge in derived_edges), 4)
        explicit_ranked = sorted(
            explicit_edges,
            key=lambda edge: (
                confidence_rank(edge.confidence),
                bool(edge.source_file),
                edge.page is not None,
                len(edge.evidence_text or ""),
            ),
            reverse=True,
        )

        if explicit_edges and abs(total_explicit - 100.0) <= 1.0:
            chosen_edges = explicit_edges + [
                edge
                for edge in derived_edges
                if normalize_relationship_endpoint_name(edge.from_entity_name)
                not in {normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges}
            ]
        elif explicit_edges and total_explicit > 100.5:
            chosen_edges = []
            running_total = 0.0
            explicit_owner_keys: set[str] = set()
            for edge in explicit_ranked:
                owner_key = normalize_relationship_endpoint_name(edge.from_entity_name)
                edge_percent = edge.ownership_percent or 0.0
                if owner_key in explicit_owner_keys:
                    notes.append(
                        f"duplicate owner-target conflict on {edge.to_entity_name}: {edge.from_entity_name} has multiple explicit ownership rows."
                    )
                    continue
                if chosen_edges and running_total + edge_percent > 100.5:
                    notes.append(
                        f"target total > 100 on {edge.to_entity_name}: suppressed weaker conflicting explicit ownership row for {edge.from_entity_name}."
                    )
                    continue
                chosen_edges.append(edge)
                explicit_owner_keys.add(owner_key)
                running_total = round(running_total + edge_percent, 4)
        elif explicit_edges:
            explicit_owner_keys = {normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges}
            chosen_edges = explicit_edges + [
                edge
                for edge in derived_edges
                if normalize_relationship_endpoint_name(edge.from_entity_name) not in explicit_owner_keys
            ]
            if derived_edges:
                notes.append(f"explicit vs derived conflict on {edges[0].to_entity_name}: explicit ownership rows took precedence.")
        else:
            chosen_edges = derived_edges

        if total_explicit > 100.5:
            notes.append(f"target total > 100 on {edges[0].to_entity_name}: explicit ownership percentages sum to {total_explicit}.")
        elif not explicit_edges and total_derived > 100.5:
            notes.append(f"target total > 100 on {edges[0].to_entity_name}: derived ownership percentages sum to {total_derived}.")
        elif total_explicit and total_explicit < 99.5 and len(chosen_edges) >= 2:
            notes.append(f"Ownership explicit percentages on {edges[0].to_entity_name} are incomplete ({total_explicit}).")
        elif not total_explicit and total_derived and total_derived < 99.5 and len(chosen_edges) >= 2:
            notes.append(f"Ownership derived percentages on {edges[0].to_entity_name} are incomplete ({total_derived}).")

        conflicting = relationship_conflict_penalty(notes[-1:]) if notes else False
        for edge in chosen_edges:
            pair_key = (
                normalize_relationship_endpoint_name(edge.from_entity_name),
                normalize_relationship_endpoint_name(edge.to_entity_name),
            )
            normalized_ownership.append(
                reweight_relationship_confidence(
                    edge,
                    explicit_percent=has_explicit_percent_evidence(edge),
                    derived_percent=edge.ownership_percent is not None and not has_explicit_percent_evidence(edge),
                    repaired=ownership_pair_repaired.get(pair_key, False),
                    conflicting=conflicting,
                )
            )

    notes.extend(
        f"inconsistent direct vs indirect chain: {note}"
        for note in validate_indirect_ownership_consistency(entities, normalized_ownership)
    )
    final_relationships = non_ownership + normalized_ownership
    final_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            normalize_relationship_endpoint_name(relationship.to_entity_name),
            normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
            relationship.page if relationship.page is not None else -1,
            relationship.source_file or "",
        )
    )
    return final_relationships, sorted(set(note for note in notes if note))
