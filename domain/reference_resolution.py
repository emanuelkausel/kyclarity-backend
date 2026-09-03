"""Entity alias resolution helpers shared by graph repair and serialization.

Keeping these lookups outside the backend facade avoids cycles between
post-processing, relationship repair, and target resolution modules.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from config.jurisdictions import strip_person_titles
from domain.normalization import (
    canonicalize_name,
    company_matching_aliases,
    confidence_rank,
    normalize_company_display_name,
    normalize_company_suffixes,
    normalize_relationship_endpoint_name,
    tokens_contained_loosely,
)
from schemas import Entity
from services.parser_service import extract_registration_number, strip_person_birth_details


@dataclass
class EntityResolutionResult:
    entity: Entity | None
    status: str
    confidence: str
    candidates: list[str]
    reason: str | None = None


def _company_short_form_aliases(entity: Entity) -> set[str]:
    """Expose safe short-form aliases for chart-style company references.

    Organigrams often abbreviate entities to a leading house-mark like
    "IMFARR" or "SN". We only expose aliases that already exist as the first
    token of the legal name so the backend never invents a new shorthand.
    """

    if entity.entity_type != "company":
        return set()
    primary_name = normalize_company_display_name(entity.name or "")
    tokens = [token for token in primary_name.split() if token]
    if len(tokens) < 2:
        return set()
    lead = re.sub(r"[^A-Za-z0-9&.-]", "", tokens[0]).strip()
    if not re.fullmatch(r"[A-Z0-9&.-]{2,12}", lead or ""):
        return set()

    aliases = {canonicalize_name(lead)}
    significant_tail = [
        token
        for token in tokens[1:]
        if canonicalize_name(token) not in {"gmbh", "ag", "holding", "beteiligungs", "beteiligung", "s", "a", "r", "l", "co", "kg"}
    ]
    if significant_tail:
        aliases.add(canonicalize_name(f"{lead} {' '.join(significant_tail[:2])}"))
    return {alias for alias in aliases if alias}


def entity_resolution_aliases(entity: Entity) -> set[str]:
    aliases = {
        canonicalize_name(entity.name),
        canonicalize_name(entity.canonical_name),
        normalize_relationship_endpoint_name(entity.name),
    }
    if entity.entity_type == "person":
        stripped_name = strip_person_birth_details(strip_person_titles(entity.name))
        stripped_canonical = strip_person_birth_details(strip_person_titles(entity.canonical_name))
        aliases.add(canonicalize_name(stripped_name))
        aliases.add(canonicalize_name(stripped_canonical))
        if entity.evidence_text:
            stripped_evidence = strip_person_birth_details(strip_person_titles(entity.evidence_text))
            aliases.add(canonicalize_name(stripped_evidence))
            aliases.add(normalize_relationship_endpoint_name(stripped_evidence))
    if entity.entity_type == "company":
        aliases.add(normalize_company_suffixes(canonicalize_name(entity.name)))
        aliases.add(normalize_company_suffixes(canonicalize_name(entity.canonical_name)))
        if entity.evidence_text:
            aliases.add(normalize_company_suffixes(canonicalize_name(entity.evidence_text)))
        for reference in entity.evidence_references:
            # Exact-register rename consolidation retains both source
            # assertions. Their narrowly quoted former legal names remain
            # legitimate aliases even though the merged entity exposes one
            # deterministic display name.
            reference_evidence = (reference.evidence_text or "").strip()
            if not reference_evidence:
                continue
            aliases.add(normalize_company_suffixes(canonicalize_name(reference_evidence)))
            aliases.update(company_matching_aliases(reference_evidence))
        if entity.registration_number:
            aliases.add(canonicalize_name(entity.registration_number))
        aliases.update(_company_short_form_aliases(entity))
        aliases.update(company_matching_aliases(entity.name))
        aliases.update(company_matching_aliases(entity.canonical_name))
    if entity.address:
        aliases.add(canonicalize_name(entity.address))
    return {alias for alias in aliases if alias}


def build_entity_alias_index(entities: list[Entity]) -> dict[str, list[Entity]]:
    alias_index: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        for alias in entity_resolution_aliases(entity):
            alias_index[alias].append(entity)
    return dict(alias_index)


def resolve_entity_reference_detailed(
    name: str,
    *,
    alias_index: dict[str, list[Entity]],
    preferred_types: tuple[str, ...] = (),
) -> EntityResolutionResult:
    candidates: list[Entity] = []
    seen_keys: set[int] = set()
    normalized_name = canonicalize_name(name)
    normalized_display_name = canonicalize_name(normalize_company_display_name(name))
    stripped_name = canonicalize_name(strip_person_birth_details(strip_person_titles(name)))
    normalized_company_name = normalize_company_suffixes(normalized_name)
    reference_registration = extract_registration_number(name or "")
    lookup_keys = [
        normalized_name,
        normalized_display_name,
        normalize_relationship_endpoint_name(name),
        stripped_name,
        normalized_company_name,
        canonicalize_name(reference_registration or ""),
    ]
    lookup_keys.extend(company_matching_aliases(name))
    matched_by = "exact"
    for key in lookup_keys:
        if not key:
            continue
        for entity in alias_index.get(key, []):
            dedupe_key = id(entity)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            candidates.append(entity)
    if not candidates:
        fuzzy_needles = [key.split() for key in lookup_keys if key]
        for alias, alias_entities in alias_index.items():
            alias_tokens = alias.split()
            if not any(tokens_contained_loosely(needle_tokens, alias_tokens) for needle_tokens in fuzzy_needles):
                continue
            for entity in alias_entities:
                dedupe_key = id(entity)
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)
                candidates.append(entity)
        matched_by = "fuzzy"
    if not candidates:
        return EntityResolutionResult(entity=None, status="unresolved", confidence="low", candidates=[], reason="no_candidate")

    preferred_rank = {entity_type: index for index, entity_type in enumerate(preferred_types)}
    candidates.sort(
        key=lambda entity: (
            preferred_rank.get(entity.entity_type, len(preferred_types)),
            reference_registration is None
            or canonicalize_name(entity.registration_number or "") != canonicalize_name(reference_registration),
            canonicalize_name(entity.name) != normalized_name,
            canonicalize_name(strip_person_birth_details(strip_person_titles(entity.name))) != stripped_name,
            normalize_company_suffixes(canonicalize_name(entity.name)) != normalized_company_name,
            -len(entity.evidence_text or ""),
            -confidence_rank(entity.confidence),
            entity.registration_number is None,
        )
    )
    top_candidate = candidates[0]
    candidate_names = [entity.name for entity in candidates[:3]]
    if len(candidates) > 1:
        runner_up = candidates[1]
        top_exact = canonicalize_name(top_candidate.name) == normalized_name or canonicalize_name(top_candidate.canonical_name) == normalized_name
        runner_exact = canonicalize_name(runner_up.name) == normalized_name or canonicalize_name(runner_up.canonical_name) == normalized_name
        exact_company_match = (
            normalize_company_suffixes(canonicalize_name(top_candidate.name)) == normalized_company_name
            and normalize_company_suffixes(canonicalize_name(runner_up.name)) == normalized_company_name
        )
        exact_person_match = (
            canonicalize_name(strip_person_birth_details(strip_person_titles(top_candidate.name))) == stripped_name
            and canonicalize_name(strip_person_birth_details(strip_person_titles(runner_up.name))) == stripped_name
        )
        if top_candidate.entity_type == runner_up.entity_type and (
            (top_exact and runner_exact)
            or exact_company_match
            or exact_person_match
            or (
                matched_by == "fuzzy"
                and abs(confidence_rank(top_candidate.confidence) - confidence_rank(runner_up.confidence)) <= 1
            )
        ):
            return EntityResolutionResult(
                entity=None,
                status="ambiguous",
                confidence="low",
                candidates=candidate_names,
                reason=f"multiple_plausible_{matched_by}_matches",
            )
    if matched_by == "fuzzy" and confidence_rank(top_candidate.confidence) < confidence_rank("high"):
        return EntityResolutionResult(
            entity=None,
            status="low_confidence",
            confidence="low",
            candidates=candidate_names,
            reason="fuzzy_match_not_strong_enough",
        )
    return EntityResolutionResult(
        entity=top_candidate,
        status="resolved",
        confidence=top_candidate.confidence,
        candidates=candidate_names,
    )


def resolve_entity_reference(
    name: str,
    *,
    alias_index: dict[str, list[Entity]],
    preferred_types: tuple[str, ...] = (),
) -> Entity | None:
    return resolve_entity_reference_detailed(
        name,
        alias_index=alias_index,
        preferred_types=preferred_types,
    ).entity
