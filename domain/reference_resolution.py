"""Entity alias resolution helpers shared by graph repair and serialization.

Keeping these lookups outside the backend facade avoids cycles between
post-processing, relationship repair, and target resolution modules.
"""

from __future__ import annotations

from collections import defaultdict

from config.jurisdictions import strip_person_titles
from domain.normalization import (
    canonicalize_name,
    confidence_rank,
    normalize_company_display_name,
    normalize_company_suffixes,
    normalize_relationship_endpoint_name,
    tokens_contained_loosely,
)
from schemas import Entity
from services.parser_service import extract_registration_number, strip_person_birth_details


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
        if entity.registration_number:
            aliases.add(canonicalize_name(entity.registration_number))
    if entity.address:
        aliases.add(canonicalize_name(entity.address))
    return {alias for alias in aliases if alias}


def build_entity_alias_index(entities: list[Entity]) -> dict[str, list[Entity]]:
    alias_index: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        for alias in entity_resolution_aliases(entity):
            alias_index[alias].append(entity)
    return dict(alias_index)


def resolve_entity_reference(
    name: str,
    *,
    alias_index: dict[str, list[Entity]],
    preferred_types: tuple[str, ...] = (),
) -> Entity | None:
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
    if not candidates:
        return None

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
    return candidates[0]
