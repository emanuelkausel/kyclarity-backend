"""Deterministic entity and relationship normalization and deduplication.

These helpers keep merge and dedupe rules close to the graph layer instead of
the HTTP orchestration module. The logic remains conservative so conflicting
facts are not silently fused.
"""

from __future__ import annotations

import difflib
import logging
import re
from typing import Any

from config.jurisdictions import strip_person_titles
from config.runtime import PERSON_SUFFIX_TOKENS
from domain.entity_utils import entity_merge_priority, is_likely_ocr_person_name_variant, person_birth_token
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    company_matching_aliases,
    company_core_name,
    confidence_rank,
    normalize_company_display_name,
    normalize_relationship_endpoint_name,
    normalize_whitespace,
    person_core_name,
    person_name_tokens,
    tokens_match_loosely,
)
from domain.relationship_patterns import partnership_role_from_evidence
from schemas import Entity, Relationship
from services.parser_service import (
    detect_entity_jurisdiction,
    extract_ownership_row_hints,
    extract_registration_number,
    normalize_ownership_percent,
    strip_person_birth_details,
)


def normalize_entity(entity: Entity) -> Entity:
    payload = entity.model_dump()
    normalized_name = re.sub(r"\s+", " ", entity.name).strip()
    if entity.entity_type == "person":
        normalized_name = strip_person_birth_details(strip_person_titles(normalized_name)) or normalized_name
    elif entity.entity_type == "company":
        normalized_name = normalize_company_display_name(normalized_name)
    payload["name"] = normalized_name
    if entity.entity_type == "person":
        payload["canonical_name"] = canonicalize_name(
            strip_person_birth_details(strip_person_titles(entity.canonical_name or normalized_name))
        )
    else:
        payload["canonical_name"] = canonicalize_name(normalized_name)

    # Corporate register excerpts often repeat the filing number on every line.
    # Reattaching that value to people creates false identifiers and leaks
    # company metadata into personal records, so only non-person entities may
    # backfill a registration number from broad evidence text.
    if entity.entity_type == "person":
        payload["registration_number"] = payload.get("registration_number")
    else:
        payload["registration_number"] = payload.get("registration_number") or extract_registration_number(entity.evidence_text)
    payload["jurisdiction"] = detect_entity_jurisdiction(entity)
    return Entity.model_validate(payload)


def normalize_relationship(relationship: Relationship) -> Relationship:
    """Normalize relationship payloads without inventing unsupported ownership facts."""

    payload = relationship.model_dump()
    payload["from_entity_name"] = normalize_whitespace(relationship.from_entity_name)
    payload["to_entity_name"] = normalize_whitespace(relationship.to_entity_name)
    payload["ownership_percent"] = normalize_ownership_percent(relationship.ownership_percent)
    evidence_lower = (payload.get("evidence_text") or "").lower()
    partnership_role = partnership_role_from_evidence(payload.get("evidence_text"))
    if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
        payload["relationship_type"] = partnership_role
    if relationship.relationship_type == "director_of" and re.search(
        r"geschäftsführer|geschaeftsfuehrer|\bgf\b|managing director|g[ée]rant",
        evidence_lower,
        re.I,
    ):
        payload["relationship_type"] = "managing_director_of"
    if relationship.relationship_type in {"other_role", "director_of"} and re.search(r"kommanditist|limited partner", evidence_lower, re.I):
        payload["relationship_type"] = "limited_partner_of"
    if relationship.relationship_type in {"other_role", "director_of", "controls"} and re.search(r"komplement[aä]r|general partner", evidence_lower, re.I):
        payload["relationship_type"] = "general_partner_of"
    if relationship.relationship_type == "beneficiary_of" and re.search(r"stiftung|foundation", evidence_lower, re.I):
        payload["relationship_type"] = "beneficiary_of_foundation"
    if relationship.relationship_type == "trustee_of" and re.search(r"stiftungsvorstand|foundation board|stiftungsrat|trustee", evidence_lower, re.I):
        payload["relationship_type"] = "foundation_board_member_of"
    if relationship.relationship_type == "settlor_of" and re.search(r"stifter|founder", evidence_lower, re.I):
        payload["relationship_type"] = "founder_of_foundation"
    if payload["ownership_percent"] is not None and payload["relationship_type"] != "owns":
        if payload["relationship_type"] == "shareholder_of":
            payload["relationship_type"] = "owns"
        else:
            payload["ownership_percent"] = None
    if payload["ownership_percent"] is not None and payload["relationship_type"] == "owns":
        evidence = payload.get("evidence_text") or ""
        if "%" not in evidence and "percent" not in evidence.lower():
            hints = extract_ownership_row_hints(evidence)
            if hints:
                payload["evidence_text"] = max(hints, key=len)
    return Relationship.model_validate(payload)


def choose_preferred_value(current: Any, candidate: Any) -> Any:
    if current in (None, "", []):
        return candidate
    if candidate in (None, "", []):
        return current
    if isinstance(current, str) and isinstance(candidate, str):
        return candidate if len(candidate) > len(current) else current
    if isinstance(current, list) and isinstance(candidate, list):
        return candidate if len(candidate) > len(current) else current
    return current


def entity_similarity(a: Entity, b: Entity) -> float:
    if a.entity_type != b.entity_type:
        return 0.0
    if a.entity_type == "person":
        return difflib.SequenceMatcher(None, person_core_name(a.name), person_core_name(b.name)).ratio()
    return difflib.SequenceMatcher(None, company_core_name(a.name), company_core_name(b.name)).ratio()


def person_names_conflict(a: Entity, b: Entity) -> bool:
    a_tokens = person_name_tokens(strip_person_birth_details(a.name))
    b_tokens = person_name_tokens(strip_person_birth_details(b.name))
    if not a_tokens or not b_tokens:
        return True
    if is_likely_ocr_person_name_variant(a, b):
        return False
    if (a_tokens[-1] in PERSON_SUFFIX_TOKENS) != (b_tokens[-1] in PERSON_SUFFIX_TOKENS):
        return True
    a_base = [token for token in a_tokens if token not in PERSON_SUFFIX_TOKENS]
    b_base = [token for token in b_tokens if token not in PERSON_SUFFIX_TOKENS]
    if not a_base or not b_base:
        return True
    if a_base[0] != b_base[0]:
        return True
    if a_base[-1] == b_base[-1]:
        return False

    # Register excerpts often omit the birth date in one line but include it in
    # another. When the same first name recurs with a near-identical surname
    # and at least one birth token is present, treat that as likely OCR drift
    # instead of a hard conflict.
    a_birth = person_birth_token(a)
    b_birth = person_birth_token(b)
    if a_birth and b_birth and a_birth != b_birth:
        return True
    if (a_birth or b_birth) and tokens_match_loosely(a_base[-1], b_base[-1], min_ratio=0.83):
        return False
    if a_base[-1] != b_base[-1]:
        return True
    return True


def company_names_conflict(a: Entity, b: Entity) -> bool:
    a_core = company_core_name(a.name)
    b_core = company_core_name(b.name)
    if not a_core or not b_core:
        return True
    return not bool(set(a_core.split()) & set(b_core.split()))


def metadata_blocks_entity_dedupe(a: Entity, b: Entity) -> bool:
    if a.registration_number and b.registration_number and a.registration_number != b.registration_number:
        return True
    if a.entity_type == "person":
        if a.jurisdiction and b.jurisdiction and a.jurisdiction != b.jurisdiction:
            return True
        if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
            return True
    if a.jurisdiction and b.jurisdiction and a.jurisdiction != b.jurisdiction and entity_similarity(a, b) < 0.98:
        return True
    if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
        return entity_similarity(a, b) < 0.98
    return False


def should_deduplicate_entity_pair(a: Entity, b: Entity) -> bool:
    if a.entity_type != b.entity_type or metadata_blocks_entity_dedupe(a, b):
        return False
    if a.canonical_name == b.canonical_name:
        return True
    if a.entity_type == "person":
        a_tokens = [token for token in person_name_tokens(strip_person_birth_details(a.name)) if token not in PERSON_SUFFIX_TOKENS]
        b_tokens = [token for token in person_name_tokens(strip_person_birth_details(b.name)) if token not in PERSON_SUFFIX_TOKENS]
        a_birth = person_birth_token(a)
        b_birth = person_birth_token(b)
        if person_names_conflict(a, b):
            return False
        same_first_name = bool(a_tokens and b_tokens and a_tokens[0] == b_tokens[0])
        loose_last_name_match = bool(
            a_tokens and b_tokens and tokens_match_loosely(a_tokens[-1], b_tokens[-1], min_ratio=0.83)
        )
        birth_compatible = not (a_birth and b_birth and a_birth != b_birth)
        return (
            person_core_name(a.name) == person_core_name(b.name)
            or is_likely_ocr_person_name_variant(a, b)
            or (same_first_name and loose_last_name_match and birth_compatible and (a_birth or b_birth or (a.address and b.address)))
            or entity_similarity(a, b) >= 0.97
            or (
                a.address
                and b.address
                and normalize_whitespace(a.address).lower() == normalize_whitespace(b.address).lower()
                and entity_similarity(a, b) >= 0.95
            )
        )
    if company_names_conflict(a, b):
        return False
    if company_matching_aliases(a.name) & company_matching_aliases(b.name):
        return True
    return (
        company_core_name(a.name) == company_core_name(b.name)
        or entity_similarity(a, b) >= 0.97
        or (a.registration_number and b.registration_number and a.registration_number == b.registration_number)
    )


def deduplicate_entities_with_notes(entities: list[Entity]) -> tuple[list[Entity], list[str]]:
    """Expose near-miss entity collisions instead of hiding them behind forced merges."""

    deduped = deduplicate_entities(entities)
    normalized = [normalize_entity(entity) for entity in entities]
    notes: list[str] = []
    for index, current in enumerate(normalized):
        for candidate in normalized[index + 1 :]:
            if current.entity_type != candidate.entity_type:
                continue
            if should_deduplicate_entity_pair(current, candidate):
                continue
            similarity = entity_similarity(current, candidate)
            if similarity < 0.94:
                continue
            notes.append(
                f"Ambiguous similar {current.entity_type} entities kept separate: {current.name} / {candidate.name}"
            )
    return deduped, sorted(set(notes))


def merge_semantic_entity_pair(current: Entity, candidate: Entity) -> Entity:
    chosen = candidate if entity_merge_priority(candidate) > entity_merge_priority(current) else current
    fallback = current if chosen is candidate else candidate
    if not chosen.registration_number and fallback.registration_number:
        chosen, fallback = fallback, chosen
    payload = chosen.model_dump()
    for field in ("registration_number", "jurisdiction", "address", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    payload["canonical_name"] = choose_preferred_value(payload.get("canonical_name"), fallback.canonical_name)
    if chosen.entity_type == "person" and not person_names_conflict(chosen, fallback):
        chosen_birth = person_birth_token(chosen)
        fallback_birth = person_birth_token(fallback)
        if fallback_birth and not chosen_birth:
            preferred_person = chosen
        elif chosen_birth and not fallback_birth:
            preferred_person = fallback
        else:
            preferred_person = min(
                (chosen, fallback),
                key=lambda entity: (
                    len(normalize_whitespace(strip_person_birth_details(entity.name))),
                    len(normalize_whitespace(entity.name)),
                ),
            )
        preferred_name = normalize_whitespace(strip_person_birth_details(preferred_person.name)) or preferred_person.name
        payload["name"] = preferred_name
        payload["canonical_name"] = canonicalize_name(
            strip_person_birth_details(strip_person_titles(preferred_name))
        )
    return Entity.model_validate(payload)


def base_entity_key(entity: Entity) -> tuple[str, str]:
    if entity.entity_type == "person":
        tokens = [
            token
            for token in person_name_tokens(strip_person_birth_details(entity.name))
            if token not in PERSON_SUFFIX_TOKENS
        ]
        if len(tokens) >= 2:
            key = f"{tokens[0]} {tokens[-1][:3]}"
        else:
            key = person_core_name(entity.name)
    else:
        key = company_core_name(entity.name)
    return entity.entity_type, key[:12]


def deduplicate_entities(entities: list[Entity]) -> list[Entity]:
    """Apply conservative semantic deduplication before exact merging."""

    buckets: dict[tuple[str, str], list[Entity]] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        buckets.setdefault(base_entity_key(normalized), []).append(normalized)

    deduped: list[Entity] = []
    for bucket in buckets.values():
        bucket_deduped: list[Entity] = []
        for entity in bucket:
            for index, current in enumerate(bucket_deduped):
                if should_deduplicate_entity_pair(current, entity):
                    bucket_deduped[index] = merge_semantic_entity_pair(current, entity)
                    break
            else:
                bucket_deduped.append(entity)
        deduped.extend(bucket_deduped)

    log_event(
        logging.INFO,
        f"Entity semantic dedupe reduced {len(entities)} to {len(deduped)}",
        step="entity_dedupe",
        status="ok",
    )
    return deduped


def should_deduplicate_relationship_pair(a: Relationship, b: Relationship) -> bool:
    if a.relationship_type != b.relationship_type:
        return False
    if a.ownership_percent != b.ownership_percent:
        return False
    if a.ownership_basis != b.ownership_basis and "unknown" not in {a.ownership_basis, b.ownership_basis}:
        return False
    from_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.from_entity_name), normalize_relationship_endpoint_name(b.from_entity_name)
    ).ratio()
    to_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.to_entity_name), normalize_relationship_endpoint_name(b.to_entity_name)
    ).ratio()
    return from_similarity >= 0.95 and to_similarity >= 0.95


def merge_semantic_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("ownership_percent", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["ownership_basis"] = choose_preferred_value(payload.get("ownership_basis"), fallback.ownership_basis)
    if payload.get("ownership_percent") is not None:
        candidate_evidence = [e for e in [payload.get("evidence_text"), fallback.evidence_text] if e]
        evidence_with_percent = [e for e in candidate_evidence if re.search(r"\d{1,3}(?:[.,]\d+)?\s*(%|percent)", e, re.I)]
        if evidence_with_percent:
            payload["evidence_text"] = max(evidence_with_percent, key=len)
        else:
            payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    else:
        payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    payload["from_entity_name"] = choose_preferred_value(payload.get("from_entity_name"), fallback.from_entity_name)
    payload["to_entity_name"] = choose_preferred_value(payload.get("to_entity_name"), fallback.to_entity_name)
    return Relationship.model_validate(payload)


def relationship_similarity_key(relationship: Relationship) -> tuple[str, str, str, float | None]:
    return (
        normalize_relationship_endpoint_name(relationship.from_entity_name)[:14],
        normalize_relationship_endpoint_name(relationship.to_entity_name)[:14],
        relationship.relationship_type,
        relationship.ownership_percent,
    )


def deduplicate_relationships(relationships: list[Relationship]) -> list[Relationship]:
    """Collapse semantically duplicate edges while preserving the best evidence."""

    buckets: dict[tuple[str, str, str, float | None], list[Relationship]] = {}
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        buckets.setdefault(relationship_similarity_key(normalized), []).append(normalized)

    deduped: list[Relationship] = []
    for bucket in buckets.values():
        bucket_deduped: list[Relationship] = []
        for relationship in bucket:
            for index, current in enumerate(bucket_deduped):
                if should_deduplicate_relationship_pair(current, relationship):
                    bucket_deduped[index] = merge_semantic_relationship_pair(current, relationship)
                    break
            else:
                bucket_deduped.append(relationship)
        deduped.extend(bucket_deduped)

    log_event(
        logging.INFO,
        f"Relationship semantic dedupe reduced {len(relationships)} to {len(deduped)}",
        step="relationship_dedupe",
        status="ok",
    )
    return deduped


def merge_entity_pair(current: Entity, candidate: Entity) -> Entity:
    chosen = candidate if entity_merge_priority(candidate) > entity_merge_priority(current) else current
    fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("jurisdiction", "registration_number", "address", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    return Entity.model_validate(payload)


def merge_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("ownership_percent", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    if payload.get("ownership_percent") is not None:
        candidate_evidence = [e for e in [payload.get("evidence_text"), fallback.evidence_text] if e]
        evidence_with_percent = [e for e in candidate_evidence if re.search(r"\d{1,3}(?:[.,]\d+)?\s*(%|percent)", e, re.I)]
        payload["evidence_text"] = (
            max(evidence_with_percent, key=len)
            if evidence_with_percent
            else choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
        )
    else:
        payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    return Relationship.model_validate(payload)


def merge_entities(entities: list[Entity]) -> list[Entity]:
    merged: dict[tuple[str, str], Entity] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        key = (normalized.canonical_name, normalized.entity_type)
        merged[key] = merge_entity_pair(merged[key], normalized) if key in merged else normalized
    log_event(logging.INFO, f"Merged {len(merged)} entities", step="merge_entities", status="ok")
    return list(merged.values())


def merge_relationships(relationships: list[Relationship]) -> list[Relationship]:
    merged: dict[tuple[str, str, str, float | None], Relationship] = {}
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        key = (
            canonicalize_name(normalized.from_entity_name),
            canonicalize_name(normalized.to_entity_name),
            normalized.relationship_type,
            normalized.ownership_percent,
        )
        merged[key] = merge_relationship_pair(merged[key], normalized) if key in merged else normalized
    log_event(logging.INFO, f"Merged {len(merged)} relationships", step="merge_relationships", status="ok")
    return list(merged.values())
