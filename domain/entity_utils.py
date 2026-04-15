"""Entity-centric deterministic helpers shared across post-processing steps.

These helpers stay outside the backend facade so merge ranking, stable ID
construction, and address-node materialization remain reusable without pulling
in HTTP orchestration concerns.
"""

from __future__ import annotations

import difflib
import re
import uuid
from typing import Any

from config.runtime import PERSON_SUFFIX_TOKENS
from domain.normalization import canonicalize_name, confidence_rank, normalize_whitespace, person_name_tokens
from parsers import share_capital as share_capital_parser
from schemas import Entity


def extract_embedded_date(text: str | None) -> str | None:
    """Extract a canonical YYYY_MM_DD token from free-form dates when present."""

    if not text:
        return None
    match = re.search(r"\b(\d{2})[./-](\d{2})[./-](\d{4})\b", text)
    if match:
        day, month, year = match.groups()
        return f"{year}_{month}_{day}"
    match = re.search(r"\b(\d{4})[./-](\d{2})[./-](\d{2})\b", text)
    if match:
        year, month, day = match.groups()
        return f"{year}_{month}_{day}"
    return None


def extract_birth_date_token(text: str | None) -> str | None:
    """Prefer dates explicitly tied to birth markers over incidental event dates."""

    if not text:
        return None
    match = re.search(r"\bgeb\.?\s*(\d{2})[./-](\d{2})[./-](\d{4})\b", text, re.I)
    if match:
        day, month, year = match.groups()
        return f"{year}_{month}_{day}"
    match = re.search(r"\bgeboren\s+am\s+(\d{2})[./-](\d{2})[./-](\d{4})\b", text, re.I)
    if match:
        day, month, year = match.groups()
        return f"{year}_{month}_{day}"
    return None


def slugify_identifier(text: str | None) -> str:
    normalized = canonicalize_name(text or "")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def person_birth_token(entity: Entity) -> str:
    return (
        extract_embedded_date(entity.name)
        or extract_embedded_date(entity.canonical_name)
        or extract_birth_date_token(entity.evidence_text)
        or extract_embedded_date(entity.evidence_text)
        or ""
    )


def is_likely_ocr_person_name_variant(a: Entity, b: Entity) -> bool:
    if a.entity_type != "person" or b.entity_type != "person":
        return False
    a_tokens = [token for token in person_name_tokens(a.name) if token not in PERSON_SUFFIX_TOKENS]
    b_tokens = [token for token in person_name_tokens(b.name) if token not in PERSON_SUFFIX_TOKENS]
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    if a_tokens[0] != b_tokens[0]:
        return False
    if person_birth_token(a) != person_birth_token(b) or not person_birth_token(a):
        return False
    a_last = a_tokens[-1]
    b_last = b_tokens[-1]
    if a_last == b_last:
        return True
    similarity = difflib.SequenceMatcher(None, a_last, b_last).ratio()
    return similarity >= 0.83 and abs(len(a_last) - len(b_last)) <= 1


def entity_merge_priority(entity: Entity) -> tuple[int, int, int, int, int]:
    return (
        confidence_rank(entity.confidence),
        1 if entity.registration_number else 0,
        1 if person_birth_token(entity) else 0,
        1 if entity.address else 0,
        len(normalize_whitespace(entity.evidence_text or entity.name or "")),
    )


def ensure_address_entities(entities: list[Entity]) -> list[Entity]:
    """Materialize address entities for structured `registered_at` edges."""

    expanded = list(entities)
    existing_addresses = {
        canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type == "address"
    }
    for entity in entities:
        normalized_address = normalize_whitespace(entity.address or "")
        if not normalized_address:
            continue
        address_key = canonicalize_name(normalized_address)
        if not address_key or address_key in existing_addresses:
            continue
        address_entity = Entity.model_validate(
            {
                "entity_id": f"address-{uuid.uuid4()}",
                "entity_type": "address",
                "name": normalized_address,
                "canonical_name": canonicalize_name(normalized_address),
                "jurisdiction": entity.jurisdiction,
                "registration_number": None,
                "address": normalized_address,
                "source_file": entity.source_file,
                "page": entity.page,
                "evidence_text": normalized_address,
                "confidence": entity.confidence,
            }
        )
        expanded.append(address_entity)
        existing_addresses[address_key] = address_entity
    return expanded


def derive_share_capital_from_contributions(
    contributions: list[dict[str, Any]],
) -> tuple[float | None, str | None]:
    """Derive capital from explicit shareholder contributions when no capital line was found."""

    normalized_entries = share_capital_parser.coerce_contribution_entries(contributions)
    if len(normalized_entries) < 2:
        return None, None
    total = sum((entry.amount for entry in normalized_entries), share_capital_parser.coerce_share_capital_decimal(0))
    if total is None or total <= 0:
        return None, None
    return share_capital_parser.decimal_to_float(total), "Summe der expliziten Gesellschaftereinlagen"
