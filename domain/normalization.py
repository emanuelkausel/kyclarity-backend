"""Pure normalization helpers shared across extraction and graph logic."""

from __future__ import annotations

import re
import unicodedata

from config.jurisdictions import strip_person_titles
from config.runtime import COMPANY_SUFFIX_PATTERN, CONFIDENCE_ORDER, PERSON_SUFFIX_TOKENS


def canonicalize_name(name: str) -> str:
    """Build a stable comparison key while preserving display names elsewhere."""

    normalized = re.sub(r"[^\w\s]", " ", name or "")
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return normalized


def confidence_rank(value: str | None) -> int:
    return CONFIDENCE_ORDER.get((value or "").lower(), 0)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(char for char in normalized if not unicodedata.combining(char))


def transliterate_text(text: str) -> str:
    raw = (text or "").lower()
    raw = raw.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return strip_diacritics(raw)


def normalize_company_suffixes(name: str) -> str:
    normalized = transliterate_text(name)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalize_whitespace(normalized)
    tokens = normalized.split()
    while tokens and COMPANY_SUFFIX_PATTERN.fullmatch(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


def normalize_person_name(name: str) -> str:
    normalized = transliterate_text(strip_person_titles(name))
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalize_whitespace(normalized)
    return normalized


def person_name_tokens(name: str) -> list[str]:
    return [token for token in normalize_person_name(name).split() if token]


def company_core_name(name: str) -> str:
    return normalize_company_suffixes(name)


def person_core_name(name: str) -> str:
    tokens = person_name_tokens(name)
    if len(tokens) >= 3 and len(tokens[1]) == 1:
        tokens = [tokens[0], *tokens[2:]]
    return " ".join(tokens)


def person_last_name(name: str) -> str:
    tokens = [token for token in person_name_tokens(name) if token not in PERSON_SUFFIX_TOKENS]
    return tokens[-1] if tokens else ""


def normalize_relationship_endpoint_name(name: str) -> str:
    normalized = canonicalize_name(transliterate_text(name))
    return normalize_company_suffixes(normalized)
