"""Shared deterministic role-pattern helpers for ownership graphs."""

from __future__ import annotations

import re

from domain.normalization import normalize_whitespace

PARTNERSHIP_LEGAL_FORM_PATTERN = re.compile(
    r"\b("
    r"gmbh\s*&\s*co\s*kg|"
    r"kommanditgesellschaft|"
    r"kommanditist(?:/in|in)?|"
    r"komplement(?:aer|[aä])r?(?:in)?|"
    r"unbeschr(?:aenkt|[aä]nkt)\s+haftende(?:/r)?\s+gesellschafter(?:/in)?|"
    r"offene\s+gesellschaft|"
    r"offene\s+handelsgesellschaft|"
    r"\bkg\b|"
    r"\bog\b|"
    r"\bohg\b|"
    r"limited\s+partnership|"
    r"general\s+partner|"
    r"limited\s+partner"
    r")\b",
    re.I,
)

PARTNERSHIP_LIMITED_PARTNER_PATTERN = re.compile(
    r"\b(kommanditist(?:/in|in)?|limited\s+partner|haftsumme)\b",
    re.I,
)

PARTNERSHIP_GENERAL_PARTNER_PATTERN = re.compile(
    r"\b(komplement(?:aer|[aä])r?(?:in)?|general\s+partner|unbeschr(?:aenkt|[aä]nkt)\s+haftende(?:/r)?\s+gesellschafter(?:/in)?)\b",
    re.I,
)


def partnership_role_from_evidence(evidence_text: str | None) -> str | None:
    evidence = normalize_whitespace(evidence_text or "")
    if not evidence:
        return None
    if PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(evidence):
        return "limited_partner_of"
    if PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(evidence):
        return "general_partner_of"
    return None
