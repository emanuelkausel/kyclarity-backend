"""Local deterministic matching between extracted and official company facts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from config.jurisdictions import strip_person_titles
from services.registry.schemas import ExtractedCompanyData, RegistryCompanyData

LEGAL_FORM_ALIASES = {
    "gmbh": "gmbh",
    "gesmbh": "gmbh",
    "gesellschaftmbh": "gmbh",
    "gesellschaftmbh.": "gmbh",
    "gesellschaftm b h": "gmbh",
    "gesellschaft m b h": "gmbh",
}
LEGAL_FORM_TEXT_PATTERNS = (
    (re.compile(r"\bgesellschaft\s*m\s*b\s*h\b", re.I), "gmbh"),
    (re.compile(r"\bgesellschaft\s*m\.?\s*b\.?\s*h\.?\b", re.I), "gmbh"),
    (re.compile(r"\bges\.?\s*m\.?\s*b\.?\s*h\.?\b", re.I), "gmbh"),
    (re.compile(r"\bgesmbh\b", re.I), "gmbh"),
)

# Firmenakte exposes a provider code and a display label as parallel legal-form
# representations. Keep provider-specific aliases out of the generic matcher so
# other registry integrations retain their existing comparison semantics.
FIRMENAKTE_LEGAL_FORM_ALIASES = {
    "gmbh": "gmbh",
    "gesellschaftmitbeschrankterhaftung": "gmbh",
}


@dataclass(frozen=True)
class MatchCandidate:
    registry_company: RegistryCompanyData
    confidence_score: float
    matched_by: str


def _ascii_fold(value: str | None) -> str:
    decomposed = unicodedata.normalize("NFKD", value or "")
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize_registration_number(value: str | None) -> str:
    compact = re.sub(r"[^a-z0-9]", "", _ascii_fold(value).lower())
    if compact.startswith("fn"):
        compact = compact[2:]
    return compact


def normalize_legal_form(value: str | None) -> str:
    compact = re.sub(r"[^a-z0-9]+", "", _ascii_fold(value).lower())
    return LEGAL_FORM_ALIASES.get(compact, compact)


def normalize_firmenakte_legal_form(value: str | None) -> str:
    """Normalize only authoritative Firmenakte legal-form equivalences."""

    normalized = normalize_legal_form(value)
    return FIRMENAKTE_LEGAL_FORM_ALIASES.get(normalized, normalized)


def firmenakte_legal_form_equivalent(
    extracted_value: str | None, *provider_representations: str | None
) -> bool:
    """Match an extracted form against any independently supplied provider form."""

    extracted = normalize_firmenakte_legal_form(extracted_value)
    provider_values = {
        normalize_firmenakte_legal_form(value)
        for value in provider_representations
        if isinstance(value, str) and value.strip()
    }
    return bool(extracted and provider_values and extracted in provider_values)


def normalize_company_name(value: str | None) -> str:
    text = _ascii_fold(value).lower()
    for pattern, replacement in LEGAL_FORM_TEXT_PATTERNS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [normalize_legal_form(token) or token for token in text.split()]
    return " ".join(tokens).strip()


def normalize_location(value: str | None) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", _ascii_fold(value).lower()).split())


def normalize_person_name(value: str | None) -> str:
    stripped = strip_person_titles(value or "")
    compact = re.sub(r"[^a-z0-9\s]", " ", _ascii_fold(stripped).lower())
    return " ".join(compact.split())


def _best_location(extracted: ExtractedCompanyData) -> str:
    return extracted.seat or extracted.address or ""


def _name_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(a=left, b=right).ratio()


def score_registry_candidate(extracted: ExtractedCompanyData, registry_company: RegistryCompanyData) -> MatchCandidate:
    """Score local candidate quality without delegating truth decisions upstream."""

    extracted_reg_no = normalize_registration_number(extracted.registration_number)
    registry_reg_no = normalize_registration_number(registry_company.registration_number)
    if extracted_reg_no and registry_reg_no and extracted_reg_no == registry_reg_no:
        return MatchCandidate(registry_company=registry_company, confidence_score=1.0, matched_by="registration_number")

    name_score = _name_similarity(
        normalize_company_name(extracted.company_name),
        normalize_company_name(registry_company.company_name),
    )
    location_score = _name_similarity(
        normalize_location(_best_location(extracted)),
        normalize_location(registry_company.seat or registry_company.address),
    )
    extracted_legal_form = normalize_legal_form(extracted.legal_form or extracted.company_name)
    registry_legal_form = normalize_legal_form(registry_company.legal_form or registry_company.company_name)
    legal_form_score = 1.0 if extracted_legal_form and extracted_legal_form == registry_legal_form else 0.0

    weighted_score = min(1.0, (name_score * 0.7) + (location_score * 0.2) + (legal_form_score * 0.1))
    return MatchCandidate(registry_company=registry_company, confidence_score=round(weighted_score, 4), matched_by="name_location_legal_form")


def choose_best_match(
    extracted: ExtractedCompanyData,
    registry_companies: list[RegistryCompanyData],
) -> MatchCandidate | None:
    if not registry_companies:
        return None
    ranked = sorted(
        (score_registry_candidate(extracted, candidate) for candidate in registry_companies),
        key=lambda item: item.confidence_score,
        reverse=True,
    )
    best = ranked[0]
    if best.confidence_score < 0.55:
        return None
    if best.matched_by != "registration_number" and len(ranked) > 1:
        second_best = ranked[1]
        # Close scores across multiple candidates are ambiguous enough that the
        # safer behavior is to withhold verification instead of guessing.
        if best.confidence_score >= 0.75 and (best.confidence_score - second_best.confidence_score) < 0.03:
            return None
    return best
