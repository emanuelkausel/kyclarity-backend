"""Pure normalization helpers shared across extraction and graph logic."""

from __future__ import annotations

import difflib
import re
import unicodedata

from config.jurisdictions import strip_person_titles
from config.runtime import COMPANY_SUFFIX_PATTERN, CONFIDENCE_ORDER, PERSON_SUFFIX_TOKENS

GERMAN_NUMBER_WORDS: dict[str, str] = {
    "1": "eins",
    "2": "zwei",
    "3": "drei",
    "4": "vier",
    "5": "fuenf",
    "6": "sechs",
    "7": "sieben",
    "8": "acht",
    "9": "neun",
    "10": "zehn",
    "11": "elf",
    "12": "zwoelf",
    "13": "dreizehn",
    "14": "vierzehn",
    "15": "fuenfzehn",
    "16": "sechzehn",
    "17": "siebzehn",
    "18": "achtzehn",
    "19": "neunzehn",
    "20": "zwanzig",
    "21": "einundzwanzig",
    "22": "zweiundzwanzig",
    "23": "dreiundzwanzig",
    "24": "vierundzwanzig",
    "25": "fuenfundzwanzig",
    "26": "sechsundzwanzig",
    "27": "siebenundzwanzig",
    "28": "achtundzwanzig",
    "29": "neunundzwanzig",
    "30": "dreissig",
}
GERMAN_NUMBER_DIGITS = {word: digit for digit, word in GERMAN_NUMBER_WORDS.items()}
COMPANY_TOKEN_ABBREVIATIONS = {
    "bet": "beteiligungen",
    "beteil": "beteiligungen",
    "beteilig": "beteiligungen",
    "beteiligg": "beteiligungen",
    "beteiligungs": "beteiligungen",
    "proj": "projekt",
    "projektentw": "projektentwicklung",
    "verw": "verwaltung",
}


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


def normalize_company_display_name(name: str) -> str:
    """Repair common OCR company-suffix drift without guessing the company stem.

    Register scans frequently preserve the company stem but damage only the
    legal-form suffix or insert punctuation right before it. We normalize only
    these narrow end-of-name artifacts so the public payload keeps the original
    company wording while remaining stable enough for UI display and matching.
    """

    normalized = normalize_whitespace(name)
    if not normalized:
        return normalized

    normalized = re.sub(
        r"(?i)(?<=\w)\.\s+(?=(gmbh|gesmbh|ag|kg|og|ohg|mbh)\b)",
        " ",
        normalized,
    )
    normalized = re.sub(r"(?i)\bGmb(?:i|it|t|l|1|r)\b", "GmbH", normalized)
    normalized = re.sub(r"(?i)\bGesmb(?:i|it|t|l|1|r)\b", "GesmbH", normalized)
    normalized = re.sub(r"(?i)\bMB(?:i|it|t|l|1|r)\b", "MBH", normalized)
    return normalize_whitespace(normalized)


def company_matching_aliases(name: str) -> set[str]:
    """Build conservative company aliases for abbreviations and chart shorthand.

    We normalize only narrow, high-frequency chart abbreviations and number
    variants so deterministic dedupe/resolution can bridge forms like
    "SN Bet. Holding AG" and "Virtus 27 Bet. GmbH" to their fuller names
    without broad fuzzy guessing.
    """

    base = normalize_company_suffixes(
        canonicalize_name(transliterate_text(normalize_company_display_name(name)))
    )
    tokens = [token for token in base.split() if token]
    if not tokens:
        return set()

    aliases = {base}
    expanded_tokens = [COMPANY_TOKEN_ABBREVIATIONS.get(token, token) for token in tokens]
    aliases.add(" ".join(expanded_tokens).strip())

    number_expanded = [GERMAN_NUMBER_WORDS.get(token, token) for token in expanded_tokens]
    aliases.add(" ".join(number_expanded).strip())

    digit_collapsed = [GERMAN_NUMBER_DIGITS.get(token, token) for token in expanded_tokens]
    aliases.add(" ".join(digit_collapsed).strip())

    return {normalize_whitespace(alias) for alias in aliases if normalize_whitespace(alias)}


def normalize_person_name(name: str) -> str:
    normalized = transliterate_text(strip_person_titles(name))
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalize_whitespace(normalized)
    return normalized


def person_name_tokens(name: str) -> list[str]:
    return [token for token in normalize_person_name(name).split() if token]


def company_core_name(name: str) -> str:
    aliases = company_matching_aliases(name)
    return max(aliases, key=len) if aliases else normalize_company_suffixes(name)


def person_core_name(name: str) -> str:
    tokens = person_name_tokens(name)
    if len(tokens) >= 3 and len(tokens[1]) == 1:
        tokens = [tokens[0], *tokens[2:]]
    return " ".join(tokens)


def person_last_name(name: str) -> str:
    tokens = [token for token in person_name_tokens(name) if token not in PERSON_SUFFIX_TOKENS]
    return tokens[-1] if tokens else ""


def normalize_relationship_endpoint_name(name: str) -> str:
    normalized = canonicalize_name(transliterate_text(normalize_company_display_name(name)))
    return normalize_company_suffixes(normalized)


def tokens_match_loosely(left: str, right: str, *, min_ratio: float = 0.84) -> bool:
    """Treat minor OCR/LLM spelling drift as the same token when still close.

    Register excerpts frequently flip one letter in surnames or company stems
    (for example "Ofner/Offner" or "Film/Firm"). The threshold stays fairly
    high so we only absorb small transcription noise rather than broad guesses.
    """

    left_normalized = normalize_whitespace(transliterate_text(left))
    right_normalized = normalize_whitespace(transliterate_text(right))
    if not left_normalized or not right_normalized:
        return False
    if left_normalized == right_normalized:
        return True
    if len(left_normalized) < 4 or len(right_normalized) < 4:
        return False
    return difflib.SequenceMatcher(None, left_normalized, right_normalized).ratio() >= min_ratio


def tokens_contained_loosely(needle_tokens: list[str], haystack_tokens: list[str]) -> bool:
    """Check whether every relevant token is present, allowing small OCR drift."""

    filtered_needles = [token for token in needle_tokens if len(token) > 1]
    filtered_haystack = [token for token in haystack_tokens if len(token) > 1]
    if not filtered_needles or not filtered_haystack:
        return False
    for needle in filtered_needles:
        if any(candidate == needle or tokens_match_loosely(candidate, needle) for candidate in filtered_haystack):
            continue
        return False
    return True
