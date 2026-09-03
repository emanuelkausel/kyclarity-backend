"""Central jurisdiction-specific heuristics used across extraction and parsing.

The rest of the codebase should avoid hardcoding country-specific legal forms,
register number formats, or role labels. Adding a new jurisdiction should
mostly be a matter of extending this file.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class JurisdictionProfile:
    """Language and registry hints for one supported jurisdiction."""

    code: str
    name: str
    legal_forms: tuple[str, ...]
    registration_patterns: tuple[str, ...]
    role_terms: tuple[str, ...]
    document_terms: tuple[str, ...]


JURISDICTIONS_CONFIG: dict[str, JurisdictionProfile] = {
    "AT": JurisdictionProfile(
        code="AT",
        name="Austria",
        legal_forms=("gmbh", "gesmbh", "ag", "kg", "og", "privatstiftung", "stiftung"),
        # An Austrian Firmenbuch number always ends in a check letter. Making
        # the suffix mandatory prevents an OCR-corrupted all-digit token from
        # being accepted as a valid identifier merely because it starts with
        # the expected numeric stem.
        registration_patterns=(r"\bFN\s*\d{1,8}\s*[a-z]\b",),
        role_terms=(
            "geschäftsführer",
            "geschaeftsfuehrer",
            "vorstand",
            "aufsichtsrat",
            "gesellschafter",
            "masseverwalter",
            "insolvenzverwalter",
            "stellvertreter",
            "revisionsstelle",
            "stiftungsvorstand",
            "begünstigte",
            "beguenstigte",
        ),
        document_terms=("firmenbuch", "firmenbuchauszug", "wiereg"),
    ),
    "DE": JurisdictionProfile(
        code="DE",
        name="Germany",
        legal_forms=("gmbh", "ag", "kg", "ohg", "e.k.", "ek", "stiftung", "gmbh & co kg"),
        registration_patterns=(r"\bHRB\s*\d+[a-z]?\b", r"\bHRA\s*\d+[a-z]?\b"),
        role_terms=("geschäftsführer", "geschaeftsfuehrer", "vorstand", "aufsichtsrat", "kommanditist", "gesellschafter"),
        document_terms=("handelsregister", "registergericht"),
    ),
    "CH": JurisdictionProfile(
        code="CH",
        name="Switzerland",
        legal_forms=("gmbh", "ag", "stiftung", "verein"),
        registration_patterns=(r"\bCHE[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{3}\b",),
        role_terms=("geschäftsführer", "geschaeftsfuehrer", "verwaltungsrat", "stiftungsrat", "begünstigte", "beguenstigte", "trustee", "beneficiary"),
        document_terms=("handelsregister", "zefix"),
    ),
    "LU": JurisdictionProfile(
        code="LU",
        name="Luxembourg",
        legal_forms=("s.à r.l.", "sarl", "s.a.", "sa", "s.c.a.", "sca", "spf", "fondation"),
        registration_patterns=(r"\bRCS\s+[A-Z]\s*\d+\b",),
        role_terms=("gérant", "gerant", "administrateur", "associé", "associe", "bénéficiaire", "beneficiaire"),
        document_terms=("registre de commerce", "rcs"),
    ),
    "LI": JurisdictionProfile(
        code="LI",
        name="Liechtenstein",
        legal_forms=("anstalt", "stiftung", "ag", "gmbh"),
        registration_patterns=(r"\bFL[-\s]?\d{1,8}(?:\.\d{3}\.\d{3}-\d)?\b",),
        role_terms=("verwaltungsrat", "stiftungsrat", "begünstigte", "beguenstigte", "beneficiary"),
        document_terms=("landesverwaltung", "öffentlichkeitsregister", "oeffentlichkeitsregister"),
    ),
}

# Capital labels and ownership verbs are kept separate from jurisdiction
# profiles because they are reused by both parser-based and LLM-based logic.
CAPITAL_LABEL_PATTERNS = (
    r"stammkapital",
    r"grundkapital",
    r"\bkapital\b",
    r"share capital",
    r"issued capital",
    r"subscribed capital",
    r"paid[\s-]?in capital",
    r"registered capital",
    r"capital social",
    r"capitale sociale",
    r"capital stock",
    r"nominal capital",
    r"capital lib[eé]r[eé]",
)

OWNERSHIP_TERMS = (
    r"\banteil",
    r"\bbeteiligung",
    r"\bgesellschafter",
    r"\bh[aä]lt\b",
    r"\bowns?\b",
    r"\bshareholder\b",
    r"\bstake\b",
    r"\bholding\b",
    r"\bd[eé]tient\b",
    r"\bparticipation\b",
)

PERSON_TITLE_PATTERN = re.compile(
    r"^(?:(?:dr|mag(?:ister)?(?:\s+\(fachhochschule\))?|prof|mr|mrs|ms|mme|mlle|"
    r"herr|frau|ing|dipl\.?-?ing|lic\.? iur\.?)\.?\s+)+",
    re.I,
)


def transliterate_text(text: str | None) -> str:
    raw = (text or "").lower()
    return (
        raw.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )


def all_legal_forms() -> tuple[str, ...]:
    """Return all known legal forms in longest-first order for regex stability."""

    seen: list[str] = []
    for profile in JURISDICTIONS_CONFIG.values():
        for legal_form in profile.legal_forms:
            if legal_form not in seen:
                seen.append(legal_form)
    return tuple(sorted(seen, key=len, reverse=True))


def build_legal_form_pattern() -> re.Pattern[str]:
    """Compile one shared pattern so legal form recognition stays consistent."""

    escaped = [re.escape(value).replace(r"\ ", r"\s+") for value in all_legal_forms()]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.I)


LEGAL_FORM_PATTERN = build_legal_form_pattern()
ATTACHED_LEGAL_FORM_SUFFIXES = tuple(
    sorted(
        {
            transliterated
            for transliterated in (
                re.sub(r"[^a-z0-9]+", "", transliterate_text(form))
                for form in all_legal_forms()
            )
            if len(transliterated) >= 4
        },
        key=len,
        reverse=True,
    )
)
OCR_LEGAL_FORM_VARIANT_PATTERN = re.compile(
    r"(?:gmb(?:h|i|t|it|l|1|r)|gesmb(?:h|i|t|it|l|1|r)|mb(?:h|i|t|it|l|1|r))$",
    re.I,
)

AUSTRIAN_REGISTRATION_NUMBER_PATTERN = re.compile(
    r"\bFN\s*(?P<number>\d{1,8})\s*(?P<suffix>[a-z])\b",
    re.I,
)
AUSTRIAN_REGISTRATION_NUMBER_FULL_PATTERN = re.compile(
    r"^\s*FN\s*(?P<number>\d{1,8})\s*(?P<suffix>[a-z])\s*$",
    re.I,
)


def normalize_austrian_registration_number(value: str | None) -> str | None:
    """Return the canonical FN form only when number and suffix are complete."""

    match = AUSTRIAN_REGISTRATION_NUMBER_FULL_PATTERN.fullmatch(value or "")
    if not match:
        return None
    return f"FN {match.group('number')} {match.group('suffix').lower()}"


def strip_person_titles(name: str | None) -> str:
    value = name or ""
    cleaned = PERSON_TITLE_PATTERN.sub("", value).strip(" ,")
    return cleaned


def normalize_person_display_name(name: str | None) -> str:
    """Normalize title-free all-caps register tokens for public display."""

    stripped = strip_person_titles(name)
    tokens = [
        token.title() if len(token) > 1 and token.isupper() else token
        for token in stripped.split()
    ]
    return " ".join(tokens).strip(" ,")


def detect_legal_form(text: str | None) -> str | None:
    if not text:
        return None
    match = LEGAL_FORM_PATTERN.search(text)
    if match:
        return match.group(0)

    # OCR-heavy register scans often glue the legal form to the company stem
    # ("FilmGesmbH") or flip the final suffix character ("Gmbit", "GesmbR").
    # Recognize those narrow end-of-token variants so company/person typing does
    # not collapse on scanned shareholder rows.
    tokens = [
        re.sub(r"[^a-z0-9]+", "", transliterate_text(part))
        for part in re.split(r"\s+", text)
        if part
    ]
    for token in tokens:
        if len(token) < 4:
            continue
        variant_match = OCR_LEGAL_FORM_VARIANT_PATTERN.search(token)
        if variant_match:
            variant = variant_match.group(0).lower()
            if variant.startswith("gesmb"):
                return "gesmbh"
            if variant.startswith("gmb") or variant.startswith("mb"):
                return "gmbh"
        for suffix in ATTACHED_LEGAL_FORM_SUFFIXES:
            if token.endswith(suffix) and len(token) > len(suffix):
                return suffix
    return None


def extract_registration_number_with_jurisdiction(text: str | None) -> tuple[str | None, str | None]:
    compact = text or ""
    for profile in JURISDICTIONS_CONFIG.values():
        for pattern in profile.registration_patterns:
            match = re.search(pattern, compact, re.I)
            if match:
                matched_value = re.sub(r"\s+", " ", match.group(0)).strip()
                if profile.code == "AT":
                    # Normalize spacing/case only after the strict full-value
                    # validation above. Never repair a digit into the required
                    # suffix letter without unambiguous source evidence.
                    normalized = normalize_austrian_registration_number(matched_value)
                    if normalized is None:
                        continue
                    return normalized, profile.name
                return matched_value, profile.name
    return None, None


def infer_jurisdiction(*texts: str | None) -> str | None:
    """Infer jurisdiction from register numbers first, then softer document hints."""

    for text in texts:
        reg_number, jurisdiction = extract_registration_number_with_jurisdiction(text)
        if reg_number and jurisdiction:
            return jurisdiction
    haystack = " ".join(part for part in texts if part).lower()
    legal_form = detect_legal_form(haystack)
    if legal_form:
        for profile in JURISDICTIONS_CONFIG.values():
            if legal_form.lower() in {value.lower() for value in profile.legal_forms}:
                return profile.name
    for profile in JURISDICTIONS_CONFIG.values():
        if any(re.search(r"\b" + re.escape(term) + r"\b", haystack, re.I) for term in profile.document_terms):
            return profile.name
        if any(term.lower() in haystack for term in profile.legal_forms):
            return profile.name
    return None
