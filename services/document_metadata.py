"""Deterministic, privacy-minimized metadata for uploaded documents.

Only dates bound to explicit document-level labels are accepted. This keeps a
person's birth date or a role start date from being promoted to dossier
freshness metadata merely because it happens to be the most visible date.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any, Iterable

from config.runtime import DOCUMENT_FRESHNESS_MAX_AGE_DAYS, DocumentSegment


_DATE_TOKEN = r"(?P<date>\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{4}-\d{2}-\d{2})"

_AS_OF_PATTERNS = (
    re.compile(
        rf"\b(?:stichtag|stich\s*-?\s*tag|datenstand|stand\s+der\s+daten)\b"
        rf"[^\d]{{0,32}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:stand|aktuell)\b[^\n\r]{{0,24}}\b(?:am|vom|zum)\b"
        rf"[^\d]{{0,8}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
)

_ISSUED_AT_PATTERNS = (
    re.compile(
        rf"\b(?:auszugsdatum|abfragedatum|erstellt\s+am|date\s+of\s+issue)\b"
        rf"[^\d]{{0,16}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:firmenbuch|handelsregister|oeffentlichkeitsregister|"
        rf"offentlichkeitsregister|commercial\s+register)[^\n\r]{{0,80}}\bauszug\b"
        rf"[^\n\r]{{0,40}}\bvom\b[^\d]{{0,8}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bauszug\b[^\n\r]{{0,40}}\b(?:vom|erstellt\s+am)\b"
        rf"[^\d]{{0,8}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
)

_REGISTRATION_DATE_PATTERNS = (
    re.compile(
        rf"\b(?:eintragungsdatum|datum\s+der\s+eintragung|registration\s+date)\b"
        rf"[^\d]{{0,16}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
)

_REGISTRATION_DATE_SCOPE_BOUNDARY = re.compile(
    r"(?im)^[ \t|:0-9.)-]*(?:angaben\s+zur\s+verwaltung|verwaltung(?:srat)?|"
    r"gescha(?:e|)ftsf(?:ue|u)hrer(?:/in)?|personen|gesellschafter(?:/in)?|revisionsstelle|"
    r"abschlusspr(?:ue|u)fer(?:/in)?|organe?|vertretung|zeichnungsberechtigte|shareholders?|"
    r"management|directors?)\b",
)

_FORMATION_DATE_PATTERNS = (
    re.compile(
        rf"\b(?:errichtungserkl(?:ae|a)rung|gr(?:ue|u)ndungsurkunde|gesellschaftsvertrag|"
        rf"articles\s+of\s+association|deed\s+of\s+formation)\b"
        rf"[^\n\r]{{0,80}}\b(?:vom|am|dated)\b[^\d]{{0,8}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:urkundsdatum|beurkundet\s+am)\b[^\d]{{0,16}}{_DATE_TOKEN}",
        re.IGNORECASE,
    ),
)

_DOCUMENT_KIND_BY_CLASS = {
    "corporate_register_excerpt": "commercial_register_excerpt",
    "partnership_register": "partnership_register_excerpt",
    "formation_deed": "formation_deed",
    "share_capital_table": "share_capital_table",
    "shareholder_list": "shareholder_list",
    "foundation_or_trust_document": "foundation_or_trust_document",
    "organigram_or_structure_chart": "organization_chart",
    "identity_document": "identity_document",
    "generic_unstructured_document": "other",
    "unresolved_corporate_document": "unresolved_corporate_document",
}


def _ascii_search_text(value: str) -> str:
    """Normalize OCR typography while retaining line boundaries for labels."""

    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    return normalized.replace("\u00a0", " ")


def _parse_date_token(value: str) -> date | None:
    token = value.strip()
    formats = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y")
    for date_format in formats:
        try:
            return datetime.strptime(token, date_format).date()
        except ValueError:
            continue
    return None


def _first_labeled_date(text: str, patterns: Iterable[re.Pattern[str]]) -> date | None:
    """Return the first valid calendar date matched by an explicit label."""

    for pattern in patterns:
        for match in pattern.finditer(text):
            parsed = _parse_date_token(match.group("date"))
            if parsed is not None:
                return parsed
    return None


def _document_text(segments: Iterable[DocumentSegment | Any]) -> str:
    """Join request-local text without retaining it in the returned metadata."""

    texts: list[str] = []
    seen: set[tuple[int | None, str]] = set()
    for segment in segments:
        text = str(getattr(segment, "text", "") or "")
        page = getattr(segment, "page", None)
        key = (page, text)
        if not text or key in seen:
            continue
        seen.add(key)
        texts.append(text)
    return _ascii_search_text("\n".join(texts))


def _formation_date_from_source_file(source_file: str | None) -> date | None:
    """Accept filename dates only when the filename itself denotes a deed."""

    normalized = _ascii_search_text(str(source_file or ""))
    if not re.search(
        r"\b(?:errichtungserkl(?:ae|a)rung|gr(?:ue|u)ndungsurkunde|gesellschaftsvertrag|articles)\b",
        normalized,
        re.IGNORECASE,
    ):
        return None
    match = re.search(r"\bvom\s+(?P<date>\d{1,2}[./-]\d{1,2}[./-]\d{4})\b", normalized, re.IGNORECASE)
    return _parse_date_token(match.group("date")) if match else None


def _source_label(document_kind: str, text: str, *, is_historical: bool) -> str:
    if document_kind == "formation_deed":
        return "Formation deed (historical)" if is_historical else "Formation deed"
    if document_kind in {"commercial_register_excerpt", "partnership_register_excerpt"}:
        if re.search(
            r"\b(?:liechtenstein|(?:oe|o)ffentlichkeitsregister|fl-\d{4})\b",
            text,
            re.IGNORECASE,
        ):
            return "Liechtenstein public register excerpt"
        if re.search(r"\b(?:firmenbuch|\bfn\s+\d{3,})\b", text, re.IGNORECASE):
            return "Austrian commercial register excerpt"
        return "Commercial register excerpt"
    return {
        "share_capital_table": "Share-capital table",
        "shareholder_list": "Shareholder list",
        "foundation_or_trust_document": "Foundation or trust document",
        "organization_chart": "Organization chart",
        "identity_document": "Identity document",
        "unresolved_corporate_document": "Unresolved corporate document",
    }.get(document_kind, "Uploaded document")


def build_document_metadata(
    *,
    document_class: str | None,
    segments: Iterable[DocumentSegment | Any],
    source_file: str | None = None,
    today: date | None = None,
    freshness_max_age_days: int | None = None,
) -> dict[str, Any]:
    """Build closed, non-evidentiary metadata from explicit document labels.

    ``today`` and ``freshness_max_age_days`` are injectable for deterministic
    tests. Production uses the local calendar date and the environment-backed
    risk-policy threshold.
    """

    normalized_class = str(document_class or "generic_unstructured_document").strip()
    document_kind = _DOCUMENT_KIND_BY_CLASS.get(normalized_class, normalized_class or "other")
    text = _document_text(segments)
    is_historical = document_kind == "formation_deed"

    issued_at = _first_labeled_date(text, _ISSUED_AT_PATTERNS)
    as_of_date = _first_labeled_date(text, _AS_OF_PATTERNS)
    registration_boundary = _REGISTRATION_DATE_SCOPE_BOUNDARY.search(text)
    registration_scope = (
        text[: registration_boundary.start()]
        if registration_boundary is not None
        else text
    )
    # ``Eintragungsdatum`` is reused for individual officers and roles in
    # register tables. Only the document/subject header may populate this
    # document-level field; later section-local dates remain local evidence.
    registration_date = _first_labeled_date(
        registration_scope,
        _REGISTRATION_DATE_PATTERNS,
    )

    if is_historical:
        deed_date = (
            _first_labeled_date(text, _FORMATION_DATE_PATTERNS)
            or _formation_date_from_source_file(source_file)
        )
        issued_at = issued_at or deed_date
        as_of_date = as_of_date or deed_date
    elif as_of_date is None:
        # A dated official extract describes the register state at issuance;
        # this fallback is intentionally unavailable to arbitrary documents.
        if document_kind in {"commercial_register_excerpt", "partnership_register_excerpt"}:
            as_of_date = issued_at

    reference_date = as_of_date or issued_at
    effective_today = today or date.today()
    threshold = freshness_max_age_days or DOCUMENT_FRESHNESS_MAX_AGE_DAYS
    age_days: int | None = None
    if is_historical:
        freshness_status = "historical"
        if reference_date is not None and reference_date <= effective_today:
            age_days = (effective_today - reference_date).days
    elif reference_date is None:
        freshness_status = "unknown"
    elif reference_date > effective_today:
        freshness_status = "future_dated"
    else:
        age_days = (effective_today - reference_date).days
        freshness_status = "current" if age_days <= threshold else "stale"

    return {
        "document_kind": document_kind,
        "issued_at": issued_at.isoformat() if issued_at else None,
        "as_of_date": as_of_date.isoformat() if as_of_date else None,
        "registration_date": registration_date.isoformat() if registration_date else None,
        "is_historical": is_historical,
        "freshness_status": freshness_status,
        "freshness_age_days": age_days,
        "source_label": _source_label(document_kind, text, is_historical=is_historical),
    }
