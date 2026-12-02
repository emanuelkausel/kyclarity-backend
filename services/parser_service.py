"""Deterministic parser-first helpers for register-style ownership documents.

This module keeps line-oriented parsing, share-capital parsing, and evidence
fallback recovery together so HTTP/job orchestration can stay out of the
document-shape details.
"""

from __future__ import annotations

from datetime import date
import re
import uuid
from typing import Any

from config.jurisdictions import (
    AUSTRIAN_REGISTRATION_NUMBER_PATTERN,
    detect_legal_form,
    extract_registration_number_with_jurisdiction,
    infer_jurisdiction,
    normalize_austrian_registration_number,
    normalize_person_display_name,
    strip_person_titles,
)
from config.runtime import DocumentSegment, ParsedMoneyAmount
from domain.normalization import (
    canonicalize_name,
    company_matching_aliases,
    normalize_company_display_name,
    normalize_whitespace,
    tokens_contained_loosely,
    tokens_match_loosely,
    transliterate_text,
)
from parsers import share_capital as share_capital_parser
from parsers.corporate_sections import explicit_company_claim_is_bound_to_subject
from schemas import Entity, FinalUBOResult, Relationship


def extract_ownership_row_hints(text: str) -> list[str]:
    hints: list[str] = []
    patterns = [
        r"\b.+?\b(?:owns?|holds?|h[aä]lt|detient|détient)\s+\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)\s+(?:of\s+)?\b.+",
        r"\b.+?\bis\s+\d{1,3}(?:[.,]\d+)?\s*(?:%|percent)\s+owned by\b.+",
        r"\b(?:shareholder|gesellschafter|participation)\b.{0,40}\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)",
        r".+\|\s*\d{1,3}(?:[.,]\d+)?\s*%\s*(?:\|.+)?",
    ]
    for line in text.splitlines():
        compact = normalize_whitespace(line)
        if not compact:
            continue
        if any(re.search(pattern, compact, re.IGNORECASE) for pattern in patterns):
            hints.append(compact)
    return hints


def has_register_ownership_markers(text: str | None) -> bool:
    compact = normalize_whitespace(text or "")
    if not compact:
        return False
    patterns = (
        r"\bgesellschafter\b",
        r"\bstammeinlage\b",
        r"\bstammkapital\b",
        r"\banteil(?:e|s)?\b",
        r"\bbeteiligung(?:en)?\b",
        r"\bshareholder(?:s)?\b",
        r"\bcapital contribution\b",
        r"\bowned by\b",
        r"\bholding(?:s)?\b",
        r"\bFN\s*\d+\b",
    )
    return any(re.search(pattern, compact, re.I) for pattern in patterns)


def normalize_ownership_percent(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if 0 <= numeric <= 100 else None

    text = normalize_whitespace(str(value)).lower()
    if not text:
        return None
    if any(token in text for token in ("eur", "€", "usd", "chf")):
        return None
    text = text.replace("o/o", "%").replace("°/o", "%")
    text = re.sub(r"percent(age)?|prozent", "%", text)
    has_percent_marker = "%" in text
    text = re.sub(r"(?<=\d)\s*[,;]\s*(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*%\s*", "%", text)
    if not has_percent_marker and not re.fullmatch(r"\d{1,3}(?:[.,]\d{1,4})?", text):
        return None
    match = re.search(r"(\d{1,3}(?:\.\d{1,3})?)\s*%?", text)
    if not match:
        return None
    try:
        numeric = float(match.group(1))
    except ValueError:
        return None
    if not 0 <= numeric <= 100:
        return None
    return numeric


def detect_currency(value: str | None) -> str | None:
    return share_capital_parser.detect_currency(value)


def _parse_localized_number(raw_number: str) -> float | None:
    candidate = normalize_whitespace(raw_number).replace(" ", "").replace("'", "").replace("’", "")
    if not candidate:
        return None
    last_dot = candidate.rfind(".")
    last_comma = candidate.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        if last_dot > last_comma:
            decimal_sep = "."
            thousands_sep = ","
        else:
            decimal_sep = ","
            thousands_sep = "."
        normalized = candidate.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif "," in candidate:
        suffix = candidate.split(",")[-1]
        normalized = candidate.replace(",", ".") if len(suffix) == 2 else candidate.replace(",", "")
    elif "." in candidate:
        suffix = candidate.split(".")[-1]
        normalized = candidate if len(suffix) == 2 else candidate.replace(".", "")
    else:
        normalized = candidate
    try:
        numeric = float(normalized)
    except ValueError:
        return None
    return numeric if numeric > 0 else None


def parse_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    parsed = share_capital_parser.parse_money_amount(value)
    if not parsed:
        return None
    return ParsedMoneyAmount(
        amount=share_capital_parser.decimal_to_float(parsed.amount),
        currency=parsed.currency,
        raw_text=parsed.raw_text,
    )


def extract_money_amount_candidates(value: str | None) -> list[ParsedMoneyAmount]:
    return [
        parsed
        for candidate in share_capital_parser.extract_money_amount_candidates(value)
        if (parsed := parse_money_amount(candidate.raw_text)) is not None
    ]


def select_best_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    return parse_money_amount(value)


def parse_euro_amount(value: str | None) -> float | None:
    parsed = select_best_money_amount(value)
    return parsed.amount if parsed else None


def is_total_line(text: str) -> bool:
    return share_capital_parser.is_total_line(text)


def looks_like_contribution_header(text: str) -> bool:
    return share_capital_parser.looks_like_contribution_header(text)


def looks_like_capital_line(text: str) -> bool:
    return share_capital_parser.looks_like_capital_line(text)


def normalize_shareholder_name_candidate(text: str) -> str:
    return share_capital_parser.normalize_shareholder_name_candidate(text)


def looks_like_shareholder_name_line(text: str) -> bool:
    return share_capital_parser.looks_like_shareholder_name_line(text)


def extract_inline_percentage(text: str | None) -> float | None:
    return normalize_ownership_percent(text)


def strip_person_birth_details(name: str) -> str:
    return share_capital_parser.strip_person_birth_details(name)


def extract_registration_number(text: str) -> str | None:
    registration_number, _ = extract_registration_number_with_jurisdiction(text)
    return registration_number


def _austrian_registration_evidence_is_malformed(text: str | None) -> bool:
    """Detect an FN-like token that lacks the mandatory final check letter."""

    compact = normalize_whitespace(text or "")
    if not re.search(r"\bFN\s*\d", compact, re.I):
        return False
    return AUSTRIAN_REGISTRATION_NUMBER_PATTERN.search(compact) is None


def _extract_subject_registration_details(text: str | None) -> tuple[str | None, bool]:
    """Read the subject FN only from the register header before ``FIRMA``.

    Austrian extracts can contain many historical and shareholder FNs after
    the subject block. If the header FN is malformed, falling through to the
    first later valid number would silently assign another company's identity
    to the subject.
    """

    raw = text or ""
    firma_match = re.search(r"(?:^|\n)\s*(?:\d+\s+)?FIRMA\b", raw, re.I)
    if firma_match is None:
        firma_match = re.search(r"\bFIRMA\b", raw, re.I)
    header_scope = raw[: firma_match.start()] if firma_match else raw[:800]
    registration = extract_registration_number(header_scope)
    malformed = _austrian_registration_evidence_is_malformed(header_scope)
    return registration, malformed


def _parse_identity_date(value: str) -> str | None:
    if not re.fullmatch(r"\d{6,8}", value or ""):
        return None
    if len(value) == 8:
        return f"{value[0:4]}-{value[4:6]}-{value[6:8]}"
    year = int(value[0:2])
    century = 1900 if year >= 40 else 2000
    return f"{century + year:04d}-{value[2:4]}-{value[4:6]}"


def _clean_identity_name_component(value: str | None) -> str:
    cleaned = normalize_whitespace(re.sub(r"[^A-ZÄÖÜ< -]", "", (value or "").upper()).replace("<", " "))
    tokens = [token for token in cleaned.split() if token]
    long_tokens = [token for token in tokens if len(token) > 1]
    return normalize_whitespace(" ".join(long_tokens or tokens))


IDENTITY_NAME_STOPWORDS = {
    "PASSPORT",
    "REISEPASS",
    "PASS",
    "PASSPORTNO",
    "PASSPORTNR",
    "PASSNR",
    "NO",
    "NR",
    "IDENTITY",
    "CARD",
    "PERSONALAUSWEIS",
    "AUSTRIA",
    "AUT",
    "OSTERREICH",
    "OESTERREICH",
    "REPUBLIC",
    "OF",
    "MAGISTRAT",
    "WIEN",
}


def _is_plausible_identity_visible_name(candidate: str) -> bool:
    tokens = [token for token in normalize_whitespace(candidate).split() if token]
    if len(tokens) < 2 or len(tokens) > 4:
        return False
    if any(any(char.isdigit() for char in token) for token in tokens):
        return False
    return not any(token in IDENTITY_NAME_STOPWORDS for token in tokens)


def _looks_like_suspicious_identity_name_token(token: str) -> bool:
    normalized = normalize_whitespace(token).upper()
    if len(normalized) < 8:
        return False
    if any(char.isdigit() for char in normalized):
        return True
    unique_chars = {char for char in normalized if char.isalpha()}
    if len(unique_chars) <= 5:
        return True
    if re.search(r"([A-Z]{2,4}).*\1.*\1", normalized):
        return True
    vowels = sum(1 for char in normalized if char in {"A", "E", "I", "O", "U", "Y"})
    consonants = sum(1 for char in normalized if char.isalpha() and char not in {"A", "E", "I", "O", "U", "Y"})
    if vowels == 0 or consonants == 0:
        return True
    return False


def _filter_suspicious_identity_name_tokens(value: str | None) -> str:
    tokens = [token for token in normalize_whitespace(value or "").split() if token]
    if len(tokens) <= 1:
        return normalize_whitespace(value or "")
    filtered = [tokens[0]]
    filtered.extend(token for token in tokens[1:] if not _looks_like_suspicious_identity_name_token(token))
    return normalize_whitespace(" ".join(filtered))


def _extract_identity_visible_name_candidates(segments: list[DocumentSegment]) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        for raw_line in segment.text.splitlines():
            line = normalize_whitespace(raw_line.upper())
            if not line:
                continue
            line = re.sub(r"\bP<[A-Z<]{10,}\b.*$", "", line)
            line = re.sub(r"\b[A-Z]\d{7,8}<\d?[A-Z]{3}\d{6}.*$", "", line)
            line = re.sub(
                r"\b(?:PASS[-\s]?NR|PASSPORT\s+NO|REISEPASS|PASSPORT)\.?\s*[A-Z]?\s*\d{6,8}\b",
                "",
                line,
                flags=re.I,
            )
            line = re.sub(r"\b(?:OSTERREICH|ÖSTERREICH|OESTERREICH|AUSTRIA|AUT)\b$", "", line, flags=re.I)
            line = normalize_whitespace(line)
            if not line:
                continue
            for match in re.finditer(r"\b([A-ZÄÖÜ][A-ZÄÖÜ' -]{1,})(?:\s+[A-ZÄÖÜ][A-ZÄÖÜ' -]{1,}){1,3}\b", line):
                candidate = normalize_whitespace(match.group(0))
                if not _is_plausible_identity_visible_name(candidate):
                    continue
                if candidate not in seen:
                    seen.add(candidate)
                    candidates.append(candidate)
    return candidates


def extract_identity_visible_name_candidates_from_text(text: str) -> list[str]:
    """Recover clean visible passport/ID name lines from OCR text.

    This intentionally avoids broad guessing. We only surface short, plausible
    all-caps holder names so later payload assembly can prefer those over noisy
    MRZ-derived strings when both clearly refer to the same person.
    """

    return _extract_identity_visible_name_candidates(
        [DocumentSegment(source_file="", page=1, text=text)]
    )


def _choose_identity_person_name(
    *,
    mrz_name: str | None,
    visible_candidates: list[str],
    surname: str | None,
    given_names: str | None,
) -> str | None:
    if not mrz_name and not visible_candidates:
        return None

    if not visible_candidates:
        return mrz_name

    visible_candidates = sorted(
        visible_candidates,
        key=lambda candidate: (len(candidate.split()), len(candidate)),
    )

    if not mrz_name:
        return visible_candidates[0]

    mrz_tokens = canonicalize_name(mrz_name).split()
    for candidate in visible_candidates:
        candidate_tokens = canonicalize_name(candidate).split()
        if len(candidate_tokens) < 2:
            continue
        if not tokens_contained_loosely(candidate_tokens, mrz_tokens):
            continue
        # Prefer the shorter visible name when it is a clean subset of the
        # MRZ-derived name. This avoids promoting OCR garbage from noisy MRZ
        # fragments into the public holder name.
        if len(candidate_tokens) < len(mrz_tokens):
            return candidate

    if surname and given_names:
        surname_token = canonicalize_name(surname).split()
        given_tokens = canonicalize_name(given_names).split()
        for candidate in visible_candidates:
            candidate_tokens = canonicalize_name(candidate).split()
            if not tokens_contained_loosely(surname_token, candidate_tokens):
                continue
            if not any(tokens_contained_loosely([token], candidate_tokens) for token in given_tokens):
                continue
            return candidate

    return mrz_name


def refine_identity_person_name_from_evidence(name: str | None, evidence_text: str | None) -> str | None:
    """Prefer a cleaner visible holder name over a noisier identity-name variant.

    Passport OCR often contains both a human-readable name line and a damaged
    MRZ-derived version with garbage middle tokens. We only replace the current
    value when the visible candidate is a shorter compatible subset, so weak
    evidence cannot silently rewrite identity holder names.
    """

    current_name = normalize_whitespace(name or "")
    evidence = evidence_text or ""
    if not current_name or not evidence:
        return current_name or None

    current_tokens = canonicalize_name(current_name).split()
    if len(current_tokens) < 2:
        return current_name

    for candidate in sorted(
        extract_identity_visible_name_candidates_from_text(evidence),
        key=lambda value: (len(value.split()), len(value)),
    ):
        candidate_tokens = canonicalize_name(candidate).split()
        if len(candidate_tokens) < 2 or len(candidate_tokens) >= len(current_tokens):
            continue
        if tokens_contained_loosely(candidate_tokens, current_tokens):
            return candidate
    return current_name


def parse_identity_document_entities(segments: list[DocumentSegment]) -> list[Entity]:
    """Recover basic passport/ID facts deterministically from OCR and MRZ text.

    Identity documents are privacy-sensitive and do not belong in the UBO
    graph. We therefore keep the parser narrow: extract only the document shell
    plus the primary holder, and avoid broad fallback heuristics.
    """

    full_text = normalize_whitespace("\n".join(segment.text for segment in segments if segment.text))
    if not full_text:
        return []

    mrz_name_match = re.search(r"P<(?P<nationality>[A-Z]{3})(?P<surname>[A-Z<]+?)<<(?P<given>[A-Z<]+)", full_text)
    surname = given_names = None
    nationality_code = None
    if mrz_name_match:
        nationality_code = mrz_name_match.group("nationality")
        surname = _clean_identity_name_component(mrz_name_match.group("surname"))
        given_names = _filter_suspicious_identity_name_tokens(
            _clean_identity_name_component(mrz_name_match.group("given"))
        )

    person_name_match = re.search(r"\b([A-ZÄÖÜ][A-ZÄÖÜ' -]{2,})\b", full_text)
    mrz_person_name = normalize_whitespace(" ".join(part for part in [given_names, surname] if part))
    visible_name_candidates = _extract_identity_visible_name_candidates(segments)
    person_name = _choose_identity_person_name(
        mrz_name=mrz_person_name or None,
        visible_candidates=visible_name_candidates,
        surname=surname,
        given_names=given_names,
    )
    if not person_name and person_name_match:
        person_name = normalize_whitespace(person_name_match.group(1))
    if not person_name:
        return []

    explicit_number_match = re.search(
        r"\b(?:pass[-\s]?nr|passport\s+no)\.?\s*([A-Z]\s*\d{6,8})\b",
        full_text,
        re.I,
    )
    document_number = None
    if explicit_number_match:
        document_number = normalize_whitespace(explicit_number_match.group(1)).replace(" ", "")
    else:
        mrz_number_match = re.search(r"\b([A-Z]\d{7,8})<.[A-Z]{3}\d{6}", full_text)
        if mrz_number_match:
            document_number = mrz_number_match.group(1)

    mrz_birth_match = re.search(
        r"\b[A-Z]\d{7,8}<\d?[A-Z]{3}(?P<birth>\d{6})\d[MFX<](?P<expiry>\d{6})",
        full_text,
    )
    birth_date = _parse_identity_date(mrz_birth_match.group("birth")) if mrz_birth_match else None
    expiry_date = _parse_identity_date(mrz_birth_match.group("expiry")) if mrz_birth_match else None
    if birth_date:
        display_person_name = f"{person_name}, geb. {birth_date[8:10]}.{birth_date[5:7]}.{birth_date[0:4]}"
    else:
        display_person_name = person_name

    authority_match = re.search(r"\b(MAGISTRAT [A-Z0-9/ -]+WIEN)\b", full_text, re.I)
    authority = normalize_whitespace(authority_match.group(1)) if authority_match else None
    jurisdiction = "AUT" if nationality_code == "AUT" or re.search(r"\bösterreich|osterreich|aut\b", full_text, re.I) else None

    primary_segment = next((segment for segment in segments if segment.text), None)
    source_file = primary_segment.source_file if primary_segment else None
    page = primary_segment.page if primary_segment else None
    source_document_id = getattr(primary_segment, "source_document_id", None)
    extraction_method = getattr(primary_segment, "extraction_method", None) or "deterministic_parser"
    evidence_text = full_text[:1200]

    entities = [
        build_parser_entity(
            name=display_person_name,
            evidence_text=evidence_text,
            source_file=source_file,
            page=page,
            source_document_id=source_document_id,
            extraction_method=extraction_method,
            entity_type="person",
            jurisdiction=jurisdiction,
        )
    ]
    document_label = f"{'Austrian ' if jurisdiction == 'AUT' else ''}Passport {document_number}".strip() if document_number else "Passport"
    document_payload = build_parser_entity(
        name=document_label,
        evidence_text=evidence_text,
        source_file=source_file,
        page=page,
        source_document_id=source_document_id,
        extraction_method=extraction_method,
        entity_type="document",
        registration_number=document_number,
        jurisdiction=jurisdiction,
    ).model_copy(deep=True)
    if authority:
        document_payload = document_payload.model_copy(
            update={"address": authority}
        )
    entities.append(document_payload)
    if expiry_date:
        # Keep expiry visible in the document display name without changing the
        # public schema. This makes passport extracts materially more useful
        # than a bare document number in the current frontend.
        entities[-1] = entities[-1].model_copy(
            update={"name": f"{document_label}, exp. {expiry_date[8:10]}.{expiry_date[5:7]}.{expiry_date[0:4]}"}
        )
    return entities


def detect_entity_jurisdiction(entity: Entity) -> str | None:
    return entity.jurisdiction or infer_jurisdiction(entity.registration_number, entity.name, entity.evidence_text)


def extract_share_capital(segments: list[DocumentSegment]) -> tuple[float | None, str | None]:
    result = share_capital_parser.extract_share_capital_details(segments)
    return share_capital_parser.decimal_to_float(result.amount), result.evidence_text


AUSTRIAN_PERSON_REGISTRY_START = re.compile(r"\bPERSONEN\b")
AUSTRIAN_PERSON_REGISTRY_HISTORY_BOUNDARY = re.compile(
    r"^(?:\d+\s+)?(?:VOLLZUGS(?:ÜBERSICHT|UEBERSICHT)|HISTORIE|REGISTERHISTORIE|"
    r"HISTORY|HISTORISCHE\s+(?:EINTRÄGE|EINTRAEGE|DATEN|ANGABEN)|"
    r"HISTORICAL\s+(?:ENTRIES|DATA|INFORMATION)|FRÜHERE\s+EINTRÄGE|"
    r"FRUEHERE\s+EINTRAEGE|GELÖSCHTE\s+EINTRÄGE|GELOESCHTE\s+EINTRAEGE|"
    r"LÖSCHUNGEN|LOESCHUNGEN)\b",
    re.I,
)
AUSTRIAN_PERSON_REGISTRY_STOP = re.compile(
    r"^(?:\d+\s+)?(?:VOLLZUGS(?:ÜBERSICHT|UEBERSICHT)|STICHTAG|"
    r"GERICHTSGEBÜHR|GERICHTSGEBUEHR|FIRMENBUCH\s+ABGEFRAGT|INFORMATION\s+DER|"
    r"FIRMA|RECHTSFORM|SITZ|GESCHÄFTSANSCHRIFT|GESCHAEFTSANSCHRIFT|"
    r"GESCHÄFTSFÜHRER|GESCHAEFTSFUEHRER|VERWALTUNGSRAT|REVISIONSSTELLE|"
    r"GESELLSCHAFTER(?:/IN)?|STAMMKAPITAL|KAPITAL|INSOLVENZ|AUFLÖSUNG|AUFLOESUNG|"
    r"ZWECK|VERTRETUNGSBEFUGNIS)\b",
    re.I,
)
AUSTRIAN_PERSON_REGISTRY_ROW = re.compile(
    r"^[|;:©\s]*(?:\d{1,2}[.)]?\s+)?(?P<label>[A-Z])(?P=label)?[.)]?\s+(?P<tail>.+)$",
)
AUSTRIAN_PERSON_REGISTRY_FN = re.compile(
    r"\b(?:FN|EN)\s*(?P<number>\d{1,8})\s*(?P<suffix>[a-z])\b",
    re.I,
)
AUSTRIAN_PERSON_REGISTRY_PAGE_FN_CONTINUATION = re.compile(
    r"^(?:\d{1,3}\s*)?\(?\s*(?:FN|EN)\s*\d{1,8}\s*[a-z]\s*\)?\s*$",
    re.I,
)
TRUSTED_PERSON_REGISTRY_ROW_LABEL_METHODS = {
    "ocr_person_registry_psm6",
    "ocr_person_registry_psm6_alt",
}


def _austrian_person_registry_row_label(value: str | None) -> str | None:
    """Return one explicit Austrian row marker without guessing a missing one."""

    match = AUSTRIAN_PERSON_REGISTRY_ROW.match(normalize_whitespace(value or ""))
    return match.group("label").upper() if match else None


def _company_names_are_close_ocr_variants(left: str, right: str) -> bool:
    """Accept only small OCR drift across otherwise matching company cores."""

    for left_alias in company_matching_aliases(left):
        left_tokens = [token for token in left_alias.split() if len(token) >= 4]
        if not left_tokens:
            continue
        for right_alias in company_matching_aliases(right):
            right_tokens = [token for token in right_alias.split() if len(token) >= 4]
            if not right_tokens:
                continue
            contained = tokens_contained_loosely(
                left_tokens,
                right_tokens,
            ) or tokens_contained_loosely(right_tokens, left_tokens)
            if contained and tokens_match_loosely(
                left_alias,
                right_alias,
                min_ratio=0.92,
            ):
                return True
    return False


def parse_austrian_person_registry_entries(
    segments: list[DocumentSegment],
) -> list[dict[str, Any]]:
    """Recover company FNs only from their bounded ``PERSONEN`` row.

    Austrian contribution tables carry economic facts, while the later
    ``PERSONEN`` section carries identities.  Joining the two through exact
    document-local company aliases avoids borrowing the subject FN or a
    neighbouring person's metadata.
    """

    recovered: list[dict[str, Any]] = []
    current_scope: tuple[str | None, str | None] | None = None
    section_active = False
    current_row: dict[str, Any] | None = None
    historical_document_scopes: set[tuple[str | None, str | None]] = set()

    def flush_row() -> None:
        nonlocal current_row
        if current_row is None:
            return
        tail = normalize_whitespace(current_row["tail"])
        candidate_name = re.split(r"\bFN\s*\d", tail, maxsplit=1, flags=re.I)[0]
        candidate_name = normalize_company_display_name(
            strip_registry_enumerator(candidate_name, allow_alpha_marker=False).strip(" ,;:()-")
        )
        evidence_text = normalize_whitespace(" ".join(current_row["lines"]))
        registrations = {
            f"FN {match.group('number')} {match.group('suffix').lower()}"
            for match in AUSTRIAN_PERSON_REGISTRY_FN.finditer(evidence_text)
        }
        if detect_legal_form(candidate_name) and len(registrations) == 1:
            recovered.append(
                {
                    "name": candidate_name,
                    "registration_number": next(iter(registrations)),
                    "row_label": current_row["row_label"],
                    "source_document_id": current_row["source_document_id"],
                    "source_file": current_row["source_file"],
                    # A company name can begin at the bottom of one scan page
                    # while its FN continues on the next. Attribute the
                    # recovered identifier to the page that actually shows it.
                    "page": current_row.get("registration_page")
                    or current_row["page"],
                    "evidence_text": evidence_text[:800],
                    "extraction_method": current_row["extraction_method"],
                }
            )
        current_row = None

    for segment in segments:
        scope = (getattr(segment, "source_document_id", None), segment.source_file)
        if scope in historical_document_scopes:
            continue
        if current_scope is not None and scope != current_scope:
            flush_row()
            section_active = False
        current_scope = scope
        crossed_page_with_open_row = bool(
            current_row is not None
            and current_row.get("last_page") is not None
            and segment.page is not None
            and current_row.get("last_page") != segment.page
        )
        for raw_line in segment.text.splitlines():
            line = normalize_whitespace(raw_line)
            if not line:
                continue
            if crossed_page_with_open_row:
                crossed_page_with_open_row = False
                if AUSTRIAN_PERSON_REGISTRY_PAGE_FN_CONTINUATION.fullmatch(line):
                    current_row["lines"].append(line)
                    current_row["registration_page"] = segment.page
                    current_row["last_page"] = segment.page
                    continue
                # A company or prose line before the FN is not a proven
                # continuation of the row begun on the prior page. Drop that
                # incomplete row rather than borrowing a later identifier.
                flush_row()
            if AUSTRIAN_PERSON_REGISTRY_HISTORY_BOUNDARY.match(line):
                flush_row()
                section_active = False
                historical_document_scopes.add(scope)
                break
            if AUSTRIAN_PERSON_REGISTRY_START.search(line):
                flush_row()
                section_active = True
                continue
            if section_active and AUSTRIAN_PERSON_REGISTRY_STOP.match(line):
                flush_row()
                section_active = False
                continue
            if not section_active:
                continue
            row_match = AUSTRIAN_PERSON_REGISTRY_ROW.match(line)
            if row_match:
                flush_row()
                current_row = {
                    "tail": row_match.group("tail"),
                    "row_label": row_match.group("label").upper(),
                    "lines": [line],
                    "source_document_id": getattr(segment, "source_document_id", None),
                    "source_file": segment.source_file,
                    "page": segment.page,
                    "last_page": segment.page,
                    "registration_page": (
                        segment.page
                        if AUSTRIAN_PERSON_REGISTRY_FN.search(line)
                        else None
                    ),
                    "extraction_method": getattr(segment, "extraction_method", None),
                }
                continue
            if current_row is not None:
                current_row["lines"].append(line)
                current_row["last_page"] = segment.page
                if (
                    current_row.get("registration_page") is None
                    and AUSTRIAN_PERSON_REGISTRY_FN.search(line)
                ):
                    current_row["registration_page"] = segment.page
    flush_row()
    return recovered


def find_matching_austrian_person_registry_number(
    name: str,
    *,
    source_document_id: str | None,
    source_file: str | None,
    registry_entries: list[dict[str, Any]],
    row_label: str | None = None,
) -> str | None:
    """Bind one complete FN to one exact company identity in the same source.

    The helper is intentionally role-agnostic: Austrian contribution and
    partnership sections both reference identities defined later in the
    bounded ``PERSONEN`` section.  Callers must supply the source identity of
    the originating fact so a subject or neighbouring document cannot donate
    its register number.
    """

    if not detect_legal_form(name):
        return None
    aliases = company_matching_aliases(name)
    if not aliases:
        return None
    scoped_entries = [
        entry
        for entry in registry_entries
        if (
            (source_document_id and entry.get("source_document_id") == source_document_id)
            or (
                not source_document_id
                and source_file
                and entry.get("source_file") == source_file
            )
        )
    ]
    exact_registrations = {
        entry["registration_number"]
        for entry in scoped_entries
        if aliases & company_matching_aliases(entry.get("name") or "")
    }
    if len(exact_registrations) > 1:
        # Conflicting exact-name evidence is stronger than a row marker and
        # must remain unresolved rather than being hidden by the fallback.
        return None

    normalized_row_label = normalize_whitespace(row_label or "").upper()
    if not re.fullmatch(r"[A-Z]", normalized_row_label):
        return next(iter(exact_registrations), None)
    label_entries = [
        entry
        for entry in scoped_entries
        if entry.get("row_label") == normalized_row_label
        and entry.get("extraction_method") in TRUSTED_PERSON_REGISTRY_ROW_LABEL_METHODS
    ]
    source_legal_form = detect_legal_form(name)
    compatible_label_entries = [
        entry
        for entry in label_entries
        if source_legal_form
        and (registry_legal_form := detect_legal_form(entry.get("name") or ""))
        and source_legal_form.casefold() == registry_legal_form.casefold()
        and _company_names_are_close_ocr_variants(name, entry.get("name") or "")
    ]
    compatible_registrations = {
        entry["registration_number"] for entry in compatible_label_entries
    }
    registrations = exact_registrations | compatible_registrations
    if len(registrations) != 1:
        # Repeated OCR variants may corroborate one source-local row. Any
        # disagreement across otherwise compatible readings remains unknown.
        return None
    # High-resolution PERSONEN OCR preserves the register's explicit row
    # marker even when one character in a company name differs. A unique,
    # document-local marker may bridge that OCR-only name mismatch; ordinary
    # OCR and conflicting compatible variants remain fail-closed above.
    return next(iter(registrations))


def extract_shareholder_contributions(segments: list[DocumentSegment]) -> list[dict[str, Any]]:
    registry_entries = parse_austrian_person_registry_entries(segments)
    parsed_entries = share_capital_parser.extract_shareholder_contributions_details(segments)
    row_labels = [
        _austrian_person_registry_row_label(entry.evidence_text)
        for entry in parsed_entries
    ]
    contributions: list[dict[str, Any]] = []
    for entry, row_label in zip(parsed_entries, row_labels):
        payload = share_capital_parser.contribution_to_public_dict(entry)
        payload["registration_number"] = find_matching_austrian_person_registry_number(
            entry.name,
            source_document_id=entry.source_document_id,
            source_file=entry.source_file,
            registry_entries=registry_entries,
            row_label=(
                row_label
                if row_label is not None and row_labels.count(row_label) == 1
                else None
            ),
        )
        contributions.append(payload)
    return contributions


def infer_entity_type_from_name(name: str) -> str:
    normalized = normalize_whitespace(name)
    return "company" if detect_legal_form(normalized) else "person"


def build_parser_entity(
    *,
    name: str,
    evidence_text: str,
    source_file: str | None,
    page: int | None,
    entity_type: str | None = None,
    registration_number: str | None = None,
    address: str | None = None,
    jurisdiction: str | None = None,
    confidence: str = "high",
    source_document_id: str | None = None,
    extraction_method: str | None = "deterministic_parser",
) -> Entity:
    resolved_type = entity_type or infer_entity_type_from_name(name)
    normalized_name = normalize_whitespace(name)
    if resolved_type == "company":
        normalized_name = normalize_company_display_name(normalized_name)
        canonical_name = canonicalize_name(normalized_name)
    else:
        title_free_name = strip_person_birth_details(strip_person_titles(normalized_name))
        identity_source = bool(
            re.search(
                r"\b(?:passport|reisepass|personalausweis|identity\s+card|pass[-\s]?nr)\b|P<[A-Z]{3}",
                evidence_text or "",
                re.I,
            )
        )
        normalized_name = (
            title_free_name
            if identity_source
            else normalize_person_display_name(title_free_name)
        ) or normalized_name
        canonical_name = canonicalize_name(strip_person_birth_details(strip_person_titles(normalized_name)))

    # Person lines in register excerpts routinely sit next to the filing number
    # of the target company. Carrying that number onto people pollutes later
    # IDs and response payloads, so only non-person entities may infer a
    # registration number from broad line evidence.
    if resolved_type == "person":
        registration = registration_number
    else:
        registration = registration_number or extract_registration_number(evidence_text)
        if registration and re.match(r"^\s*FN\b", registration, re.I):
            normalized_registration = normalize_austrian_registration_number(registration)
            if normalized_registration is None:
                # Keep the company candidate, but do not expose malformed OCR
                # as a valid identifier or as a high-confidence entity fact.
                registration = None
                confidence = "low" if confidence == "high" else confidence
            else:
                registration = normalized_registration
        elif registration is None and _austrian_registration_evidence_is_malformed(evidence_text):
            confidence = "low" if confidence == "high" else confidence
    legal_form = detect_legal_form(name) if resolved_type == "company" else None
    if jurisdiction is None:
        jurisdiction = infer_jurisdiction(registration, name, evidence_text) or ("AT" if legal_form else None)
    evidence_references = []
    if page is None or page >= 1:
        evidence_references.append(
            {
                "source_document_id": source_document_id,
                "source_file": source_file,
                "page": page,
                "evidence_text": evidence_text[:800],
                "extraction_method": extraction_method,
                "provenance_type": "deterministic_parser",
            }
        )
    return Entity.model_validate(
        {
            "entity_id": f"parser-{uuid.uuid4()}",
            "entity_type": resolved_type,
            "name": normalized_name,
            "canonical_name": canonical_name,
            "jurisdiction": jurisdiction,
            "registration_number": registration,
            "address": normalize_whitespace(address) if address else None,
            "source_file": source_file,
            "source_document_id": source_document_id,
            "page": page,
            "evidence_text": evidence_text,
            "extraction_method": extraction_method,
            "evidence_references": evidence_references,
            "confidence": confidence,
        }
    )


def build_parser_relationship(
    *,
    from_name: str,
    to_name: str,
    relationship_type: str,
    evidence_text: str,
    source_file: str | None,
    page: int | None,
    ownership_percent: float | None = None,
    confidence: str = "high",
    source_document_id: str | None = None,
    amount: float | None = None,
    paid_amount: float | None = None,
    currency: str | None = None,
    amount_kind: str | None = None,
    extraction_method: str | None = "deterministic_parser",
    provenance_type: str = "deterministic_parser",
) -> Relationship:
    evidence_references = []
    if page is None or page >= 1:
        evidence_references.append(
            {
                "source_document_id": source_document_id,
                "source_file": source_file,
                "page": page,
                "evidence_text": evidence_text[:800],
                "extraction_method": extraction_method,
                "provenance_type": provenance_type,
            }
        )
    return Relationship.model_validate(
        {
            "relationship_id": f"parser-rel-{uuid.uuid4()}",
            "from_entity_name": normalize_whitespace(from_name),
            "to_entity_name": normalize_whitespace(to_name),
            "relationship_type": relationship_type,
            "ownership_percent": ownership_percent,
            "ownership_basis": "direct" if ownership_percent is not None else "unknown",
            "amount": amount,
            "paid_amount": paid_amount,
            "currency": currency,
            "amount_kind": amount_kind,
            "source_file": source_file,
            "source_document_id": source_document_id,
            "page": page,
            "evidence_text": evidence_text,
            "extraction_method": extraction_method,
            "evidence_references": evidence_references,
            "confidence": confidence,
        }
    )


def strip_registry_enumerator(text: str, *, allow_alpha_marker: bool = False) -> str:
    """Remove list markers before register lines are treated as values."""

    compact = normalize_whitespace(text)
    if not compact:
        return ""
    compact = re.sub(r"^[|;:©\s]+", "", compact)
    compact = re.sub(r"^\d{1,2}[.)]?\s+", "", compact)
    if allow_alpha_marker:
        # A row marker can be duplicated by OCR (for example ``Cc``).  The
        # backreference accepts only the same repeated letter, so ordinary
        # two-letter given names are not stripped.
        compact = re.sub(
            r"^(?P<label>[A-Z])(?P=label)?[.)]?\s+",
            "",
            compact,
            flags=re.I,
        )
    return normalize_whitespace(compact)


NOTARIAL_INTRO_PATTERNS = (
    r"\bnotariatsakt\b",
    r"\böffentlicher notar\b",
    r"\bsubstitut des öffentlichen notars\b",
    r"\bidentit[aä]t des erschienenen\b",
    r"\blichtbildausweis\b",
    r"\bamtskanzlei\b",
    r"\br[aä]umlichkeiten der\b",
)


def _looks_like_notarial_intro_line(text: str) -> bool:
    compact = normalize_whitespace(text)
    if not compact:
        return False
    return any(re.search(pattern, compact, re.I) for pattern in NOTARIAL_INTRO_PATTERNS)


def _looks_like_company_name_candidate(text: str) -> bool:
    cleaned = strip_registry_enumerator(text)
    if not cleaned or _looks_like_notarial_intro_line(cleaned):
        return False
    if len(cleaned) > 140:
        return False
    return bool(detect_legal_form(cleaned))


COMPANY_NAME_SUFFIX_PATTERN = (
    r"(?:GmbH\s*&\s*Co\s*KG|GmbH|GesmbH|AG|KG|OG|OHG|LLC|Ltd|Limited)"
)

MANAGEMENT_NAME_NOISE_PATTERNS = (
    r"\b(?:die vertretungsbefugnis|vertretungsbefugnis|wird mit|gesellschafterbeschluss|geregelt|vertritt seit)\b",
    r"\bbestellt ist\b",
    r"\bmasseverwalter(?:/in|in)?\b",
    r"\binsolvenzverwalter(?:/in|in)?\b",
    r"\bliquidator(?:/in|in)?\b",
    r"\b(?:im interesse der gesellschaft|gesellschaftszweck|gelegen erachtet)\b",
    r"\b(?:eroeffnung|konkursverfahren|sanierungsverfahren|aufgeloest)\b",
)

REGISTER_ROLE_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "managing_director",
        re.compile(
            r"^(?:geschäftsführer|geschaeftsfuehrer)(?:/in)?(?:\s*\([^)]*\))?(?=\s|:|\||$)(?P<tail>.*)$",
            re.I,
        ),
    ),
    (
        "managing_director",
        re.compile(r"^(?:managing\s+directors?|directors?|vorstand|board\s+members?)(?=\s|:|\||$)(?P<tail>.*)$", re.I),
    ),
    (
        "insolvency_administrator",
        re.compile(r"^(?:masseverwalter|insolvenzverwalter)(?:/in)?(?=\s|:|\||$)(?P<tail>.*)$", re.I),
    ),
    (
        "deputy_insolvency_administrator",
        re.compile(
            r"^stellvertreter(?:/in)?(?:\s+des\s+(?:masse|insolvenz)verwalters)?(?=\s|:|\||$)(?P<tail>.*)$",
            re.I,
        ),
    ),
    (
        "auditor",
        re.compile(r"^(?:revisionsstelle|abschlussprüfer|abschlusspruefer)(?:/in)?(?=\s|:|\||$)(?P<tail>.*)$", re.I),
    ),
)
REGISTER_ROLE_INLINE_PATTERN = re.compile(
    r"^(?P<name>.+?)\s+(?P<label>geschäftsführer|geschaeftsfuehrer|masseverwalter|insolvenzverwalter|"
    r"revisionsstelle|abschlussprüfer|abschlusspruefer)(?:/in)?"
    r"(?:\s+(?:einzelunterschrift|kollektivunterschrift.*))?$",
    re.I,
)
REGISTER_ROLE_STOP_PATTERN = re.compile(
    r"^(?:firma|rechtsform|sitz(?:\s+in)?|geschaeftsanschrift|geschaeftszweig|gesellschafter(?:/in)?|"
    r"stammkapital|kapital|personen|vollzugsuebersicht|information\s+der|business\s+register|"
    r"vertretungsbefugnis|prokurist(?:/in)?|aufsichtsrat|liquidator(?:/in)?|insolvenz|aufloesung|"
    r"zweck|bemerkungen|stichtag|eroeffnung\s+des|aenderung\s+der\s+bezeichnung|die\s+gesellschaft\s+ist)\b",
    re.I,
)
REGISTER_HISTORY_SECTION_PATTERN = re.compile(
    r"^(?:\d+\s+)?(?:vollzugs(?:uebersicht|ubersicht)|historie|registerhistorie|history|"
    r"historische\s+(?:eintraege|daten|angaben)|historical\s+(?:entries|data|information)|"
    r"fruehere\s+eintraege|geloeschte\s+eintraege|loeschungen)\b",
    re.I,
)
REGISTER_ROLE_HISTORICAL_LINE_PATTERN = re.compile(
    r"\b(?:geloescht|loeschung|ausgeschieden|aufgehoben|ehemalig|frueher|historisch|"
    r"former|previous|deleted|removed|ceased|terminated|no\s+longer)\b",
    re.I,
)
REGISTER_ROLE_CONTINUATION_PATTERN = re.compile(
    r"^(?:\d+\s+)?(?:vertritt|seit|stellvertreter(?:/in)?|einzelunterschrift|kollektivunterschrift)\b",
    re.I,
)
REGISTER_PERSON_PROSE_PATTERN = re.compile(
    r"\b(?:gesellschaftszweck|im\s+interesse\s+der\s+gesellschaft|gelegen\s+erachtet|"
    r"vertretungsbefugnis|gesellschafterbeschluss|eingetragen|eintragung|antrag|verfahren|"
    r"wird|werden|erfolgt|bestellt\s+ist|aufgeloest|aufgelöst)\b",
    re.I,
)


def _looks_like_management_name_noise(text: str) -> bool:
    compact = transliterate_text(normalize_whitespace(text))
    if not compact:
        return True
    return any(re.search(pattern, compact, re.I) for pattern in MANAGEMENT_NAME_NOISE_PATTERNS)


def is_plausible_register_person_name(text: str | None) -> bool:
    """Accept short name-shaped values while rejecting clauses and role prose."""

    candidate = strip_registry_enumerator(normalize_whitespace(text or ""), allow_alpha_marker=True)
    candidate = strip_person_birth_details(strip_person_titles(candidate))
    candidate = re.sub(r"\s+\d{1,2}$", "", candidate).strip(" ,;:-.")
    if not candidate or len(candidate) > 100 or detect_legal_form(candidate):
        return False
    transliterated = transliterate_text(candidate)
    if _looks_like_management_name_noise(candidate) or REGISTER_PERSON_PROSE_PATTERN.search(transliterated):
        return False
    tokens = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.-]*", candidate)
    if not 2 <= len(tokens) <= 6:
        return False
    if any(len(token.strip(".'’")) < 2 for token in tokens):
        return False
    return True


def _strip_role_line_marker(text: str) -> str:
    compact = normalize_whitespace(text)
    compact = re.sub(r"^\d{1,2}\s+", "", compact)
    return normalize_whitespace(compact)


def _match_register_role_header(text: str) -> tuple[str, str] | None:
    candidate = _strip_role_line_marker(text)
    for role, pattern in REGISTER_ROLE_SECTION_PATTERNS:
        match = pattern.match(candidate)
        if match:
            return role, normalize_whitespace(match.group("tail").lstrip(" :|-"))
    return None


def _clean_register_role_name(text: str, *, role: str) -> str:
    candidate = strip_registry_enumerator(text, allow_alpha_marker=True)
    candidate = re.sub(r"\s+\d{1,2}\s+(?:vertritt|seit)\b.*$", "", candidate, flags=re.I)
    candidate = re.sub(r",\s*(?:StA|Staatsangehörigkeit)\s*:.*$", "", candidate, flags=re.I)
    candidate = strip_person_birth_details(candidate)
    candidate = re.sub(r"\s+\d{1,2}$", "", candidate)
    if role != "auditor" or not detect_legal_form(candidate):
        candidate = strip_person_titles(candidate)
    return normalize_whitespace(candidate.strip(" ,;:-."))


def _is_plausible_register_role_name(name: str, role: str) -> bool:
    if role != "auditor":
        return is_plausible_register_person_name(name)
    if REGISTER_PERSON_PROSE_PATTERN.search(transliterate_text(name)):
        return False
    tokens = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.-]*", name)
    return 2 <= len(tokens) <= 12


def _inline_register_role(text: str) -> tuple[str, str] | None:
    candidate = _strip_role_line_marker(text)
    match = REGISTER_ROLE_INLINE_PATTERN.match(candidate)
    if not match:
        return None
    label = transliterate_text(match.group("label"))
    if label in {"masseverwalter", "insolvenzverwalter"}:
        role = "insolvency_administrator"
    elif label in {"revisionsstelle", "abschlusspruefer"}:
        role = "auditor"
    else:
        role = "managing_director"
    name = _clean_register_role_name(match.group("name"), role=role)
    return (name, role) if _is_plausible_register_role_name(name, role) else None


def _find_liechtenstein_register_subject_row(
    segment: DocumentSegment,
) -> tuple[str, str] | None:
    """Return one explicit LI subject grid row, or fail closed."""

    if not re.search(
        r"\b(?:liechtenstein|oeffentlichkeitsregister)\b|\bFL[-\s]?\d",
        transliterate_text(segment.text),
        re.I,
    ):
        return None
    lines = [
        normalize_whitespace(line)
        for line in segment.text.splitlines()
        if normalize_whitespace(line)
    ]
    # Official LI raster exports can place ``Firma`` in a header cell and the
    # company in the immediately following row. Keep the binding page-local
    # and require exactly one legal-form-shaped cell so a later shareholder
    # company can never become the subject.
    for index, header in enumerate(lines[:24]):
        header_cells = [
            normalize_whitespace(cell).strip(" .:-")
            for cell in header.split("|")
        ]
        firma_header_indices = [
            cell_index
            for cell_index, cell in enumerate(header_cells)
            if re.search(r"\bfirma\b", transliterate_text(cell), re.I)
            and len(re.findall(r"\w+", transliterate_text(cell))) <= 4
            and not detect_legal_form(cell)
        ]
        if (
            header.count("|") < 1
            or len(firma_header_indices) != 1
            or index + 1 >= len(lines)
        ):
            continue
        row = lines[index + 1]
        if "|" not in row:
            continue
        row_cells = row.split("|")
        firma_column = firma_header_indices[0]
        if firma_column >= len(row_cells):
            continue
        company_name = strip_registry_enumerator(row_cells[firma_column]).strip(" |")
        if _looks_like_company_name_candidate(company_name):
            return company_name, f"{header}\n{row}"
    return None


def parse_register_subject_entity(segments: list[DocumentSegment]) -> Entity | None:
    # Formation deeds and notarised incorporation records often begin with a
    # long intro naming the notary, venue, and third-party host company before
    # the actual "Die Firma der Gesellschaft lautet ..." clause appears. Scan
    # for those explicit company-introducing phrases before falling back to the
    # generic register heuristics.
    def build_subject(
        segment: DocumentSegment,
        company_name: str,
        evidence_text: str,
        *,
        confidence: str = "high",
    ) -> Entity:
        registration_number, malformed_registration = _extract_subject_registration_details(segment.text)
        return build_parser_entity(
            name=company_name,
            evidence_text=evidence_text,
            source_file=segment.source_file,
            page=segment.page,
            entity_type="company",
            registration_number=registration_number,
            jurisdiction=infer_jurisdiction(segment.text, company_name, evidence_text),
            confidence="low" if malformed_registration else confidence,
            source_document_id=getattr(segment, "source_document_id", None),
            extraction_method=getattr(segment, "extraction_method", None) or "deterministic_parser",
        )

    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        liechtenstein_subject = _find_liechtenstein_register_subject_row(segment)
        if liechtenstein_subject is not None:
            company_name, evidence_text = liechtenstein_subject
            return build_subject(segment, company_name, evidence_text)
        for index, line in enumerate(lines):
            normalized_line = transliterate_text(line)
            labelled_cell_match = re.match(
                rf"^(?:\d+\s+)?firma\s*(?:\||:)\s*(?P<name>[^|:]{{2,160}}?{COMPANY_NAME_SUFFIX_PATTERN})\s*(?:\||$)",
                line,
                re.I,
            )
            if labelled_cell_match:
                company_name = strip_registry_enumerator(labelled_cell_match.group("name")).strip(" |")
                if _looks_like_company_name_candidate(company_name):
                    return build_subject(segment, company_name, line)
            if re.search(
                r"\b(?:firma der gesellschaft lautet|die firma der gesellschaft lautet|firma lautet|name der gesellschaft lautet)\b",
                normalized_line,
                re.I,
            ):
                for candidate in lines[index : index + 4]:
                    candidate_scope = candidate
                    if ":" in candidate_scope:
                        candidate_scope = candidate_scope.split(":", 1)[1]
                    candidate_scope = re.sub(
                        r"^.*?\b(?:firma der gesellschaft lautet|die firma der gesellschaft lautet|firma lautet|name der gesellschaft lautet)\b",
                        "",
                        candidate_scope,
                        flags=re.I,
                    )
                    candidate_scope = normalize_whitespace(candidate_scope)
                    for match in re.finditer(
                        rf"\b(?:[A-ZÄÖÜ][\w().,&/-]*\s+){{0,5}}(?:[A-ZÄÖÜ][\w().,&/-]*\s+)?{COMPANY_NAME_SUFFIX_PATTERN}\b",
                        candidate_scope,
                        re.I,
                    ):
                        company_name = strip_registry_enumerator(match.group(0))
                        if not _looks_like_company_name_candidate(company_name):
                            continue
                        return build_subject(segment, company_name, f"{line}\n{candidate}")
        compact_text = normalize_whitespace(segment.text)
        if compact_text:
            # Flattened register tables commonly delimit the subject row with
            # pipes. Prefer that bounded cell so the broad FIRMA fallback cannot
            # absorb the document header into the company display name.
            pipe_delimited_company = re.search(
                rf"\|\s*(?P<name>[A-ZÄÖÜ][^|]{{1,100}}?{COMPANY_NAME_SUFFIX_PATTERN})\s+\d+\s*\|",
                compact_text,
                re.I,
            )
            if pipe_delimited_company:
                company_name = strip_registry_enumerator(pipe_delimited_company.group("name"))
                if _looks_like_company_name_candidate(company_name):
                    return build_subject(segment, company_name, pipe_delimited_company.group(0))
            inline_labeled_firma_match = re.search(
                rf"\bfirma\s+\d+\s+(?P<name>(?:[A-ZÄÖÜ][\w().,&/-]*\s+){{0,6}}{COMPANY_NAME_SUFFIX_PATTERN})\b",
                compact_text,
                re.I,
            )
            if inline_labeled_firma_match:
                company_name = strip_registry_enumerator(inline_labeled_firma_match.group("name"))
                if _looks_like_company_name_candidate(company_name):
                    return build_subject(segment, company_name, inline_labeled_firma_match.group(0))
            inline_firma_match = re.search(
                # OCR-heavy register pages frequently flatten "FIRMA <name> KAPITAL"
                # into one line without a clean line break or table marker. Accept
                # the next structural heading after "FIRMA" as a stop marker so the
                # subject company can still be recovered before ownership rows are
                # attached to the wrong shareholder entity.
                rf"(?:\bfirma\b\s*)(?P<name>[A-ZÄÖÜ][^|]{{2,120}}?{COMPANY_NAME_SUFFIX_PATTERN})"
                r"(?=\s*(?:\||_|\[ref\]|\bsitz\b|\bkapital\b|\brechtsform\b|\bgeschaeftsanschrift\b|\bgeschäftsanschrift\b))",
                compact_text,
                re.I,
            )
            if inline_firma_match:
                company_name = strip_registry_enumerator(inline_firma_match.group("name"))
                if _looks_like_company_name_candidate(company_name):
                    return build_subject(segment, company_name, inline_firma_match.group(0))
        for index, line in enumerate(lines):
            if re.match(r"^(?:\d+\s+)?firma\b", line, re.I):
                for candidate in lines[index + 1 : index + 4]:
                    if not candidate or re.match(
                        r"^(?:\d+\s+)?(rechtsform|sitz|gesch[aä]ftsanschrift|kapital|gesellschafter)",
                        candidate,
                        re.I,
                    ):
                        break
                    cleaned_candidate = strip_registry_enumerator(candidate)
                    if detect_legal_form(cleaned_candidate) or len(cleaned_candidate.split()) >= 2:
                        return build_subject(segment, cleaned_candidate, f"{line}\n{candidate}")
        for line in lines[:5]:
            cleaned_line = strip_registry_enumerator(line)
            if _looks_like_company_name_candidate(cleaned_line):
                # A legal-form-shaped line near the top is useful fallback
                # evidence, but lacks the explicit FIRMA boundary used above.
                return build_subject(segment, cleaned_line, line, confidence="medium")
    return None


def parse_register_address(segments: list[DocumentSegment]) -> tuple[str | None, str | None, int | None]:
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for index, line in enumerate(lines):
            normalized_line = transliterate_text(line)
            if re.match(r"^(?:\d+\s+)?geschaeftsanschrift\b", normalized_line, re.I) or re.match(
                r"^(?:\d+\s+)?gesch[aä]ftsanschrift\b",
                line,
                re.I,
            ):
                address_lines: list[str] = []
                for candidate in lines[index + 1 : index + 4]:
                    normalized_candidate = transliterate_text(candidate)
                    if re.match(
                        r"^(?:\d+\s+)?(gesellschafter|kapital|vertretungsbefugnis|geschaeftsfuehrer|verwaltungsrat|rechtsform|sitz|geschaeftszweig|geschaftszweig|handelsregister|firmenbuch|insolvenz|aufloesung|masseverwalter|kommanditist|komplementaer|unbeschraenkt\s+haftende)\b",
                        normalized_candidate,
                        re.I,
                    ):
                        break
                    cleaned_candidate = strip_registry_enumerator(candidate)
                    if cleaned_candidate:
                        address_lines.append(cleaned_candidate)
                if address_lines:
                    address = normalize_whitespace(", ".join(address_lines))
                    return address, "\n".join([line, *address_lines]), segment.page
    return None, None, None


def parse_register_role_assignments(segments: list[DocumentSegment]) -> list[dict[str, Any]]:
    """Parse bounded Austrian register role sections with page provenance.

    A role applies only until another explicit role/section header. This state
    boundary is essential for insolvency extracts where managing director,
    administrator, deputy, and shareholder blocks are consecutive.
    """

    recovered: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None]] = set()
    historical_document_scopes: set[tuple[str | None, str | None]] = set()

    for segment in segments:
        document_scope = (
            getattr(segment, "source_document_id", None),
            segment.source_file,
        )
        if document_scope in historical_document_scopes:
            continue
        # OCR may flatten an entire register page into one line. Reintroduce
        # only explicit uppercase section boundaries.  History boundaries are
        # included so a flattened trailing register history cannot reopen a
        # current role section later on the same physical line.
        bounded_text = re.sub(
            r"\s+(?=(?:VOLLZUGSÜBERSICHT|VOLLZUGSUEBERSICHT|HISTORIE|REGISTERHISTORIE|HISTORY|"
            r"GESCHÄFTSFÜHRER|GESCHAEFTSFUEHRER|MASSEVERWALTER|INSOLVENZVERWALTER|"
            r"STELLVERTRETER|REVISIONSSTELLE|ABSCHLUSSPRÜFER|ABSCHLUSSPRUEFER|GESELLSCHAFTER|"
            r"RECHTSFORM|GESCHÄFTSANSCHRIFT|GESCHAEFTSANSCHRIFT|VERTRETUNGSBEFUGNIS|ZWECK)\b)",
            "\n",
            segment.text,
        )
        lines = [normalize_whitespace(line) for line in bounded_text.splitlines() if normalize_whitespace(line)]
        current_role: str | None = None
        pending_name: str | None = None
        pending_role: str | None = None
        pending_lines: list[str] = []
        pending_confidence = "medium"

        def flush_pending() -> None:
            nonlocal pending_name, pending_role, pending_lines, pending_confidence
            if pending_name and pending_role:
                key = (canonicalize_name(pending_name), pending_role, segment.source_file)
                if key not in seen:
                    recovered.append(
                        {
                            "name": pending_name,
                            "role": pending_role,
                            "source_file": segment.source_file,
                            "source_document_id": getattr(segment, "source_document_id", None),
                            "page": segment.page,
                            "evidence_text": "\n".join(pending_lines)[:800],
                            "confidence": pending_confidence,
                        }
                    )
                    seen.add(key)
            pending_name = None
            pending_role = None
            pending_lines = []
            pending_confidence = "medium"

        def start_pending(name: str, role: str, evidence_line: str, *, confidence: str) -> None:
            nonlocal pending_name, pending_role, pending_lines, pending_confidence
            flush_pending()
            pending_name = name
            pending_role = role
            pending_lines = [evidence_line]
            pending_confidence = confidence

        for line in lines:
            normalized_line = transliterate_text(_strip_role_line_marker(line))
            if REGISTER_HISTORY_SECTION_PATTERN.match(normalized_line):
                # The Vollzugs-/history section is document-wide and terminal
                # for current role truth, including when it starts on one page
                # and historical role rows continue on later pages.
                flush_pending()
                current_role = None
                historical_document_scopes.add(document_scope)
                break
            if REGISTER_ROLE_HISTORICAL_LINE_PATTERN.search(normalized_line):
                # A deletion/cessation continuation qualifies the pending row
                # as former.  Discard it before it can become a current person
                # or a managing-official fallback candidate.
                pending_name = None
                pending_role = None
                pending_lines = []
                pending_confidence = "medium"
                continue

            header = _match_register_role_header(line)
            if header:
                header_role, tail = header
                # In Austrian insolvency registers ``Stellvertreter/in`` is a
                # modifier on the immediately preceding administrator row.
                if (
                    header_role == "deputy_insolvency_administrator"
                    and pending_name
                    and re.match(r"^\d{1,2}\s+", line)
                ):
                    pending_role = header_role
                    pending_lines.append(line)
                    continue
                flush_pending()
                current_role = header_role
                if tail:
                    inline_name = _clean_register_role_name(tail, role=header_role)
                    if _is_plausible_register_role_name(inline_name, header_role):
                        start_pending(inline_name, header_role, line, confidence="high")
                continue

            # Register PDFs wrap joint-signature clauses onto a separate line.
            # Its trailing role label is not a new inline appointment.
            if re.fullmatch(
                r"(?:gemeinsam\s+mit\s+)?(?:einem|einer)\s+(?:weiteren|anderen)\s+"
                r"(?:geschaeftsfuehrer(?:in)?|prokurist(?:en|in)?)[.,]?",
                normalized_line,
            ):
                if pending_name:
                    pending_lines.append(line)
                continue

            inline_assignment = _inline_register_role(line)
            if inline_assignment:
                inline_name, inline_role = inline_assignment
                start_pending(inline_name, inline_role, line, confidence="high")
                flush_pending()
                current_role = None
                continue

            if REGISTER_ROLE_STOP_PATTERN.match(normalized_line):
                flush_pending()
                current_role = None
                continue
            if current_role is None:
                continue
            if REGISTER_ROLE_CONTINUATION_PATTERN.match(normalized_line):
                if pending_name:
                    if re.match(r"^(?:\d+\s+)?stellvertreter(?:/in)?\b", normalized_line, re.I):
                        pending_role = "deputy_insolvency_administrator"
                    pending_lines.append(line)
                continue

            candidate_name = _clean_register_role_name(line, role=current_role)
            if not _is_plausible_register_role_name(candidate_name, current_role):
                continue
            # Austrian register rows normally carry an alphabetic row marker.
            # Bare names remain useful, but are weaker than a name anchored by
            # both the role heading and that structured row marker.
            confidence = "high" if re.match(r"^(?:\d{1,2}\s+)?[A-Z]\s+", line) else "medium"
            start_pending(candidate_name, current_role, line, confidence=confidence)

        flush_pending()

    return recovered


def parse_management_names(segments: list[DocumentSegment]) -> list[tuple[str, str, int | None]]:
    """Compatibility wrapper exposing only true managing-director assignments."""

    return [
        (assignment["name"], assignment["evidence_text"], assignment["page"])
        for assignment in parse_register_role_assignments(segments)
        if assignment["role"] == "managing_director"
    ]


def _parse_liechtenstein_grid_seat(
    *,
    segment: DocumentSegment,
    subject_name: str | None,
) -> dict[str, Any] | None:
    """Recover a seat only from the subject-bound LI ``Firma | Sitz`` row."""

    subject_aliases = company_matching_aliases(subject_name or "")
    if not subject_aliases:
        return None
    document_text = transliterate_text(segment.text)
    if not re.search(
        r"\b(?:liechtenstein|oeffentlichkeitsregister)\b|\bfl[-\s]?\d",
        document_text,
        re.I,
    ):
        return None

    layout_lines = [
        line.strip()
        for line in segment.text.splitlines()
        if normalize_whitespace(line)
    ]
    for index, raw_header in enumerate(layout_lines):
        header = normalize_whitespace(raw_header)
        normalized_header = transliterate_text(header)
        if not re.search(r"\bfirma\b.*\bsitz\b", normalized_header, re.I):
            continue

        candidates: list[tuple[str, str]] = []
        for raw_row in layout_lines[index + 1 : index + 4]:
            row = normalize_whitespace(raw_row)
            if "|" in raw_row:
                raw_cells = raw_row.split("|")
            elif "\t" in raw_row or re.search(r"\s{2,}", raw_row):
                raw_cells = re.split(r"\t+|\s{2,}", raw_row)
            else:
                continue
            cells = [normalize_whitespace(cell) for cell in raw_cells]
            while cells and not cells[0]:
                cells.pop(0)
            while cells and not cells[-1]:
                cells.pop()
            if len(cells) < 2:
                continue
            matching_company_indexes = []
            for cell_index, cell in enumerate(cells[:-1]):
                company = strip_registry_enumerator(cell)
                if not detect_legal_form(company):
                    continue
                company_aliases = company_matching_aliases(company)
                if not company_aliases & subject_aliases:
                    # LI grid exports can append a standalone numeric
                    # cross-reference to the company cell. Remove only that
                    # terminal table marker, and only when the remaining value
                    # is still a company matching the already resolved subject.
                    without_reference = re.sub(
                        r"\s+\d{1,2}$",
                        "",
                        company,
                    ).strip()
                    if (
                        without_reference != company
                        and detect_legal_form(without_reference)
                    ):
                        company_aliases = company_matching_aliases(without_reference)
                if company_aliases & subject_aliases:
                    matching_company_indexes.append(cell_index)
            if len(matching_company_indexes) != 1:
                continue

            # The seat is accepted only from the immediately adjacent table
            # cell. This preserves the PDF layout binding and avoids borrowing
            # an address or another entity's location from nearby prose.
            seat_cell_index = matching_company_indexes[0] + 1
            seat = strip_registry_enumerator(cells[seat_cell_index]).strip(" ,-:;.")
            normalized_seat = transliterate_text(seat)
            if (
                not seat
                or len(seat) > 100
                or len(seat.split()) > 6
                or any(character.isdigit() for character in seat)
                or not re.search(r"[a-z]", normalized_seat, re.I)
                or detect_legal_form(seat)
                or re.search(
                    r"\b(?:firma|sitz|registernummer|rechtsnatur|eintragung|"
                    r"adresse|anschrift|zweck|verwaltung)\b",
                    normalized_seat,
                    re.I,
                )
            ):
                continue
            candidates.append((normalize_whitespace(seat), row))

        unique_seats = {seat for seat, _row in candidates}
        if len(unique_seats) != 1:
            continue
        seat, row = candidates[0]
        return {
            "seat": seat,
            "source_file": segment.source_file,
            "source_document_id": getattr(segment, "source_document_id", None),
            "page": segment.page,
            "evidence_text": "\n".join([header, row])[:500],
            "confidence": "high",
        }
    return None


def parse_registered_seat(
    segments: list[DocumentSegment],
    *,
    subject_name: str | None = None,
) -> dict[str, Any] | None:
    """Extract the legal seat separately from any full business address."""

    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for index, line in enumerate(lines):
            formation_match = re.search(
                r"\bder\s+sitz\s+der\s+gesellschaft\s+ist\s+(?P<seat>[^.;|]{2,100})",
                line,
                re.I,
            )
            if formation_match:
                seat = re.split(r"-{3,}", formation_match.group("seat"), maxsplit=1)[0].strip(" ,-:")
                if seat:
                    return {
                        "seat": normalize_whitespace(seat),
                        "source_file": segment.source_file,
                        "source_document_id": getattr(segment, "source_document_id", None),
                        "page": segment.page,
                        "evidence_text": line[:500],
                        "confidence": "high",
                    }

            stripped_line = _strip_role_line_marker(line)
            heading_match = re.match(r"^sitz(?:\s+in)?(?:\s*[:|]\s*)?(?P<tail>.*)$", stripped_line, re.I)
            if not heading_match:
                continue
            candidates = [heading_match.group("tail"), *lines[index + 1 : index + 3]]
            for candidate in candidates:
                # Pipe-delimited register exports preserve the cell boundary;
                # it is not part of the seat value itself.
                cleaned = strip_registry_enumerator(candidate.split("|", 1)[0]).strip(" |")
                cleaned = re.sub(r"^politisch(?:e|er|en)\s+gemeinde\s+", "", cleaned, flags=re.I)
                if not cleaned:
                    continue
                if REGISTER_ROLE_STOP_PATTERN.match(transliterate_text(cleaned)):
                    break
                return {
                    "seat": normalize_whitespace(cleaned.strip(" ,-:;.")),
                    "source_file": segment.source_file,
                    "source_document_id": getattr(segment, "source_document_id", None),
                    "page": segment.page,
                    "evidence_text": "\n".join([line, candidate])[:500],
                    "confidence": "high",
                }
        grid_seat = _parse_liechtenstein_grid_seat(
            segment=segment,
            subject_name=subject_name,
        )
        if grid_seat is not None:
            return grid_seat
    return None


COMPANY_STATUS_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "insolvency",
        "restructuring_without_self_administration",
        re.compile(r"eroeffnung\s+des\s+sanierungsverfahrens.{0,120}?ohne\s+eigenverwaltung", re.I),
    ),
    (
        "insolvency",
        "bankruptcy",
        re.compile(
            r"(?:aenderung\s+der\s+bezeichnung\s+von\s+sanierungs(?:verfahren|-).{0,80}?konkursverfahren|"
            r"eroeffnung\s+des\s+konkursverfahrens)",
            re.I,
        ),
    ),
    (
        "company_lifecycle",
        "dissolved",
        re.compile(r"gesellschaft\s+ist.{0,120}?aufgeloest", re.I),
    ),
)
COMPANY_STATUS_ANCHOR_PATTERNS: dict[str, re.Pattern[str]] = {
    "restructuring_without_self_administration": re.compile(r"eroeffnung\s+des\s+sanierungsverfahrens", re.I),
    "bankruptcy": re.compile(
        r"(?:aenderung\s+der\s+bezeichnung|^(?:\d+\s+)?eroeffnung\s+des\s+konkursverfahrens)",
        re.I,
    ),
    "dissolved": re.compile(r"gesellschaft\s+ist", re.I),
}
AUSTRIAN_STATUS_DATE_PATTERN = re.compile(
    r"\b(?P<day>\d{1,2})\.(?P<month>\d{1,2})\.(?P<year>\d{4})\b"
)
# Austrian extracts use both ``Beschluss vom`` and the court-qualified
# ``Beschluss des <court> vom`` as legal-event boundaries.
AUSTRIAN_COURT_DECISION_PATTERN = re.compile(
    r"\bbeschluss(?:\s+des\s+.{1,100}?)?\s+vom\s+"
    r"(?P<date>\d{1,2}\.\d{1,2}\.\d{4})\b",
    re.I,
)


def _iso_austrian_status_date(value: str | None) -> str | None:
    """Validate and normalize a documentary Austrian date to ISO format."""

    match = AUSTRIAN_STATUS_DATE_PATTERN.fullmatch(value or "")
    if match is None:
        return None
    try:
        parsed = date(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
        )
    except ValueError:
        return None
    return parsed.isoformat()


def parse_company_status_details(
    segments: list[DocumentSegment],
    *,
    subject_name: str | None = None,
) -> list[dict[str, Any]]:
    """Recover explicit insolvency/dissolution statements without inference."""

    recovered: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None]] = set()
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        used_decision_lines: set[int] = set()
        for index, line in enumerate(lines):
            normalized_line = transliterate_text(line)
            for status_type, status, pattern in COMPANY_STATUS_PATTERNS:
                document_key = getattr(segment, "source_document_id", None) or segment.source_file
                key = (status_type, status, document_key)
                if key in seen or not COMPANY_STATUS_ANCHOR_PATTERNS[status].search(normalized_line):
                    continue
                evidence_lines = [line]
                normalized_evidence = normalized_line
                if not pattern.search(normalized_evidence):
                    # Permit a narrowly wrapped statement, but only after its
                    # role-specific opening phrase was anchored on this line.
                    # A later court decision starts a different legal event and
                    # must never donate its date to this status.
                    evidence_lines = [line]
                    for following_line in lines[index + 1 : index + 3]:
                        if AUSTRIAN_COURT_DECISION_PATTERN.search(following_line):
                            break
                        evidence_lines.append(following_line)
                    normalized_evidence = transliterate_text(normalize_whitespace(" ".join(evidence_lines)))
                    if not pattern.search(normalized_evidence):
                        continue
                inline_date_match = AUSTRIAN_STATUS_DATE_PATTERN.search(
                    normalize_whitespace(" ".join(evidence_lines))
                )
                decision_index: int | None = None
                decision_date: str | None = None
                if inline_date_match is None:
                    # Official extracts often print ``Beschluss vom DATE`` on
                    # the immediately preceding physical line.  Bind it once,
                    # locally and backwards; never search forward across the
                    # next decision boundary.
                    for candidate_index in range(index - 1, max(-1, index - 4), -1):
                        if candidate_index in used_decision_lines:
                            continue
                        decision_match = AUSTRIAN_COURT_DECISION_PATTERN.search(
                            lines[candidate_index]
                        )
                        if decision_match:
                            decision_index = candidate_index
                            decision_date = decision_match.group("date")
                            break
                        if any(
                            anchor.search(transliterate_text(lines[candidate_index]))
                            for anchor in COMPANY_STATUS_ANCHOR_PATTERNS.values()
                        ):
                            break
                if decision_index is not None:
                    evidence_lines = [lines[decision_index], *evidence_lines]
                    used_decision_lines.add(decision_index)
                evidence_text = normalize_whitespace(" ".join(evidence_lines))
                if subject_name and not explicit_company_claim_is_bound_to_subject(
                    evidence_text,
                    subject_name,
                ):
                    continue
                raw_event_date = (
                    inline_date_match.group(0)
                    if inline_date_match is not None
                    else decision_date
                )
                recovered.append(
                    {
                        "status_type": status_type,
                        "status": status,
                        "event_date": _iso_austrian_status_date(raw_event_date),
                        "source_file": segment.source_file,
                        "source_document_id": getattr(segment, "source_document_id", None),
                        "page": segment.page,
                        "evidence_text": evidence_text[:800],
                        "confidence": "high",
                    }
                )
                seen.add(key)
    return recovered


def split_parser_fallback_snippets(text: str) -> list[str]:
    snippets = [normalize_whitespace(part) for part in re.split(r"[\n;]+", text or "") if normalize_whitespace(part)]
    if not snippets:
        return [normalize_whitespace(text)] if normalize_whitespace(text) else []
    combined: list[str] = []
    for index in range(len(snippets) - 1):
        combined_snippet = normalize_whitespace(f"{snippets[index]} {snippets[index + 1]}")
        if combined_snippet:
            combined.append(combined_snippet)
    return list(dict.fromkeys(snippets + combined))


def build_parser_fallback_segments(
    result: FinalUBOResult,
    ambiguities: list[str],
) -> list[DocumentSegment]:
    """Reuse already-extracted evidence when no machine-readable source text exists."""

    segments: list[DocumentSegment] = []
    seen: set[tuple[str | None, int | None, str]] = set()
    for entity in result.entities:
        for snippet in split_parser_fallback_snippets(entity.evidence_text):
            key = (entity.source_file, entity.page, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=entity.source_file, page=entity.page, text=snippet))
    for relationship in result.relationships:
        for snippet in split_parser_fallback_snippets(relationship.evidence_text):
            key = (relationship.source_file, relationship.page, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=relationship.source_file, page=relationship.page, text=snippet))
    for ambiguity in ambiguities:
        for snippet in split_parser_fallback_snippets(ambiguity):
            key = (None, None, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=None, page=None, text=snippet))
    return segments


def _matches_relationship_name(text: str, name: str) -> bool:
    normalized_text = canonicalize_name(strip_person_birth_details(strip_person_titles(text)))
    normalized_name = canonicalize_name(strip_person_birth_details(strip_person_titles(name)))
    name_tokens = [token for token in transliterate_text(normalized_name).split() if len(token) > 1]
    text_tokens = [token for token in transliterate_text(normalized_text).split() if len(token) > 1]
    return tokens_contained_loosely(name_tokens, text_tokens)


def _extract_shareholder_marker(relationship: Relationship) -> str | None:
    evidence = relationship.evidence_text or ""
    pattern = rf"(?:^|\n)\s*([A-Z])\s+{re.escape(relationship.from_entity_name)}\b"
    match = re.search(pattern, evidence)
    return match.group(1) if match else None


def _contribution_amount_candidate_score(candidate: Any, snippet: str) -> tuple[int, int, int, float]:
    raw = normalize_whitespace(getattr(candidate, "raw_text", "") or "")
    compact = normalize_whitespace(snippet)
    end_position = compact.rfind(raw) if raw else -1
    near_capital_terms = 0
    if raw and end_position >= 0:
        window = compact[max(0, end_position - 32) : min(len(compact), end_position + len(raw) + 16)]
        near_capital_terms = int(
            bool(re.search(r"\b(stammeinlage|hierauf geleistet|kapital|einlage|share capital|contribution)\b", window, re.I))
        )
    looks_like_date = bool(re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", raw))
    return (
        int(getattr(candidate, "currency", None) is not None),
        near_capital_terms,
        int(end_position >= 0),
        -float(getattr(candidate, "amount", 0.0)) if looks_like_date else float(getattr(candidate, "amount", 0.0)),
    )


def select_best_contribution_amount(snippet: str) -> ParsedMoneyAmount | None:
    terminal = share_capital_parser.parse_contribution_line_amount(snippet)
    if terminal is not None:
        return ParsedMoneyAmount(
            amount=share_capital_parser.decimal_to_float(terminal.amount),
            currency=terminal.currency,
            raw_text=terminal.raw_text,
        )

    candidates = share_capital_parser.extract_money_amount_candidates(snippet)
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: _contribution_amount_candidate_score(candidate, snippet))
    return ParsedMoneyAmount(
        amount=share_capital_parser.decimal_to_float(best.amount),
        currency=best.currency,
        raw_text=best.raw_text,
    )


def _has_explicit_money_context(text: str) -> bool:
    compact = normalize_whitespace(text)
    if not compact:
        return False
    has_numeric_money_pattern = bool(
        re.search(r"(?:\b[A-Z]{3}\b|[€$£])\s*\d", compact)
        or re.search(r"\d\s*(?:\b[A-Z]{3}\b|[€$£])", compact)
        or re.search(r"\d[.'’,\s]\d{3}(?:[.,]\d{2})?", compact)
    )
    has_share_capital_context = bool(
        re.search(
            r"\b(stammeinlage|hierauf geleistet|kapital|einlage|share capital|contribution|eur|usd|chf|gbp|pln|czk|huf)\b",
            compact,
            re.I,
        )
        or re.search(r"[€$£]", compact)
    )
    if re.search(r"\bgeb\.?\b|\bgeboren\b|\b\d{2}\.\d{2}\.\d{4}\b", compact, re.I) and not has_share_capital_context:
        return False
    return has_numeric_money_pattern and has_share_capital_context


def recover_contributions_from_extracted_evidence(
    result: FinalUBOResult,
    ambiguities: list[str],
) -> list[dict[str, Any]]:
    """Recover contribution amounts only from explicit evidence already extracted."""

    shareholder_relationships = [
        relationship
        for relationship in result.relationships
        if relationship.relationship_type in {"shareholder_of", "owns"}
    ]
    if not shareholder_relationships:
        return []

    def source_scope(value: Any) -> tuple[str, str] | None:
        document_id = getattr(value, "source_document_id", None)
        source_file = getattr(value, "source_file", None)
        if isinstance(value, dict):
            document_id = value.get("source_document_id")
            source_file = value.get("source_file")
        if document_id:
            return ("document", str(document_id))
        if source_file:
            return ("file", str(source_file))
        return None

    def same_source(first: Any, second: Any) -> bool:
        first_scope = source_scope(first)
        second_scope = source_scope(second)
        return first_scope is not None and first_scope == second_scope

    relationship_scopes = {
        scope for relationship in shareholder_relationships if (scope := source_scope(relationship)) is not None
    }
    snippets: list[tuple[str, dict[str, Any]]] = []
    for relationship in shareholder_relationships:
        for snippet in split_parser_fallback_snippets(relationship.evidence_text):
            snippets.append(
                (
                    snippet,
                    {
                        "source_document_id": relationship.source_document_id,
                        "source_file": relationship.source_file,
                        "page": relationship.page,
                        "extraction_method": relationship.extraction_method,
                    },
                )
            )
    # Free-form ambiguity strings have no transport identity. They are safe as
    # a fallback only when this result contains at most one source document.
    if len(relationship_scopes) <= 1:
        for ambiguity in ambiguities:
            for snippet in split_parser_fallback_snippets(ambiguity):
                snippets.append((snippet, {}))

    recovered: dict[tuple[tuple[str, str] | None, str], dict[str, Any]] = {}
    for relationship in shareholder_relationships:
        rel_key = (source_scope(relationship), canonicalize_name(relationship.from_entity_name))
        for snippet, snippet_context in snippets:
            if snippet_context and not same_source(relationship, snippet_context):
                continue
            if not _matches_relationship_name(snippet, relationship.from_entity_name):
                continue
            if not _has_explicit_money_context(snippet):
                continue
            # Birth dates and row markers often precede the actual contribution.
            parsed_amount = select_best_contribution_amount(snippet)
            if parsed_amount is None:
                continue
            recovered[rel_key] = {
                "name": relationship.from_entity_name,
                "amount": parsed_amount.amount,
                "currency": parsed_amount.currency,
                "ownership_percent": normalize_ownership_percent(snippet),
                "evidence_text": snippet,
                "page": relationship.page if relationship.page is not None else snippet_context.get("page"),
                "source_file": relationship.source_file or snippet_context.get("source_file"),
                "source_document_id": relationship.source_document_id
                or snippet_context.get("source_document_id"),
                "extraction_method": relationship.extraction_method
                or snippet_context.get("extraction_method"),
                "source_kind": "llm_evidence_fallback",
                "decision_trace": ["matched_relationship_name_to_evidence_amount"],
            }
            break

    if len(recovered) == len(shareholder_relationships):
        return list(recovered.values())

    marker_map = {
        marker: relationship
        for relationship in shareholder_relationships
        if (marker := _extract_shareholder_marker(relationship))
    }
    each_pattern = re.compile(
        r"(?P<amount>(?:EUR|USD|CHF|GBP|PLN|CZK|HUF|€|\$|£)?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?)\s*"
        r"(?:each|je)\s*(?:for|fuer|für)\s*(?P<labels>[A-Z](?:\s*,\s*[A-Z])*(?:\s*(?:and|und)\s*[A-Z])?)",
        re.I,
    )
    generic_each_pattern = re.compile(
        r"(?P<amount>(?:EUR|USD|CHF|GBP|PLN|CZK|HUF|€|\$|£)?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?)\s*"
        r"(?:each|je)\b",
        re.I,
    )
    for ambiguity in ambiguities if len(relationship_scopes) <= 1 else []:
        for snippet in split_parser_fallback_snippets(ambiguity):
            match = each_pattern.search(snippet)
            if match:
                parsed_amount = select_best_contribution_amount(match.group("amount"))
                if parsed_amount is None:
                    continue
                label_tail_parts = re.split(r"\b(?:for|fuer|für)\b", snippet, maxsplit=1, flags=re.I)
                label_tail = label_tail_parts[1] if len(label_tail_parts) > 1 else match.group("labels")
                labels = [label.upper() for label in re.findall(r"\b([A-Z])\b", label_tail)]
                for label in labels:
                    relationship = marker_map.get(label)
                    if not relationship:
                        continue
                    rel_key = (source_scope(relationship), canonicalize_name(relationship.from_entity_name))
                    recovered.setdefault(
                        rel_key,
                        {
                            "name": relationship.from_entity_name,
                            "amount": parsed_amount.amount,
                            "currency": parsed_amount.currency,
                            "ownership_percent": normalize_ownership_percent(snippet),
                            "evidence_text": snippet,
                            "page": relationship.page,
                            "source_file": relationship.source_file,
                            "source_document_id": relationship.source_document_id,
                            "extraction_method": relationship.extraction_method,
                            "source_kind": "llm_evidence_fallback",
                            "decision_trace": [f"matched_shareholder_marker:{label}"],
                        },
                    )
                continue

            generic_each_match = generic_each_pattern.search(snippet)
            if not generic_each_match or not re.search(r"\bshareholders?\b|\bgesellschafter", snippet, re.I):
                continue
            parsed_amount = select_best_contribution_amount(generic_each_match.group("amount"))
            if parsed_amount is None:
                continue
            for relationship in shareholder_relationships:
                rel_key = (source_scope(relationship), canonicalize_name(relationship.from_entity_name))
                recovered.setdefault(
                    rel_key,
                    {
                        "name": relationship.from_entity_name,
                        "amount": parsed_amount.amount,
                        "currency": parsed_amount.currency,
                        "ownership_percent": normalize_ownership_percent(snippet),
                        "evidence_text": snippet,
                        "page": relationship.page,
                        "source_file": relationship.source_file,
                        "source_document_id": relationship.source_document_id,
                        "extraction_method": relationship.extraction_method,
                        "source_kind": "llm_evidence_fallback",
                        "decision_trace": ["matched_generic_equal_contribution_note"],
                    },
                )

    return list(recovered.values())


def normalize_person_entity(entity: Entity) -> Entity:
    if entity.entity_type != "person":
        return entity
    payload = entity.model_dump()
    cleaned_name = strip_person_birth_details(strip_person_titles(entity.name))
    payload["name"] = cleaned_name or entity.name
    payload["canonical_name"] = canonicalize_name(
        strip_person_birth_details(strip_person_titles(entity.canonical_name or entity.name))
    )
    return Entity.model_validate(payload)
