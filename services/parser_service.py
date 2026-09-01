"""Deterministic parser-first helpers for register-style ownership documents.

This module keeps line-oriented parsing, share-capital parsing, and evidence
fallback recovery together so HTTP/job orchestration can stay out of the
document-shape details.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from config.jurisdictions import (
    detect_legal_form,
    extract_registration_number_with_jurisdiction,
    infer_jurisdiction,
    strip_person_titles,
)
from config.runtime import DocumentSegment, ParsedMoneyAmount
from domain.normalization import (
    canonicalize_name,
    normalize_company_display_name,
    normalize_whitespace,
    tokens_contained_loosely,
    transliterate_text,
)
from parsers import share_capital as share_capital_parser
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
    evidence_text = full_text[:1200]

    entities = [
        build_parser_entity(
            name=display_person_name,
            evidence_text=evidence_text,
            source_file=source_file,
            page=page,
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


def extract_shareholder_contributions(segments: list[DocumentSegment]) -> list[dict[str, Any]]:
    return [
        share_capital_parser.contribution_to_public_dict(entry)
        for entry in share_capital_parser.extract_shareholder_contributions_details(segments)
    ]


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
) -> Entity:
    resolved_type = entity_type or infer_entity_type_from_name(name)
    normalized_name = normalize_whitespace(name)
    if resolved_type == "company":
        normalized_name = normalize_company_display_name(normalized_name)
        canonical_name = canonicalize_name(normalized_name)
    else:
        normalized_name = strip_person_birth_details(strip_person_titles(normalized_name)) or normalized_name
        canonical_name = canonicalize_name(strip_person_birth_details(strip_person_titles(normalized_name)))

    # Person lines in register excerpts routinely sit next to the filing number
    # of the target company. Carrying that number onto people pollutes later
    # IDs and response payloads, so only non-person entities may infer a
    # registration number from broad line evidence.
    if resolved_type == "person":
        registration = registration_number
    else:
        registration = registration_number or extract_registration_number(evidence_text)
    legal_form = detect_legal_form(name) if resolved_type == "company" else None
    if jurisdiction is None:
        jurisdiction = infer_jurisdiction(registration, name, evidence_text) or ("AT" if legal_form else None)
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
            "page": page,
            "evidence_text": evidence_text,
            "confidence": "high",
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
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": f"parser-rel-{uuid.uuid4()}",
            "from_entity_name": normalize_whitespace(from_name),
            "to_entity_name": normalize_whitespace(to_name),
            "relationship_type": relationship_type,
            "ownership_percent": ownership_percent,
            "ownership_basis": "direct" if ownership_percent is not None else "unknown",
            "source_file": source_file,
            "page": page,
            "evidence_text": evidence_text,
            "confidence": confidence,
        }
    )


def strip_registry_enumerator(text: str, *, allow_alpha_marker: bool = False) -> str:
    """Remove list markers before register lines are treated as values."""

    compact = normalize_whitespace(text)
    if not compact:
        return ""
    compact = re.sub(r"^\d{1,2}[.)]?\s+", "", compact)
    if allow_alpha_marker:
        compact = re.sub(r"^[A-Z]\s+", "", compact)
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
)


def _looks_like_management_name_noise(text: str) -> bool:
    compact = transliterate_text(normalize_whitespace(text))
    if not compact:
        return True
    return any(re.search(pattern, compact, re.I) for pattern in MANAGEMENT_NAME_NOISE_PATTERNS)


def parse_register_subject_entity(segments: list[DocumentSegment]) -> Entity | None:
    # Formation deeds and notarised incorporation records often begin with a
    # long intro naming the notary, venue, and third-party host company before
    # the actual "Die Firma der Gesellschaft lautet ..." clause appears. Scan
    # for those explicit company-introducing phrases before falling back to the
    # generic register heuristics.
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for index, line in enumerate(lines):
            normalized_line = transliterate_text(line)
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
                        return build_parser_entity(
                            name=company_name,
                            evidence_text=f"{line}\n{candidate}",
                            source_file=segment.source_file,
                            page=segment.page,
                            entity_type="company",
                            registration_number=extract_registration_number(segment.text),
                            jurisdiction=infer_jurisdiction(segment.text, company_name, candidate),
                        )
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
                    return build_parser_entity(
                        name=company_name,
                        evidence_text=pipe_delimited_company.group(0),
                        source_file=segment.source_file,
                        page=segment.page,
                        entity_type="company",
                        registration_number=extract_registration_number(segment.text),
                        jurisdiction=infer_jurisdiction(segment.text, company_name, pipe_delimited_company.group(0)),
                    )
            inline_labeled_firma_match = re.search(
                rf"\bfirma\s+\d+\s+(?P<name>(?:[A-ZÄÖÜ][\w().,&/-]*\s+){{0,6}}{COMPANY_NAME_SUFFIX_PATTERN})\b",
                compact_text,
                re.I,
            )
            if inline_labeled_firma_match:
                company_name = strip_registry_enumerator(inline_labeled_firma_match.group("name"))
                if _looks_like_company_name_candidate(company_name):
                    return build_parser_entity(
                        name=company_name,
                        evidence_text=inline_labeled_firma_match.group(0),
                        source_file=segment.source_file,
                        page=segment.page,
                        entity_type="company",
                        registration_number=extract_registration_number(segment.text),
                        jurisdiction=infer_jurisdiction(segment.text, company_name, inline_labeled_firma_match.group(0)),
                    )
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
                    return build_parser_entity(
                        name=company_name,
                        evidence_text=inline_firma_match.group(0),
                        source_file=segment.source_file,
                        page=segment.page,
                        entity_type="company",
                        registration_number=extract_registration_number(segment.text),
                        jurisdiction=infer_jurisdiction(segment.text, company_name, inline_firma_match.group(0)),
                    )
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
                        return build_parser_entity(
                            name=cleaned_candidate,
                            evidence_text=f"{line}\n{candidate}",
                            source_file=segment.source_file,
                            page=segment.page,
                            entity_type="company",
                            registration_number=extract_registration_number(segment.text),
                            jurisdiction=infer_jurisdiction(segment.text, cleaned_candidate, candidate),
                        )
        for line in lines[:5]:
            cleaned_line = strip_registry_enumerator(line)
            if _looks_like_company_name_candidate(cleaned_line):
                return build_parser_entity(
                    name=cleaned_line,
                    evidence_text=line,
                    source_file=segment.source_file,
                    page=segment.page,
                    entity_type="company",
                    registration_number=extract_registration_number(segment.text),
                    jurisdiction=infer_jurisdiction(segment.text, cleaned_line, line),
                )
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
                        r"^(?:\d+\s+)?(gesellschafter|kapital|vertretungsbefugnis|geschaeftsfuehrer|verwaltungsrat|rechtsform|sitz|geschaeftszweig|geschaftszweig|handelsregister|firmenbuch)\b",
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


def parse_management_names(segments: list[DocumentSegment]) -> list[tuple[str, str, int | None]]:
    recovered: list[tuple[str, str, int | None]] = []
    seen: set[str] = set()
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        in_management_block = False
        for line in lines:
            normalized_line = transliterate_text(line)
            inline_match = re.search(
                r"\b(?:geschaeftsfuehrer|gesch[aä]ftsf[üu]hrer|director|vorstand|board member)\b"
                r".{0,32}?\b(?P<name>[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.-]+(?:\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.-]+)+)"
                r"(?:,\s*geb\.?\s*\d{2}\.\d{2}\.\d{4})?",
                line,
                re.I,
            )
            if inline_match:
                inline_name = strip_registry_enumerator(
                    strip_person_birth_details(normalize_whitespace(inline_match.group("name"))),
                    allow_alpha_marker=True,
                )
                if _looks_like_management_name_noise(inline_name):
                    inline_name = ""
                normalized = canonicalize_name(strip_person_birth_details(strip_person_titles(inline_name)))
                if normalized and normalized not in seen:
                    recovered.append((inline_name, line, segment.page))
                    seen.add(normalized)
            if re.match(
                r"^(?:\d+\s+)?(geschaeftsfuehrer|gesch[aä]ftsf[üu]hrer|director|vorstand|board member)\b",
                normalized_line,
                re.I,
            ):
                in_management_block = True
                continue
            if in_management_block and re.match(
                r"^(?:\d+\s+)?(gesellschafter|kapital|rechtsform|sitz|geschaeftsanschrift|gesch[aä]ftsanschrift|handelsregister|firmenbuch|fn\b|uid\b)",
                normalized_line,
                re.I,
            ):
                in_management_block = False
                continue
            if not in_management_block or not looks_like_shareholder_name_line(line):
                continue
            cleaned_line = strip_registry_enumerator(line, allow_alpha_marker=True)
            if _looks_like_management_name_noise(cleaned_line):
                continue
            normalized = canonicalize_name(strip_person_birth_details(strip_person_titles(cleaned_line)))
            if normalized in seen:
                continue
            recovered.append((cleaned_line, line, segment.page))
            seen.add(normalized)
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

    snippets: list[tuple[str, str | None, int | None]] = []
    for relationship in shareholder_relationships:
        for snippet in split_parser_fallback_snippets(relationship.evidence_text):
            snippets.append((snippet, relationship.source_file, relationship.page))
    for ambiguity in ambiguities:
        for snippet in split_parser_fallback_snippets(ambiguity):
            snippets.append((snippet, None, None))

    recovered: dict[str, dict[str, Any]] = {}
    for relationship in shareholder_relationships:
        rel_key = canonicalize_name(relationship.from_entity_name)
        for snippet, source_file, page in snippets:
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
                "page": relationship.page if relationship.page is not None else page,
                "source_file": relationship.source_file or source_file,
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
    for ambiguity in ambiguities:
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
                    rel_key = canonicalize_name(relationship.from_entity_name)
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
                rel_key = canonicalize_name(relationship.from_entity_name)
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
