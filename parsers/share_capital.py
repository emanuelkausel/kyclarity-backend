"""Deterministic share-capital and contribution parsing helpers.

The LLM can identify candidate shareholders and roles, but corporate registers
often encode ownership through capital contributions rather than explicit
percentages. This module recovers those values with conservative heuristics so
downstream UBO logic does not depend on model guesses.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Protocol, Sequence

from config.jurisdictions import CAPITAL_LABEL_PATTERNS, OWNERSHIP_TERMS, strip_person_titles

CONTRIBUTION_HEADER_PATTERNS = (
    r"gesellschafter/?in.*stammeinlage",
    r"shareholders?.*(capital|contribution|holding|ownership)",
    r"shareholder register",
    r"capital subscribed",
    r"capital paid",
    r"capital contribution",
    r"apports?",
    r"associ[ée]s?.*apports?",
    r"soci[ée]taires?.*apports?",
    r"quote",
)

TOTAL_LINE_PATTERNS = (
    r"^summen?:",
    r"^sum(?:me)?:",
    r"^gesamt(?:summe)?:",
    r"^total(?:e)?:",
    r"^totale:",
)

ADMINISTRATIVE_LINE_PATTERNS = (
    r"^seite\s+\d+\s+von\s+\d+$",
    r"^antrag auf\b",
    r"\beingetragen am\b",
    r"\beingelangt am\b",
    r"\bgeschäftsfall\b",
    r"\bgültige identnummer\b",
    r"\bgültige euid\b",
    r"\beuid:\b",
    r"\bidentnummer:\b",
    r"\bzum\s+\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
)

OWNERSHIP_CONTEXT_PATTERNS = (
    *OWNERSHIP_TERMS,
    r"\bstammeinlage",
    r"\bcapital contribution",
    r"\bapports?\b",
    r"\bownership\b",
    r"\bowned by\b",
)

CURRENCY_SYMBOL_TO_CODE = {
    "€": "EUR",
    "$": "USD",
    "£": "GBP",
    "CHF": "CHF",
    "PLN": "PLN",
    "CZK": "CZK",
    "HUF": "HUF",
}

GENERIC_CURRENCY_PATTERN = re.compile(
    r"\b(EUR|USD|CHF|GBP|PLN|CZK|HUF|AUD|CAD|JPY|SEK|NOK|DKK|RON|BGN|RSD|TRY|CNY|HKD|SGD)\b|[€$£]"
)
SUPPORTED_CURRENCY_PATTERN = r"(?:EUR|USD|CHF|GBP|PLN|CZK|HUF|AUD|CAD|JPY|SEK|NOK|DKK|RON|BGN|RSD|TRY|CNY|HKD|SGD|[€$£])"
CAPITAL_LABEL_REGEX = re.compile(r"(?:" + "|".join(f"(?:{pattern})" for pattern in CAPITAL_LABEL_PATTERNS) + r")", re.I)
SECTION_BREAK_REGEX = re.compile(
    r"\b(?:stichtag|geschaeftsfuehrer/?in|geschäftsführer/?in|gesellschafter/?in|personen|vollzugsübersicht|volla?zugsuebersicht|"
    r"geschaeftsanschrift|geschäftsanschrift|geschaeftszweig|geschäftszweig|rechtsform|firma|information der)\b",
    re.I,
)
LEGAL_FORMISH_TOKEN_REGEX = re.compile(
    r"\b(?:\w*gmb[a-z]{0,4}|\w*gesmb[a-z]{0,4}|mbh[a-z]{0,3}|ag|kg|og|llc|ltd|limited|inc|corp(?:oration)?|holding|stiftung)\b",
    re.I,
)


class SegmentLike(Protocol):
    source_file: str | None
    page: int | None
    text: str


@dataclass(frozen=True)
class ParsedMoneyAmount:
    """A parsed money candidate plus the trace of why it was chosen."""

    amount: Decimal
    currency: str | None
    raw_text: str
    source_kind: str
    decision_trace: tuple[str, ...]


@dataclass(frozen=True)
class ShareCapitalExtraction:
    """The best capital amount found for a document plus provenance metadata."""

    amount: Decimal | None
    evidence_text: str | None
    source_kind: str | None
    decision_trace: tuple[str, ...]


@dataclass(frozen=True)
class RawShareholderEntry:
    """A document-near shareholder contribution candidate before normalization."""

    name: str
    amount: Decimal
    currency: str | None
    ownership_percent: Decimal | None
    evidence_text: str
    page: int | None
    source_file: str | None
    source_kind: str
    decision_trace: tuple[str, ...]


@dataclass(frozen=True)
class SharePercentageDecision:
    """Final ownership percentage decision for one shareholder candidate."""

    percent: Decimal
    source_kind: str
    decision_trace: tuple[str, ...]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def detect_currency(value: str | None) -> str | None:
    """Detect the first supported currency marker in a free-form string."""

    text = normalize_whitespace(value or "")
    if not text:
        return None
    match = GENERIC_CURRENCY_PATTERN.search(text)
    if not match:
        return None
    token = match.group(0)
    return CURRENCY_SYMBOL_TO_CODE.get(token, token.upper())


def strip_person_birth_details(name: str) -> str:
    cleaned = re.sub(r",?\s*\bgeb(?:oren)?\.?\s*(?:am\s*)?\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "", name, flags=re.I)
    cleaned = re.sub(r"\bgeboren am\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r",?\s*\bgeb(?:oren)?\.?\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "", cleaned)
    return normalize_whitespace(cleaned.strip(" ,;:-"))


def normalize_shareholder_name_candidate(text: str) -> str:
    cleaned = re.sub(r"^[A-Z]\s+", "", text or "")
    cleaned = re.sub(r"\(.*?\)", "", cleaned)
    cleaned = re.sub(r"\.{2,}\s*(?:[A-Z]{3}|[€$£])?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?\s*$", "", cleaned)
    cleaned = GENERIC_CURRENCY_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s+[0-9][0-9\s.'’,]*(?:[.,]\d{2})?\s*$", "", cleaned)
    # OCR often mutates legal forms and a few short alpha-numeric company
    # stems. Normalize only the narrow variants we have seen in register pages
    # so downstream entity resolution can match deterministic parser output
    # back onto the canonical company entities.
    cleaned = re.sub(r"\bgmb(?:it|1t|lt|rt)\b", "GmbH", cleaned, flags=re.I)
    cleaned = re.sub(r"gesmb(?:r|n|m)\b", "GesmbH", cleaned, flags=re.I)
    cleaned = re.sub(r"\bwi(?=\s+omnichannel\b)", "W1", cleaned, flags=re.I)
    cleaned = re.sub(r"\bholdng(?=\s+gmbh\b)", "Holding", cleaned, flags=re.I)
    cleaned = strip_person_titles(cleaned)
    cleaned = strip_person_birth_details(cleaned)
    return normalize_whitespace(cleaned.strip(" .,-:;|"))


def is_administrative_line(text: str | None) -> bool:
    compact = normalize_whitespace(text or "")
    if not compact:
        return False
    return any(re.search(pattern, compact, re.I) for pattern in ADMINISTRATIVE_LINE_PATTERNS)


def is_plausible_shareholder_name(name: str | None) -> bool:
    cleaned = normalize_shareholder_name_candidate(name or "")
    if not cleaned:
        return False
    if is_administrative_line(cleaned):
        return False
    lowered = cleaned.lower()
    if re.fullmatch(r"[a-z]{1,4}", lowered):
        return False
    tokens = [token for token in re.split(r"\s+", lowered) if token]
    alpha_tokens = [token for token in tokens if re.search(r"[a-zà-ÿ]", token)]
    if len(alpha_tokens) >= 2:
        return True
    if len(alpha_tokens) == 1:
        token = alpha_tokens[0]
        if len(token) < 5:
            return False
        if re.search(r"(gmbh|gesmbh|ag|ltd|limited|llc|inc|corp|corporation|plc|sa|sarl|oy|ab|kg|kgaa|bv|nv)$", token):
            return True
    return False


def has_ownership_context(text: str | None) -> bool:
    compact = normalize_whitespace(text or "")
    if not compact:
        return False
    return any(re.search(pattern, compact, re.I) for pattern in OWNERSHIP_CONTEXT_PATTERNS)


def is_valid_shareholder_candidate(name: str | None, evidence_text: str | None) -> bool:
    if not is_plausible_shareholder_name(name):
        return False
    if is_administrative_line(evidence_text):
        return False
    return True


def is_total_line(text: str) -> bool:
    return any(re.search(pattern, text or "", re.I) for pattern in TOTAL_LINE_PATTERNS)


def looks_like_contribution_header(text: str) -> bool:
    return any(re.search(pattern, text or "", re.I) for pattern in CONTRIBUTION_HEADER_PATTERNS)


def looks_like_capital_line(text: str) -> bool:
    return any(re.search(pattern, text or "", re.I) for pattern in CAPITAL_LABEL_PATTERNS)


def looks_like_shareholder_name_line(text: str) -> bool:
    compact = normalize_whitespace(text)
    if not compact or is_total_line(compact) or looks_like_capital_line(compact):
        return False
    if is_administrative_line(compact):
        return False
    if re.search(r"\bgeb(?:oren)?\.?\b|\bgeboren am\b", compact, re.I):
        return True
    if parse_money_amount(compact):
        return False
    if looks_like_contribution_header(compact):
        return False
    return bool(re.search(r"[A-Za-zÀ-ÿ]", compact))


def _parse_localized_decimal(raw_number: str) -> Decimal | None:
    candidate = normalize_whitespace(raw_number).replace(" ", "").replace("'", "").replace("’", "")
    if not candidate:
        return None
    last_dot = candidate.rfind(".")
    last_comma = candidate.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        decimal_sep, thousands_sep = (".", ",") if last_dot > last_comma else (",", ".")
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
        numeric = Decimal(normalized)
    except InvalidOperation:
        return None
    return numeric if numeric > 0 else None


def _normalize_percent_value(value: Any) -> Decimal | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if Decimal("0") <= value <= Decimal("100") else None
    if isinstance(value, int):
        numeric = Decimal(value)
        return numeric if Decimal("0") <= numeric <= Decimal("100") else None
    if isinstance(value, float):
        numeric = Decimal(str(value))
        return numeric if Decimal("0") <= numeric <= Decimal("100") else None

    text = normalize_whitespace(str(value)).lower()
    if not text:
        return None
    if any(token in text for token in ("eur", "€", "usd", "chf", "gbp", "pln")):
        return None
    text = text.replace("o/o", "%").replace("°/o", "%")
    text = re.sub(r"percent(age)?|prozent", "%", text)
    has_percent_marker = "%" in text
    text = re.sub(r"(?<=\d)\s*[,;]\s*(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*%\s*", "%", text)
    if not has_percent_marker and not re.fullmatch(r"\d{1,3}(?:[.,]\d{1,4})?", text):
        return None
    match = re.search(r"(\d{1,3}(?:\.\d{1,4})?)\s*%?", text)
    if not match:
        return None
    try:
        numeric = Decimal(match.group(1))
    except InvalidOperation:
        return None
    return numeric if Decimal("0") <= numeric <= Decimal("100") else None


def extract_inline_percentage(text: str | None) -> Decimal | None:
    return _normalize_percent_value(text)


def extract_money_amount_candidates(value: str | None) -> list[ParsedMoneyAmount]:
    text = normalize_whitespace(value or "")
    if not text:
        return []
    # Register excerpts often end amount-bearing sentences with a trailing
    # period, e.g. "Stammkapital EUR 36.000,00.". Strip only terminal
    # punctuation that cannot be part of the numeric value so the parser still
    # matches the underlying money amount.
    text = re.sub(r"(?<=\d)[\.,;:](?=\s|$)", "", text)

    amount_pattern = r"([0-9][0-9\s.'’,]*(?:[.,]\d{2})?)"
    candidates: list[ParsedMoneyAmount] = []
    seen: set[tuple[Decimal, str | None, str]] = set()
    patterns = [
        rf"(?P<currency>{SUPPORTED_CURRENCY_PATTERN})\s*(?P<amount>{amount_pattern})",
        rf"(?P<amount>{amount_pattern})\s*(?P<currency>{SUPPORTED_CURRENCY_PATTERN})",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            numeric = _parse_localized_decimal(match.group("amount"))
            if numeric is None:
                continue
            currency = CURRENCY_SYMBOL_TO_CODE.get(match.group("currency"), match.group("currency").upper())
            trace = ("currency_bound_match", f"raw:{normalize_whitespace(match.group(0))}")
            candidate = ParsedMoneyAmount(
                amount=numeric,
                currency=currency,
                raw_text=normalize_whitespace(match.group(0)),
                source_kind="document_explicit",
                decision_trace=trace,
            )
            key = (candidate.amount, candidate.currency, candidate.raw_text)
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)

    for match in re.finditer(amount_pattern, text):
        raw_number = match.group(1)
        if re.fullmatch(r"\d{1,3}", raw_number):
            continue
        numeric = _parse_localized_decimal(raw_number)
        if numeric is None:
            continue
        candidate = ParsedMoneyAmount(
            amount=numeric,
            currency=detect_currency(text),
            raw_text=normalize_whitespace(raw_number),
            source_kind="fallback_candidate_selection",
            decision_trace=("bare_amount_match", f"raw:{normalize_whitespace(raw_number)}"),
        )
        key = (candidate.amount, candidate.currency, candidate.raw_text)
        if key not in seen:
            candidates.append(candidate)
            seen.add(key)
    return candidates


def select_best_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    """Choose the most plausible amount from one noisy text fragment.

    Register exports often mix line numbers, repeated totals, and real money
    values on the same line. The scoring intentionally prefers currency-bound
    numbers and larger capital-like amounts over small ordinals.
    """

    candidates = extract_money_amount_candidates(value)
    if not candidates:
        return None
    selected = max(
        candidates,
        key=lambda item: (
            item.currency is not None,
            len(re.sub(r"\D", "", item.raw_text)),
            item.amount,
        ),
    )
    if len(candidates) == 1:
        return selected
    trace = (*selected.decision_trace, f"candidate_count:{len(candidates)}", "selected_highest_priority_candidate")
    return ParsedMoneyAmount(
        amount=selected.amount,
        currency=selected.currency,
        raw_text=selected.raw_text,
        source_kind="fallback_candidate_selection",
        decision_trace=trace,
    )


def parse_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    return select_best_money_amount(value)


def parse_contribution_line_amount(value: str | None) -> ParsedMoneyAmount | None:
    """Prefer the terminal money amount on a contribution row.

    Register lines often contain person metadata such as dates of birth before
    the actual contribution amount. For shareholder rows we therefore prefer a
    currency-bound amount at the end of the line instead of the globally best
    numeric candidate.
    """

    text = normalize_whitespace(value or "")
    if not text:
        return None
    terminal_patterns = (
        rf"(({SUPPORTED_CURRENCY_PATTERN})\s*[0-9][0-9\s.'’,]*(?:[.,]\d{{2}})?)\s*$",
        rf"([0-9][0-9\s.'’,]*(?:[.,]\d{{2}})?\s*({SUPPORTED_CURRENCY_PATTERN}))\s*$",
    )
    for pattern in terminal_patterns:
        match = re.search(pattern, text, re.I)
        if not match:
            continue
        parsed = select_best_money_amount(match.group(1))
        if parsed is not None:
            return parsed
    return None


def _capital_scope_candidates(text: str) -> list[str]:
    """Return short capital-focused snippets instead of whole OCR pages.

    OCR-heavy register pages may flatten an entire page into one long line.
    Feeding the whole line into generic amount selection causes dates or
    filing numbers to outrank the actual capital value. We therefore scope the
    search to a short window after each capital label and stop before the next
    major section heading.
    """

    compact = normalize_whitespace(text)
    if not compact:
        return []
    snippets: list[str] = []
    for match in CAPITAL_LABEL_REGEX.finditer(compact):
        tail = compact[match.end() : match.end() + 320]
        stop = SECTION_BREAK_REGEX.search(tail)
        scoped_tail = tail[: stop.start()] if stop else tail
        snippet = normalize_whitespace(f"{compact[match.start():match.end()]} {scoped_tail}")
        if snippet:
            snippets.append(snippet)
    return snippets


def _extract_label_adjacent_capital_amount(snippet: str) -> ParsedMoneyAmount | None:
    """Prefer the first money amount immediately following a capital label.

    OCR-flattened register pages often place filing dates and reference numbers
    later in the same line. For capital extraction we want the first
    label-adjacent amount rather than the globally largest digit sequence.
    """

    compact = normalize_whitespace(snippet)
    if not compact:
        return None
    label_match = CAPITAL_LABEL_REGEX.search(compact)
    if not label_match:
        return None
    tail = compact[label_match.end() : label_match.end() + 220]
    for match in re.finditer(
        rf"(?P<currency>{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*(?P<amount>[1-9][0-9]{{0,2}}(?:[.,][0-9]{{3}})+(?:[.,]\d{{2}})?|[1-9][0-9]{{3,}}(?:[.,]\d{{2}})?)",
        tail,
        re.I,
    ):
        numeric = _parse_localized_decimal(match.group("amount"))
        if numeric is None:
            continue
        currency = detect_currency(match.group("currency"))
        return ParsedMoneyAmount(
            amount=numeric,
            currency=currency,
            raw_text=normalize_whitespace(match.group(0)),
            source_kind="document_explicit",
            decision_trace=("capital_label_adjacent_amount", f"raw:{normalize_whitespace(match.group(0))}"),
        )
    return None


def _extract_first_row_amount(row_text: str) -> ParsedMoneyAmount | None:
    """Parse the first contribution-like amount inside a single OCR row chunk."""

    compact = normalize_whitespace(row_text)
    if not compact:
        return None
    explicit_window = compact[:80]
    for match in re.finditer(
        rf"(?P<currency>{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*(?P<amount>[0-9]{{1,3}}(?:[.,][0-9]{{3}})+(?:[.,]\d{{2}})?|[1-9][0-9]{{3,}}(?:[.,]\d{{2}})?)",
        explicit_window,
        re.I,
    ):
        numeric = _parse_localized_decimal(match.group("amount"))
        if numeric is None:
            continue
        currency = detect_currency(match.group("currency"))
        return ParsedMoneyAmount(
            amount=numeric,
            currency=currency,
            raw_text=normalize_whitespace(match.group(0)),
            source_kind="document_explicit",
            decision_trace=("inline_row_first_amount", f"raw:{normalize_whitespace(match.group(0))}"),
        )
    for match in re.finditer(r"[1-9][0-9]{0,2}(?:[.,][0-9]{3})+(?:[.,]\d{2})?|[1-9][0-9]{3,}(?:[.,]\d{2})?", compact):
        raw_amount = match.group(0)
        digits = re.sub(r"\D", "", raw_amount)
        if len(digits) < 4:
            continue
        numeric = _parse_localized_decimal(raw_amount)
        if numeric is None or numeric < Decimal("100"):
            continue
        return ParsedMoneyAmount(
            amount=numeric,
            currency=detect_currency(compact[: match.end() + 8]),
            raw_text=normalize_whitespace(raw_amount),
            source_kind="fallback_candidate_selection",
            decision_trace=("inline_row_bare_amount", f"raw:{normalize_whitespace(raw_amount)}"),
        )
    return None


def _truncate_inline_name(value: str) -> str:
    """Trim OCR noise after the actual shareholder name inside one row chunk."""

    compact = normalize_whitespace(value)
    if not compact:
        return ""
    birth_match = re.search(r".*?\bgeb(?:oren)?\.?\s*(?:am\s*)?\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", compact, re.I)
    if birth_match:
        compact = birth_match.group(0)
    else:
        last_legal_form_match = None
        for match in LEGAL_FORMISH_TOKEN_REGEX.finditer(compact):
            last_legal_form_match = match
        if last_legal_form_match is not None:
            compact = compact[: last_legal_form_match.end()]
    # OCR often appends tiny garbage tokens between the holder name and the
    # first amount (for example "u Ben EOR"). Strip only very short tail
    # tokens so we keep real company stems intact.
    compact = re.sub(r"(?:\s+[A-Za-z]{1,3}){1,3}\s*$", "", compact)
    return normalize_shareholder_name_candidate(compact)


def _extract_inline_contribution_rows(segment: SegmentLike) -> list[RawShareholderEntry]:
    """Recover shareholder rows from OCR pages that lost their line breaks."""

    compact = normalize_whitespace(segment.text)
    if not compact or "\n" in segment.text:
        return []
    header_match = None
    for pattern in CONTRIBUTION_HEADER_PATTERNS:
        header_match = re.search(pattern, compact, re.I)
        if header_match:
            break
    if header_match is None:
        synthetic_header = re.search(r"\b(stammeinlage|share capital|capital contribution)\b", compact, re.I)
        if synthetic_header and re.search(r"\b(gesellschafter|shareholder)\b", compact, re.I):
            header_match = synthetic_header
        else:
            return []

    section = compact[header_match.end() :]
    stop = re.search(r"\b(?:summen?|personen|vollzugsübersicht|vollzugsuebersicht|information der)\b", section, re.I)
    if stop:
        section = section[: stop.start()]
    section = normalize_whitespace(section)
    if not section:
        return []

    rows: list[RawShareholderEntry] = []
    row_pattern = re.compile(r"(?:^|\s)(?P<label>[A-Z©])\s+(?P<body>.+?)(?=(?:\s+[A-Z©]\s+[A-Za-zÀ-ÿ])|\Z)", re.S)
    for match in row_pattern.finditer(section):
        body = normalize_whitespace(match.group("body"))
        if not body:
            continue
        amount_match = _extract_first_row_amount(body)
        if amount_match is None:
            continue
        name_candidate = _truncate_inline_name(body[: body.find(amount_match.raw_text)] if amount_match.raw_text in body else body)
        if not is_valid_shareholder_candidate(name_candidate, body):
            continue
        rows.append(
            RawShareholderEntry(
                name=name_candidate,
                amount=amount_match.amount,
                currency=amount_match.currency,
                ownership_percent=extract_inline_percentage(body),
                evidence_text=body,
                page=segment.page,
                source_file=segment.source_file,
                source_kind="document_explicit",
                decision_trace=("single_line_ocr_contribution_block", *amount_match.decision_trace),
            )
        )
    if rows:
        return rows

    # Liechtenstein register excerpts sometimes flatten one entire shareholder
    # grid into a single OCR line without row labels. Recover the company name
    # and the subscribed contribution from the amount-name table sequence.
    grid_pattern = re.compile(
        rf"(?P<capital>(?:{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*[1-9][0-9]{{0,2}}(?:[.,][0-9]{{3}})+(?:[.,]\d{{2}})?|"
        rf"(?:{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*[1-9][0-9]{{3,}}(?:[.,]\d{{2}})?)\s*[|/]\s*\d+\s*"
        rf"(?P<contribution>(?:{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*[1-9][0-9]{{0,2}}(?:[.,][0-9]{{3}})+(?:[.,]\d{{2}})?|"
        rf"(?:{SUPPORTED_CURRENCY_PATTERN}|[A-Z]{{3}})\s*[1-9][0-9]{{3,}}(?:[.,]\d{{2}})?)\s*[|/]\s*"
        rf"(?P<name>.+?(?:GmbH|GesmbH|AG|KG|OG|OHG|LLC|Ltd|Limited))\b",
        re.I,
    )
    for match in grid_pattern.finditer(section):
        contribution_amount = select_best_money_amount(match.group("contribution"))
        if contribution_amount is None:
            continue
        name_candidate = _truncate_inline_name(match.group("name"))
        if not is_valid_shareholder_candidate(name_candidate, match.group(0)):
            continue
        rows.append(
            RawShareholderEntry(
                name=name_candidate,
                amount=contribution_amount.amount,
                currency=contribution_amount.currency,
                ownership_percent=None,
                evidence_text=normalize_whitespace(match.group(0)),
                page=segment.page,
                source_file=segment.source_file,
                source_kind="document_explicit",
                decision_trace=("single_line_ocr_register_grid", *contribution_amount.decision_trace),
            )
        )
    return rows


def extract_share_capital_details(segments: Sequence[SegmentLike]) -> ShareCapitalExtraction:
    """Extract total share capital from document segments with conservative fallbacks."""

    best_match: ParsedMoneyAmount | None = None
    best_evidence: str | None = None
    best_trace: tuple[str, ...] = ()
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for snippet in _capital_scope_candidates(segment.text):
            parsed = _extract_label_adjacent_capital_amount(snippet) or select_best_money_amount(snippet)
            if parsed is not None:
                return ShareCapitalExtraction(
                    amount=parsed.amount,
                    evidence_text=snippet,
                    source_kind="document_explicit",
                    decision_trace=("capital_label_scoped_window", *parsed.decision_trace),
                )
        for index, line in enumerate(lines):
            if looks_like_capital_line(line):
                window = " ".join(lines[index : index + 2])
                parsed = select_best_money_amount(window)
                if parsed:
                    return ShareCapitalExtraction(
                        amount=parsed.amount,
                        evidence_text=normalize_whitespace(window),
                        source_kind="document_explicit",
                        decision_trace=(f"capital_label_match:{line}", *parsed.decision_trace),
                    )
            if is_total_line(line):
                parsed = select_best_money_amount(line)
                if parsed and best_match is None:
                    best_match = parsed
                    best_evidence = normalize_whitespace(line)
                    best_trace = ("total_line_fallback", *parsed.decision_trace)
    return ShareCapitalExtraction(
        amount=best_match.amount if best_match else None,
        evidence_text=best_evidence,
        source_kind="fallback_sum_line" if best_match else None,
        decision_trace=best_trace,
    )


def extract_shareholder_contributions_details(segments: Sequence[SegmentLike]) -> list[RawShareholderEntry]:
    """Recover shareholder contribution rows from register-style text layouts."""

    contributions: list[RawShareholderEntry] = []
    header_seen = False
    current_holder: dict[str, Any] | None = None
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for line in lines:
            if looks_like_contribution_header(line):
                header_seen = True
                current_holder = None
                continue
            if looks_like_capital_line(line):
                continue
            if is_total_line(line):
                current_holder = None
                continue
            parsed_amount = parse_contribution_line_amount(line)
            normalized_name = normalize_shareholder_name_candidate(line)
            if looks_like_shareholder_name_line(line):
                # OCR frequently drops the contribution header but still keeps
                # row labels such as "A"/"B"/"C". Preserve that holder state so
                # the following amount line can still be attached deterministically.
                if header_seen or re.match(r"^[A-Z]\s+", line):
                    current_holder = {
                        "name": normalized_name,
                        "evidence_text": line,
                        "page": segment.page,
                        "source_file": segment.source_file,
                    }
                if not header_seen and parsed_amount is None:
                    continue
            if not header_seen and current_holder is None and not has_ownership_context(line):
                continue
            if parsed_amount is not None and is_valid_shareholder_candidate(normalized_name, line):
                contributions.append(
                    RawShareholderEntry(
                        name=normalized_name,
                        amount=parsed_amount.amount,
                        currency=parsed_amount.currency,
                        ownership_percent=extract_inline_percentage(line),
                        evidence_text=line,
                        page=segment.page,
                        source_file=segment.source_file,
                        source_kind="document_explicit",
                        decision_trace=("inline_name_and_amount", *parsed_amount.decision_trace),
                    )
                )
                current_holder = None
                continue
            if parsed_amount is None:
                continue
            cleaned = re.sub(r"([A-Z]{3}|[€$£])?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?\s*([A-Z]{3}|[€$£])?", "", line, flags=re.I)
            cleaned = re.sub(r"\bhierauf geleistet\b.*$", "", cleaned, flags=re.I)
            cleaned = normalize_whitespace(cleaned.strip(" |-:;"))
            if current_holder and not cleaned:
                evidence = normalize_whitespace(f"{current_holder['evidence_text']} {line}")
                if is_valid_shareholder_candidate(current_holder["name"], evidence):
                    contributions.append(
                        RawShareholderEntry(
                            name=current_holder["name"],
                            amount=parsed_amount.amount,
                            currency=parsed_amount.currency,
                            ownership_percent=extract_inline_percentage(line),
                            evidence_text=evidence,
                            page=current_holder["page"],
                            source_file=current_holder["source_file"],
                            source_kind="document_explicit",
                            decision_trace=("stateful_name_then_amount", *parsed_amount.decision_trace),
                        )
                    )
                continue
            if not cleaned:
                continue
            candidate_name = normalize_shareholder_name_candidate(cleaned)
            if not is_valid_shareholder_candidate(candidate_name, line):
                continue
            contributions.append(
                RawShareholderEntry(
                    name=candidate_name,
                    amount=parsed_amount.amount,
                    currency=parsed_amount.currency,
                    ownership_percent=extract_inline_percentage(line),
                    evidence_text=line,
                    page=segment.page,
                    source_file=segment.source_file,
                    source_kind="document_explicit",
                    decision_trace=("inline_name_and_amount", *parsed_amount.decision_trace),
                )
            )
    if contributions:
        return contributions

    recovered_from_inline_ocr: list[RawShareholderEntry] = []
    for segment in segments:
        recovered_from_inline_ocr.extend(_extract_inline_contribution_rows(segment))
    return recovered_from_inline_ocr


def _coerce_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        return _parse_localized_decimal(value)
    return None


def coerce_share_capital_decimal(value: Any) -> Decimal | None:
    return _coerce_decimal(value)


def coerce_contribution_entries(contributions: Sequence[RawShareholderEntry | dict[str, Any]]) -> list[RawShareholderEntry]:
    normalized: list[RawShareholderEntry] = []
    for contribution in contributions:
        if isinstance(contribution, RawShareholderEntry):
            normalized.append(contribution)
            continue
        amount = _coerce_decimal(contribution.get("amount"))
        if amount is None:
            continue
        normalized.append(
            RawShareholderEntry(
                name=contribution["name"],
                amount=amount,
                currency=contribution.get("currency"),
                ownership_percent=_normalize_percent_value(contribution.get("ownership_percent")),
                evidence_text=contribution.get("evidence_text") or "",
                page=contribution.get("page"),
                source_file=contribution.get("source_file"),
                source_kind=contribution.get("source_kind", "document_explicit"),
                decision_trace=tuple(contribution.get("decision_trace", ()) or ()),
            )
        )
    return normalized


def compute_share_percentage_decisions(
    share_capital: Decimal | float | int | None,
    contributions: Sequence[RawShareholderEntry | dict[str, Any]],
) -> dict[str, SharePercentageDecision]:
    """Prefer plausible document percentages, otherwise compute them from capital."""

    capital = coerce_share_capital_decimal(share_capital)
    if capital is None or capital <= 0:
        return {}

    decisions: dict[str, SharePercentageDecision] = {}
    for contribution in coerce_contribution_entries(contributions):
        key = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", contribution.name or "")).strip().lower()
        derived = ((contribution.amount / capital) * Decimal("100")).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        explicit = contribution.ownership_percent
        if explicit is not None:
            plausible = Decimal("0") <= explicit <= Decimal("100")
            close_to_derived = abs(explicit - derived) <= Decimal("0.5")
            if plausible and close_to_derived:
                decisions[key] = SharePercentageDecision(
                    percent=explicit,
                    source_kind="document_explicit",
                    decision_trace=(*contribution.decision_trace, "accepted_document_percent"),
                )
                continue
        decisions[key] = SharePercentageDecision(
            percent=derived,
            source_kind="computed",
            decision_trace=(*contribution.decision_trace, "computed_from_contribution_and_capital"),
        )
    return decisions


def decimal_to_float(value: Decimal | None) -> float | None:
    return float(value) if value is not None else None


def contribution_to_public_dict(entry: RawShareholderEntry) -> dict[str, Any]:
    return {
        "name": entry.name,
        "amount": decimal_to_float(entry.amount),
        "currency": entry.currency,
        "ownership_percent": decimal_to_float(entry.ownership_percent),
        "evidence_text": entry.evidence_text,
        "page": entry.page,
        "source_file": entry.source_file,
        "source_kind": entry.source_kind,
        "decision_trace": list(entry.decision_trace),
    }
