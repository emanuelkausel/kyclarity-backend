"""Deterministic share-capital and contribution parsing helpers.

The LLM can identify candidate shareholders and roles, but corporate registers
often encode ownership through capital contributions rather than explicit
percentages. This module recovers those values with conservative heuristics so
downstream UBO logic does not depend on model guesses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Protocol, Sequence

from config.jurisdictions import (
    CAPITAL_LABEL_PATTERNS,
    OWNERSHIP_TERMS,
    detect_legal_form,
    strip_person_titles,
)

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
    r"^[|;:\s]*summen?\b\s*:?",
    r"^[|;:\s]*sum(?:me)?\b\s*:?",
    r"^[|;:\s]*gesamt(?:summe)?\b\s*:?",
    r"^[|;:\s]*total(?:e)?\b\s*:?",
    r"^[|;:\s]*totale\b\s*:?",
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
    r"^[|;:\s]*gerichtsgeb[uü]hr\b",
    r"^[|;:\s]*firmenbuch\s+abgefragt\b",
    r"^[|;:\s]*personen\b",
    r"^[|;:\s]*vollzugs(?:[uü]bersicht|uebersicht)\b",
)

CURRENT_OWNERSHIP_HISTORY_BOUNDARY_PATTERN = re.compile(
    r"\bvollzugs(?:[uü]bersicht|uebersicht)\b|"
    r"^[|;:\s]*(?:\d+\s+)?(?:historie|registerhistorie|history|"
    r"historische\s+(?:eintr[aä]ge|daten|angaben)|historical\s+(?:entries|data|information)|"
    r"fr[uü]here\s+eintr[aä]ge|gel[oö]schte\s+eintr[aä]ge|l[oö]schungen)\b",
    re.I,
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
CONTRIBUTION_TABLE_SECTION_BOUNDARY_PATTERN = re.compile(
    r"^[|;:\s]*(?:\d+\s+)?(?:GESCH[AÄ]FTSF[UÜ]HRER(?:/IN)?|"
    r"GESCHAEFTSFUEHRER(?:/IN)?|VERWALTUNGSRAT|REVISIONSSTELLE|"
    r"ABSCHLUSSPR[UÜ]FER(?:/IN)?|MASSEVERWALTER(?:/IN)?|"
    r"INSOLVENZVERWALTER(?:/IN)?|STELLVERTRETER(?:/IN)?|PROKURIST(?:/IN)?|"
    r"VERTRETUNGSBEFUGNIS|ZWECK|RECHTSFORM|SITZ|FIRMA)\b",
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
    # Currency is kept alongside the amount so later reconciliation cannot
    # compare (for example) a CHF contribution table with an EUR capital line.
    currency: str | None = None
    source_document_id: str | None = None
    source_file: str | None = None
    page: int | None = None
    extraction_method: str | None = None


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
    # Paid-up capital is a distinct fact from the subscribed contribution.
    # Keep it optional and last so existing positional construction remains
    # compatible while ownership calculations continue to use ``amount``.
    paid_amount: Decimal | None = None
    source_document_id: str | None = None
    extraction_method: str | None = None


@dataclass(frozen=True)
class ParsedContributionAmounts:
    """Subscribed and paid-up amounts recovered from one structured row."""

    subscribed_amount: ParsedMoneyAmount | None
    paid_amount: ParsedMoneyAmount | None
    decision_trace: tuple[str, ...]


@dataclass(frozen=True)
class SharePercentageDecision:
    """Final ownership percentage decision for one shareholder candidate."""

    percent: Decimal
    source_kind: str
    decision_trace: tuple[str, ...]


MONEY_RECONCILIATION_TOLERANCE = Decimal("0.01")
SOLE_SHAREHOLDER_PATTERN = re.compile(
    r"\b(?:allein(?:ige[rsnm]?|gesellschafter(?:in)?)|sole\s+shareholder|wholly\s+owned|100\s*(?:%|percent|prozent))\b",
    re.I,
)
LOW_TRUST_AMOUNT_TRACE_MARKERS = {
    "single_line_ocr_register_grid",
    "inline_row_bare_amount",
    "fallback_candidate_selection",
}

SUBSCRIBED_AMOUNT_LABEL_REGEX = re.compile(
    r"\b(?:stammeinlage(?:\s+von)?|subscribed\s+(?:capital|contribution)|capital\s+subscribed)\b",
    re.I,
)
PAID_AMOUNT_LABEL_REGEX = re.compile(
    r"\b(?:hierauf\s+geleistet|"
    r"leistet\s+hierauf(?:\s+(?:eine|die))?(?:\s+bare)?\s+einzahlung(?:\s+(?:von|in\s+h[oö]he\s+von))?|"
    r"paid(?:[\s-]+up)?\s+capital|capital\s+paid|amount\s+paid)\b",
    re.I,
)
# A currency-prefixed cell is the narrowest reliable signal for recovering
# two adjacent table values after PDF/OCR extraction has removed borders.
MONEY_NUMBER_TOKEN_PATTERN = (
    r"(?:"
    r"[0-9]{1,3}(?:[.\s'’][0-9]{3})+,[0-9]{2}"
    r"|[0-9]{1,3}(?:[,\s'’][0-9]{3})+\.[0-9]{2}"
    r"|[0-9]{1,3}(?:[.,\s'’][0-9]{3})+"
    r"|[0-9]+(?:[.,][0-9]{2})?"
    r")"
)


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
    raw = text or ""
    row_marker = re.match(
        r"^[|;:\s]*(?:©|(?P<label>[A-Z])(?P=label)?)[.)]?\s+",
        raw,
        re.I,
    )
    cleaned = raw[row_marker.end() :] if row_marker else raw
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
    cleaned = re.sub(
        r"(?i)(?P<stem>[A-Za-zÀ-ÖØ-öø-ÿ])gesmbh\b",
        lambda match: f"{match.group('stem')}GesmbH",
        cleaned,
    )
    # A narrow OCR ambiguity occurs in short enumerated brand tokens: a digit
    # one is frequently emitted as a lower-case ``i``.  Apply the alternative
    # only to a row-labelled, two-character token in an explicit legal-entity
    # name; ordinary prose and unlabelled company names are never rewritten.
    if row_marker and detect_legal_form(cleaned):
        cleaned = re.sub(
            r"^(?P<prefix>[A-Z])i(?=\s+[A-ZÀ-ÖØ-Þ])",
            lambda match: f"{match.group('prefix').upper()}1",
            cleaned,
            flags=re.I,
        )
    cleaned = re.sub(r"\bholdng(?=\s+gmbh\b)", "Holding", cleaned, flags=re.I)
    # LLM evidence fallbacks sometimes place the column label between the
    # holder name and amount. Once the amount is removed, do not retain that
    # label as part of the legal name or endpoint key.
    cleaned = re.sub(r"\s+\b(?:stammeinlage|hierauf\s+geleistet|capital\s+contribution)\b\s*$", "", cleaned, flags=re.I)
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
    has_legal_form = bool(detect_legal_form(cleaned))
    if not has_legal_form:
        # OCR dotted leaders often collapse into long runs of tiny pseudo-words
        # (for example repeated c/e/r fragments) beside a valid money cell.
        # Natural-person shareholder names rarely need more than six tokens
        # after titles and birth details have already been stripped.
        if len(alpha_tokens) > 6:
            return False
        if alpha_tokens and max(len(token) for token in alpha_tokens) < 4:
            return False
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


def _currency_bound_money_cells(value: str) -> list[ParsedMoneyAmount]:
    """Return ordered, explicitly currency-bound table cells.

    Each cell must repeat its currency marker. This deliberately excludes
    ambiguous OCR such as ``EUR 10.000 5.000`` where the removed table borders
    no longer prove which value belongs to which column.
    """

    cells: list[ParsedMoneyAmount] = []
    pattern = re.compile(
        rf"(?:"
        rf"(?<![A-Za-z])(?P<prefix_currency>{SUPPORTED_CURRENCY_PATTERN})(?![A-Za-z])\s*"
        rf"(?P<prefix_amount>{MONEY_NUMBER_TOKEN_PATTERN})(?![0-9.,'’])"
        rf"|"
        rf"(?<![0-9.,'’])(?P<suffix_amount>{MONEY_NUMBER_TOKEN_PATTERN})\s*"
        rf"(?P<suffix_currency>{SUPPORTED_CURRENCY_PATTERN})(?![A-Za-z])"
        rf")",
        re.I,
    )
    for match in pattern.finditer(value):
        raw_amount = match.group("prefix_amount") or match.group("suffix_amount")
        currency_token = match.group("prefix_currency") or match.group("suffix_currency")
        numeric = _parse_localized_decimal(raw_amount)
        if numeric is None:
            continue
        currency = CURRENCY_SYMBOL_TO_CODE.get(currency_token, currency_token.upper())
        raw_text = normalize_whitespace(match.group(0))
        cells.append(
            ParsedMoneyAmount(
                amount=numeric,
                currency=currency,
                raw_text=raw_text,
                source_kind="document_explicit",
                decision_trace=("structured_currency_cell", f"raw:{raw_text}"),
            )
        )
    return cells


def _paid_amount_is_compatible(
    subscribed_amount: ParsedMoneyAmount,
    paid_amount: ParsedMoneyAmount,
) -> bool:
    """Validate only invariants that a subscribed/paid row must satisfy."""

    if (
        subscribed_amount.currency
        and paid_amount.currency
        and subscribed_amount.currency.upper() != paid_amount.currency.upper()
    ):
        return False
    return paid_amount.amount <= subscribed_amount.amount + MONEY_RECONCILIATION_TOLERANCE


def _is_money_only_or_decorative_cell(
    value: str,
    parsed_amount: ParsedMoneyAmount,
) -> bool:
    """Return whether an ordered table line contains only one money cell.

    A following shareholder row may also contain one currency-bound amount.
    Treat it as the prior row's paid cell only when removing that exact money
    cell leaves no semantic text. Short row ordinals and OCR/table leaders are
    layout residue, while any alphabetic token preserves the line for normal
    shareholder-row parsing.
    """

    residue = re.sub(
        re.escape(parsed_amount.raw_text),
        " ",
        normalize_whitespace(value),
        count=1,
        flags=re.I,
    )
    residue = normalize_whitespace(residue).strip(" |-:;")
    if not residue:
        return True
    return bool(
        re.fullmatch(
            r"(?:\d{1,3}[.)]?\s*)?(?:[.\-_|…·]+\s*)+",
            residue,
        )
    )


def parse_contribution_line_amounts(
    value: str | None,
    *,
    subscribed_then_paid_columns: bool = False,
) -> ParsedContributionAmounts:
    """Parse subscribed and paid-up values without conflating the two.

    Two amounts are accepted only when their labels establish their meaning or
    when a previously parsed table header establishes subscribed-before-paid
    column order and each value is an explicit currency-prefixed cell. A lone
    terminal amount retains the previous parser behavior.
    """

    text = normalize_whitespace(value or "")
    if not text:
        return ParsedContributionAmounts(None, None, ())

    subscribed_label = SUBSCRIBED_AMOUNT_LABEL_REGEX.search(text)
    paid_label = PAID_AMOUNT_LABEL_REGEX.search(text)
    if subscribed_label and paid_label and subscribed_label.end() <= paid_label.start():
        subscribed = select_best_money_amount(text[subscribed_label.end() : paid_label.start()])
        paid = select_best_money_amount(text[paid_label.end() :])
        if subscribed is not None:
            if paid is not None and _paid_amount_is_compatible(subscribed, paid):
                return ParsedContributionAmounts(
                    subscribed,
                    paid,
                    ("labeled_subscribed_then_paid_amounts",),
                )
            return ParsedContributionAmounts(
                subscribed,
                None,
                (
                    "labeled_subscribed_amount",
                    "rejected_incompatible_paid_amount" if paid is not None else "paid_amount_not_found",
                ),
            )

    explicit_cells = _currency_bound_money_cells(text)
    if subscribed_then_paid_columns:
        if len(explicit_cells) == 1:
            return ParsedContributionAmounts(
                explicit_cells[0],
                None,
                ("ordered_subscribed_column",),
            )
        if len(explicit_cells) == 2:
            subscribed, paid = explicit_cells
            if _paid_amount_is_compatible(subscribed, paid):
                return ParsedContributionAmounts(
                    subscribed,
                    paid,
                    ("ordered_subscribed_then_paid_columns",),
                )
            return ParsedContributionAmounts(
                subscribed,
                None,
                ("ordered_subscribed_column", "rejected_incompatible_paid_amount"),
            )
        if len(explicit_cells) > 2:
            return ParsedContributionAmounts(None, None, ("ambiguous_money_cell_count",))
    elif len(explicit_cells) > 1:
        # Without labels or a trusted header, selecting either of two money
        # cells would risk treating paid-up capital as the subscribed amount.
        return ParsedContributionAmounts(None, None, ("ambiguous_unlabeled_money_cells",))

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
            return ParsedContributionAmounts(parsed, None, ("terminal_contribution_amount",))
    return ParsedContributionAmounts(None, None, ())


def parse_contribution_line_amount(value: str | None) -> ParsedMoneyAmount | None:
    """Return the subscribed amount from a contribution row, if established."""

    return parse_contribution_line_amounts(value).subscribed_amount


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


def _truncate_inline_name(value: str, *, row_label: str | None = None) -> str:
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
    # Preserve an already parsed row label only as normalization context. The
    # normalizer removes it again, but can then safely resolve bounded OCR
    # ambiguity in a short alpha-numeric brand token.
    return normalize_shareholder_name_candidate(
        f"{row_label} {compact}" if row_label else compact
    )


def _has_subscribed_then_paid_columns(value: str) -> bool:
    """Recognize an explicit left-to-right subscribed/paid table header."""

    subscribed_label = SUBSCRIBED_AMOUNT_LABEL_REGEX.search(value)
    paid_label = PAID_AMOUNT_LABEL_REGEX.search(value)
    return bool(
        subscribed_label
        and paid_label
        and subscribed_label.end() <= paid_label.start()
    )


def _reconcile_fully_paid_table_from_totals(
    contributions: list[RawShareholderEntry],
    *,
    table_start_index: int | None,
    total_line: str,
    total_page: int | None,
    total_source_file: str | None,
    total_source_document_id: str | None,
    subscribed_then_paid_columns: bool,
) -> None:
    """Fill missing paid cells only when explicit table totals prove equality.

    OCR can preserve both ordered total columns while interleaving row-level
    paid cells with dotted leaders or short recognition debris. If the trusted
    header establishes subscribed-before-paid order, both total cells are
    explicit and equal, and the parsed subscriptions reconcile to that total,
    every non-negative row must be fully paid because paid amounts may never
    exceed their subscriptions. No allocation is inferred when any invariant
    is missing or contradictory.
    """

    if table_start_index is None or not subscribed_then_paid_columns:
        return
    total_cells = _currency_bound_money_cells(total_line)
    if len(total_cells) != 2:
        return
    subscribed_total, paid_total = total_cells
    if not _paid_amount_is_compatible(subscribed_total, paid_total):
        return
    if abs(subscribed_total.amount - paid_total.amount) > MONEY_RECONCILIATION_TOLERANCE:
        return

    table_entries = contributions[table_start_index:]
    if not table_entries or any(entry.amount < 0 for entry in table_entries):
        return
    if any(
        entry.page != total_page
        or entry.source_file != total_source_file
        or entry.source_document_id != total_source_document_id
        for entry in table_entries
    ):
        # ``RawShareholderEntry`` exposes one evidence page. Until the public
        # model supports multi-page evidence references, do not attribute a
        # total from another page to an older contribution row.
        return
    if any(
        entry.currency
        and subscribed_total.currency
        and entry.currency.upper() != subscribed_total.currency.upper()
        for entry in table_entries
    ):
        return
    subscribed_sum = sum((entry.amount for entry in table_entries), Decimal("0"))
    if abs(subscribed_sum - subscribed_total.amount) > MONEY_RECONCILIATION_TOLERANCE:
        return
    if any(
        entry.paid_amount is not None
        and abs(entry.paid_amount - entry.amount) > MONEY_RECONCILIATION_TOLERANCE
        for entry in table_entries
    ):
        return

    for index in range(table_start_index, len(contributions)):
        entry = contributions[index]
        if entry.paid_amount is not None:
            continue
        contributions[index] = replace(
            entry,
            paid_amount=entry.amount,
            evidence_text=normalize_whitespace(
                f"{entry.evidence_text} {total_line}"
            ),
            decision_trace=(
                *entry.decision_trace,
                "paid_amount_from_reconciled_equal_totals",
            ),
        )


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

    header_window = compact[header_match.start() : header_match.end() + 120]
    subscribed_then_paid_columns = _has_subscribed_then_paid_columns(header_window)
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
        parsed_amounts = parse_contribution_line_amounts(
            body,
            subscribed_then_paid_columns=subscribed_then_paid_columns,
        )
        amount_match = parsed_amounts.subscribed_amount or _extract_first_row_amount(body)
        if amount_match is None:
            continue
        name_candidate = _truncate_inline_name(
            body[: body.find(amount_match.raw_text)] if amount_match.raw_text in body else body,
            row_label=match.group("label"),
        )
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
                decision_trace=(
                    "single_line_ocr_contribution_block",
                    *parsed_amounts.decision_trace,
                    *amount_match.decision_trace,
                ),
                paid_amount=parsed_amounts.paid_amount.amount if parsed_amounts.paid_amount else None,
                source_document_id=getattr(segment, "source_document_id", None),
                extraction_method=getattr(segment, "extraction_method", None),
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
                # A flattened grid has lost the column boundaries needed to
                # distinguish capital, row numbers and contributions. Keep it
                # as a candidate, but require reconciliation before deriving a
                # percentage from it.
                source_kind="ocr_grid_candidate",
                decision_trace=("single_line_ocr_register_grid", *contribution_amount.decision_trace),
                source_document_id=getattr(segment, "source_document_id", None),
                extraction_method=getattr(segment, "extraction_method", None),
            )
        )
    return rows


def extract_share_capital_details(segments: Sequence[SegmentLike]) -> ShareCapitalExtraction:
    """Extract total share capital from document segments with conservative fallbacks."""

    best_match: ParsedMoneyAmount | None = None
    best_evidence: str | None = None
    best_trace: tuple[str, ...] = ()
    best_segment: SegmentLike | None = None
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
                    currency=parsed.currency,
                    source_document_id=getattr(segment, "source_document_id", None),
                    source_file=segment.source_file,
                    page=segment.page,
                    extraction_method=getattr(segment, "extraction_method", None),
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
                        currency=parsed.currency,
                        source_document_id=getattr(segment, "source_document_id", None),
                        source_file=segment.source_file,
                        page=segment.page,
                        extraction_method=getattr(segment, "extraction_method", None),
                    )
            if is_total_line(line):
                parsed = select_best_money_amount(line)
                if parsed and best_match is None:
                    best_match = parsed
                    best_evidence = normalize_whitespace(line)
                    best_trace = ("total_line_fallback", *parsed.decision_trace)
                    best_segment = segment
    return ShareCapitalExtraction(
        amount=best_match.amount if best_match else None,
        evidence_text=best_evidence,
        source_kind="fallback_sum_line" if best_match else None,
        decision_trace=best_trace,
        currency=best_match.currency if best_match else None,
        source_document_id=getattr(best_segment, "source_document_id", None) if best_segment else None,
        source_file=best_segment.source_file if best_segment else None,
        page=best_segment.page if best_segment else None,
        extraction_method=getattr(best_segment, "extraction_method", None) if best_segment else None,
    )


def extract_shareholder_contributions_details(segments: Sequence[SegmentLike]) -> list[RawShareholderEntry]:
    """Recover shareholder contribution rows from register-style text layouts."""

    contributions: list[RawShareholderEntry] = []
    header_seen = False
    subscribed_then_paid_columns = False
    current_table_start_index: int | None = None
    current_holder: dict[str, Any] | None = None
    previous_document_scope: tuple[str | None, str | None] | None = None
    historical_document_scopes: set[tuple[str | None, str | None]] = set()
    for segment in segments:
        document_scope = (
            getattr(segment, "source_document_id", None),
            segment.source_file,
        )
        if document_scope in historical_document_scopes:
            continue
        if previous_document_scope is not None and document_scope != previous_document_scope:
            # Stateful row reconstruction may span pages, but never files. A
            # dangling holder name from one upload must not consume an amount
            # from the next document in the dossier.
            header_seen = False
            subscribed_then_paid_columns = False
            current_table_start_index = None
            current_holder = None
        previous_document_scope = document_scope
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for line in lines:
            if CURRENT_OWNERSHIP_HISTORY_BOUNDARY_PATTERN.search(line):
                # Register execution/history sections are terminal for current
                # ownership truth within this source document. A later copied
                # shareholder header must not reopen the table, including on a
                # following page; independent dossier documents remain separate.
                historical_document_scopes.add(document_scope)
                header_seen = False
                subscribed_then_paid_columns = False
                current_table_start_index = None
                current_holder = None
                break
            if is_administrative_line(line):
                # Once the register leaves the contribution table, later fees
                # and historical rows must not consume a dangling holder.
                header_seen = False
                subscribed_then_paid_columns = False
                current_table_start_index = None
                current_holder = None
                continue
            if looks_like_contribution_header(line):
                header_seen = True
                subscribed_then_paid_columns = _has_subscribed_then_paid_columns(line)
                current_table_start_index = len(contributions)
                current_holder = None
                continue
            if header_seen and CONTRIBUTION_TABLE_SECTION_BOUNDARY_PATTERN.match(line):
                # A later sum belongs to its own section once the contribution
                # grid has entered management or another register block.
                header_seen = False
                subscribed_then_paid_columns = False
                current_table_start_index = None
                current_holder = None
                continue
            if looks_like_capital_line(line):
                if header_seen:
                    header_seen = False
                    subscribed_then_paid_columns = False
                    current_table_start_index = None
                    current_holder = None
                continue
            if is_total_line(line):
                _reconcile_fully_paid_table_from_totals(
                    contributions,
                    table_start_index=current_table_start_index,
                    total_line=line,
                    total_page=segment.page,
                    total_source_file=segment.source_file,
                    total_source_document_id=getattr(
                        segment,
                        "source_document_id",
                        None,
                    ),
                    subscribed_then_paid_columns=subscribed_then_paid_columns,
                )
                header_seen = False
                subscribed_then_paid_columns = False
                current_table_start_index = None
                current_holder = None
                continue
            parsed_amounts = parse_contribution_line_amounts(
                line,
                subscribed_then_paid_columns=subscribed_then_paid_columns,
            )
            parsed_amount = parsed_amounts.subscribed_amount
            normalized_name = normalize_shareholder_name_candidate(line)
            explicit_row_marker = bool(
                re.match(
                    r"^[|;:\s]*(?:©|(?P<label>[A-Z])(?P=label)?)[.)]?\s+",
                    line,
                    re.I,
                )
            )
            pending_index = current_holder.get("contribution_index") if current_holder else None
            if (
                parsed_amount is not None
                and subscribed_then_paid_columns
                and pending_index is not None
                and not explicit_row_marker
                and _is_money_only_or_decorative_cell(line, parsed_amount)
            ):
                # Once a trusted header establishes subscribed-before-paid
                # order, a following money-only/decorative cell completes that
                # row. Semantic residue instead belongs to normal row parsing
                # and may identify the next shareholder.
                subscribed_entry = contributions[pending_index]
                currency_compatible = not (
                    subscribed_entry.currency
                    and parsed_amount.currency
                    and subscribed_entry.currency.upper() != parsed_amount.currency.upper()
                )
                paid_is_bounded = (
                    parsed_amount.amount
                    <= subscribed_entry.amount + MONEY_RECONCILIATION_TOLERANCE
                )
                if currency_compatible and paid_is_bounded:
                    contributions[pending_index] = replace(
                        subscribed_entry,
                        paid_amount=parsed_amount.amount,
                        evidence_text=normalize_whitespace(
                            f"{subscribed_entry.evidence_text} {line}"
                        ),
                        decision_trace=(
                            *subscribed_entry.decision_trace,
                            "paid_amount_from_following_ordered_cell",
                            *parsed_amount.decision_trace,
                        ),
                    )
                current_holder = None
                continue
            if looks_like_shareholder_name_line(line):
                # OCR frequently drops the contribution header but still keeps
                # row labels such as "A"/"B"/"C". Preserve that holder state so
                # the following amount line can still be attached deterministically.
                if is_valid_shareholder_candidate(normalized_name, line) and (
                    explicit_row_marker or header_seen
                ):
                    current_holder = {
                        "name": normalized_name,
                        "evidence_text": line,
                        "page": segment.page,
                        "source_file": segment.source_file,
                        "source_document_id": getattr(segment, "source_document_id", None),
                        "extraction_method": getattr(segment, "extraction_method", None),
                    }
                if not header_seen and parsed_amount is None:
                    continue
            if not header_seen and current_holder is None and not has_ownership_context(line):
                continue
            if (
                parsed_amount is not None
                and current_holder
                and current_holder.get("contribution_index") is None
                and not explicit_row_marker
            ):
                # In scanned contribution grids the holder is often on one
                # line and the subscribed/paid cells on the next. Decorative
                # leader text on that amount line is not a new shareholder.
                # Once a subscribed cell has already been emitted, let the
                # ordered-cell branch below consume the next money-only line
                # as the paid amount instead of creating a duplicate holder.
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
                            decision_trace=(
                                "stateful_name_then_amount",
                                *parsed_amounts.decision_trace,
                                *parsed_amount.decision_trace,
                            ),
                            paid_amount=(
                                parsed_amounts.paid_amount.amount
                                if parsed_amounts.paid_amount
                                else None
                            ),
                            source_document_id=current_holder.get("source_document_id"),
                            extraction_method=current_holder.get("extraction_method"),
                        )
                    )
                    if subscribed_then_paid_columns and parsed_amounts.paid_amount is None:
                        current_holder["contribution_index"] = len(contributions) - 1
                    else:
                        current_holder = None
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
                        decision_trace=(
                            "inline_name_and_amount",
                            *parsed_amounts.decision_trace,
                            *parsed_amount.decision_trace,
                        ),
                        paid_amount=parsed_amounts.paid_amount.amount if parsed_amounts.paid_amount else None,
                        source_document_id=getattr(segment, "source_document_id", None),
                        extraction_method=getattr(segment, "extraction_method", None),
                    )
                )
                if subscribed_then_paid_columns and parsed_amounts.paid_amount is None:
                    # Some native PDF tables emit the subscribed and paid
                    # cells on consecutive physical lines. Retain a pointer to
                    # the just-created row so one following money-only line can
                    # complete it without becoming a second contribution.
                    current_holder = {
                        "name": normalized_name,
                        "evidence_text": line,
                        "page": segment.page,
                        "source_file": segment.source_file,
                        "source_document_id": getattr(segment, "source_document_id", None),
                        "extraction_method": getattr(segment, "extraction_method", None),
                        "contribution_index": len(contributions) - 1,
                    }
                else:
                    current_holder = None
                continue
            if parsed_amount is None:
                continue
            cleaned = re.sub(r"([A-Z]{3}|[€$£])?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?\s*([A-Z]{3}|[€$£])?", "", line, flags=re.I)
            cleaned = re.sub(r"\bhierauf geleistet\b.*$", "", cleaned, flags=re.I)
            cleaned = normalize_whitespace(cleaned.strip(" |-:;"))
            if re.fullmatch(r"[.\-_|\u2026\u00b7\s]+", cleaned):
                # Scanned Austrian tables often leave dotted leaders behind
                # after the monetary cell is removed.  They carry no row
                # meaning and must not prevent the next ordered amount from
                # completing the pending shareholder row.
                cleaned = ""
            if current_holder and not cleaned:
                pending_index = current_holder.get("contribution_index")
                if subscribed_then_paid_columns and pending_index is not None:
                    subscribed_entry = contributions[pending_index]
                    currency_compatible = not (
                        subscribed_entry.currency
                        and parsed_amount.currency
                        and subscribed_entry.currency.upper() != parsed_amount.currency.upper()
                    )
                    paid_is_bounded = (
                        parsed_amount.amount
                        <= subscribed_entry.amount + MONEY_RECONCILIATION_TOLERANCE
                    )
                    if currency_compatible and paid_is_bounded:
                        contributions[pending_index] = replace(
                            subscribed_entry,
                            paid_amount=parsed_amount.amount,
                            evidence_text=normalize_whitespace(
                                f"{subscribed_entry.evidence_text} {line}"
                            ),
                            decision_trace=(
                                *subscribed_entry.decision_trace,
                                "paid_amount_from_following_ordered_cell",
                                *parsed_amount.decision_trace,
                            ),
                        )
                    current_holder = None
                    continue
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
                            decision_trace=(
                                "stateful_name_then_amount",
                                *parsed_amounts.decision_trace,
                                *parsed_amount.decision_trace,
                            ),
                            paid_amount=parsed_amounts.paid_amount.amount if parsed_amounts.paid_amount else None,
                            source_document_id=current_holder.get("source_document_id"),
                            extraction_method=current_holder.get("extraction_method"),
                        )
                    )
                    if subscribed_then_paid_columns and parsed_amounts.paid_amount is None:
                        current_holder["contribution_index"] = len(contributions) - 1
                    else:
                        current_holder = None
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
                    decision_trace=(
                        "inline_name_and_amount",
                        *parsed_amounts.decision_trace,
                        *parsed_amount.decision_trace,
                    ),
                    paid_amount=parsed_amounts.paid_amount.amount if parsed_amounts.paid_amount else None,
                    source_document_id=getattr(segment, "source_document_id", None),
                    extraction_method=getattr(segment, "extraction_method", None),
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
            if (
                contribution.paid_amount is not None
                and contribution.paid_amount
                > contribution.amount + MONEY_RECONCILIATION_TOLERANCE
            ):
                contribution = replace(
                    contribution,
                    paid_amount=None,
                    decision_trace=(
                        *contribution.decision_trace,
                        "rejected_incompatible_paid_amount",
                    ),
                )
            normalized.append(contribution)
            continue
        amount = _coerce_decimal(contribution.get("amount"))
        if amount is None:
            continue
        paid_amount = _coerce_decimal(contribution.get("paid_amount"))
        decision_trace = tuple(contribution.get("decision_trace", ()) or ())
        if paid_amount is not None and paid_amount > amount + MONEY_RECONCILIATION_TOLERANCE:
            paid_amount = None
            decision_trace = (*decision_trace, "rejected_incompatible_paid_amount")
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
                decision_trace=decision_trace,
                paid_amount=paid_amount,
                source_document_id=contribution.get("source_document_id"),
                extraction_method=contribution.get("extraction_method"),
            )
        )
    return normalized


def _contribution_key(name: str | None) -> str:
    """Build a stable key without depending on the broader entity resolver."""

    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", name or "")).strip().lower()


def _coalesce_contribution_entries(
    contributions: Sequence[RawShareholderEntry | dict[str, Any]],
) -> list[RawShareholderEntry] | None:
    """Collapse exact duplicate rows and reject contradictory duplicates.

    OCR and LLM fallbacks can surface the same shareholder row more than once.
    Counting an exact duplicate twice would manufacture an over-capitalized
    ownership graph, while selecting between different amounts would silently
    choose a fact that the document did not establish. The latter therefore
    fails closed for the complete decision set.
    """

    coalesced: dict[str, RawShareholderEntry] = {}
    for contribution in coerce_contribution_entries(contributions):
        key = _contribution_key(contribution.name)
        if not key or contribution.amount <= 0:
            return None
        current = coalesced.get(key)
        if current is None:
            coalesced[key] = contribution
            continue
        if current.amount != contribution.amount:
            return None
        if current.currency and contribution.currency and current.currency.upper() != contribution.currency.upper():
            return None
        if (
            current.ownership_percent is not None
            and contribution.ownership_percent is not None
            and current.ownership_percent != contribution.ownership_percent
        ):
            return None
        if (
            current.paid_amount is not None
            and contribution.paid_amount is not None
            and current.paid_amount != contribution.paid_amount
        ):
            return None

        # The rows assert the same economic values. Preserve complementary
        # metadata without adding the duplicate amount to the capital total.
        coalesced[key] = replace(
            current,
            currency=current.currency or contribution.currency,
            ownership_percent=current.ownership_percent
            if current.ownership_percent is not None
            else contribution.ownership_percent,
            evidence_text=current.evidence_text or contribution.evidence_text,
            page=current.page if current.page is not None else contribution.page,
            source_file=current.source_file or contribution.source_file,
            decision_trace=tuple(dict.fromkeys((*current.decision_trace, *contribution.decision_trace))),
            paid_amount=current.paid_amount if current.paid_amount is not None else contribution.paid_amount,
            source_document_id=current.source_document_id or contribution.source_document_id,
            extraction_method=current.extraction_method or contribution.extraction_method,
        )
    return list(coalesced.values())


def _requires_complete_reconciliation(contribution: RawShareholderEntry) -> bool:
    """Return whether an amount is too structurally weak for partial derivation."""

    trace = set(contribution.decision_trace)
    if (
        contribution.source_kind in {"ocr_grid_candidate", "fallback_candidate_selection"}
        or trace & LOW_TRUST_AMOUNT_TRACE_MARKERS
    ):
        return True
    return bool(SOLE_SHAREHOLDER_PATTERN.search(contribution.evidence_text or ""))


def _validated_contributions_for_percentages(
    share_capital: Decimal,
    contributions: Sequence[RawShareholderEntry | dict[str, Any]],
    *,
    capital_currency: str | None = None,
) -> list[RawShareholderEntry]:
    """Validate monetary consistency before ownership percentages are emitted.

    Complete, structured tables must reconcile to capital exactly (within one
    cent). A partial high-quality row can still prove its own ratio, but weak
    OCR-grid candidates and explicit sole-shareholder rows cannot: accepting a
    truncated `1000` against capital `10000` would create a false 10% edge with
    no trustworthy column evidence.
    """

    normalized = _coalesce_contribution_entries(contributions)
    if not normalized:
        return []

    known_currencies = {entry.currency.upper() for entry in normalized if entry.currency}
    if len(known_currencies) > 1:
        return []
    normalized_capital_currency = (capital_currency or "").strip().upper()
    if normalized_capital_currency and known_currencies and known_currencies != {normalized_capital_currency}:
        return []
    if any(entry.amount > share_capital + MONEY_RECONCILIATION_TOLERANCE for entry in normalized):
        return []

    contribution_total = sum((entry.amount for entry in normalized), Decimal("0"))
    difference = share_capital - contribution_total
    if difference < -MONEY_RECONCILIATION_TOLERANCE:
        return []
    if abs(difference) <= MONEY_RECONCILIATION_TOLERANCE:
        return normalized
    if any(_requires_complete_reconciliation(entry) for entry in normalized):
        return []
    return normalized


def compute_share_percentage_decisions(
    share_capital: Decimal | float | int | None,
    contributions: Sequence[RawShareholderEntry | dict[str, Any]],
    *,
    capital_currency: str | None = None,
) -> dict[str, SharePercentageDecision]:
    """Prefer plausible document percentages, otherwise compute them from capital."""

    capital = coerce_share_capital_decimal(share_capital)
    if capital is None or capital <= 0:
        return {}

    validated_contributions = _validated_contributions_for_percentages(
        capital,
        contributions,
        capital_currency=capital_currency,
    )
    if not validated_contributions:
        return {}

    decisions: dict[str, SharePercentageDecision] = {}
    for contribution in validated_contributions:
        key = _contribution_key(contribution.name)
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
        "paid_amount": decimal_to_float(entry.paid_amount),
        "currency": entry.currency,
        "ownership_percent": decimal_to_float(entry.ownership_percent),
        "evidence_text": entry.evidence_text,
        "page": entry.page,
        "source_file": entry.source_file,
        "source_document_id": entry.source_document_id,
        "extraction_method": entry.extraction_method,
        "source_kind": entry.source_kind,
        "decision_trace": list(entry.decision_trace),
    }
