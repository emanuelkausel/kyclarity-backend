"""Conservative parsers for deed clauses and foreign register sections.

These helpers deliberately return small document-scoped facts rather than
schema objects.  The routing layer owns graph construction; this module only
decides whether a bounded clause or table row is explicit enough to support a
fact.  Keeping that boundary makes it possible to fail closed when PDF text
loses the section or column context that gives a name its legal meaning.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_HALF_UP
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Protocol, Sequence

from config.jurisdictions import detect_legal_form, normalize_person_display_name
from domain.normalization import company_matching_aliases
from parsers.share_capital import (
    ParsedMoneyAmount,
    extract_share_capital_details,
    parse_contribution_line_amounts,
    parse_money_amount,
)


class SegmentLike(Protocol):
    source_file: str | None
    page: int | None
    text: str


@dataclass(frozen=True)
class ParsedOwnershipAssignment:
    """One explicit holder row or sole-holder deed clause."""

    name: str
    amount: Decimal | None
    currency: str | None
    ownership_percent: Decimal | None
    evidence_text: str
    source_file: str | None
    source_document_id: str | None
    page: int | None
    paid_amount: Decimal | None = None
    confidence: str = "high"
    provenance_type: str = "deterministic_parser"


@dataclass(frozen=True)
class ParsedRoleAssignment:
    """One person or organization tied to an explicitly labelled role."""

    name: str
    entity_type: str
    relationship_type: str
    evidence_text: str
    source_file: str | None
    source_document_id: str | None
    page: int | None
    confidence: str = "high"


@dataclass(frozen=True)
class ParsedNamedActor:
    """One named deed actor whose role does not create a company graph edge."""

    name: str
    entity_type: str
    evidence_text: str
    source_file: str | None
    source_document_id: str | None
    page: int | None
    confidence: str = "high"


FORMATION_MARKER = re.compile(
    r"(?<![A-Za-z0-9])(?:errichtungs(?:erkl(?:a|ä|ae)?[\W_]*rung|urkunde)|"
    r"errichtung\s+der\s+gesellschaft|"
    r"gr(?:u|ü|ue)?[\W_]*ndungserkl(?:a|ä|ae)?[\W_]*rung|"
    r"gesellschaftsvertrag)(?![A-Za-z0-9])",
    re.I,
)
FORMATION_CLASSIFICATION_HISTORY_BOUNDARY = re.compile(
    r"\b(?:vollzugs(?:[uü]bersicht|uebersicht)|historie|registerhistorie|history|"
    r"historische\s+(?:eintr[aä]ge|daten|angaben)|historical\s+(?:entries|data|information)|"
    r"fr[uü]here\s+eintr[aä]ge|gel[oö]schte\s+eintr[aä]ge|l[oö]schungen)\b",
    re.I,
)
OFFICIAL_REGISTER_HEADING = re.compile(
    r"\b(?:firmenbuch|handelsregister|(?:liechtensteinisches\s+)?"
    r"[oö]ffentlichkeitsregister|commercial\s+register)\b",
    re.I,
)
SOLE_HOLDER_MARKER = re.compile(
    r"\b(?:allein(?:ige[rsnm]?\s+)?gesellschafter(?:in)?|sole\s+shareholder|"
    r"gesamte\s+stammeinlage|stammeinlage\s+zur\s+g[aä]nze|zur\s+g[aä]nze\s+[^.;]{0,80}stammeinlage)\b",
    re.I,
)
TOTAL_CONTRIBUTION_MARKER = re.compile(
    r"\b(?:gesamte[nr]?|vollst[aä]ndige[nr]?|zur\s+g[aä]nze|allein(?:ige[rsnm]?)?|100\s*%)\b",
    re.I,
)
CAPITAL_MARKER = re.compile(r"\b(?:stammeinlage|stammkapital|capital\s+contribution)\b", re.I)
POA_MARKER = re.compile(r"\b(?:vollmacht|bevollm[aä]chtigt|authori[sz](?:es?|ation))\b", re.I)
NOTARIAL_SUBSTITUTE_MARKER = re.compile(
    r"\bsubstitut(?:in)?\s+(?:(?:des|der)\s+)?"
    r"(?:[oö]ffentlichen?|oeffentlichen?|[oö]ff[.]?)\s+"
    r"notar(?:s|in)?\b",
    re.I,
)
NOTARIAL_VENUE_MARKER = re.compile(
    r"\b(?:in\s+den\s+)?r[aä]umlichkeiten\s+der\s+",
    re.I,
)
NOTARIAL_CONTEXT_MARKER = re.compile(
    r"\b(?:notariatsakt|notar(?:s|in)?|substitut(?:in)?)\b",
    re.I,
)

_TITLE = (
    r"(?:prof(?:essor)?|dr|mmag|mag(?:ister)?(?:\s+\(fachhochschule\))?|ing|"
    r"dipl[.-]?ing|lic[.]?\s*iur|ll[.]?m|msc|mba|bsc)"
)
_HONORIFIC = r"(?:herrn?|frau|mr|mrs|ms)"
_NAME_TOKEN = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]{1,}"
_PERSON_CAPTURE = re.compile(
    rf"(?:(?:{_HONORIFIC})[.]?\s+)?(?:(?:{_TITLE})[.]?\s+)*(?P<name>{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{1,4}})",
    re.I,
)
_HONORIFIC_PERSON_CAPTURE = re.compile(
    rf"(?:{_HONORIFIC})[.]?\s+(?:(?:{_TITLE})[.]?\s+)*(?P<name>{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{1,4}})",
    re.I,
)
_ACADEMIC_PREFIX = re.compile(rf"^(?:(?:{_HONORIFIC}|{_TITLE})[.]?\s+)+", re.I)
_PERSON_METADATA = re.compile(
    r",\s*(?:geb(?:oren)?[.]?|wohnhaft|StA\.?|staatsangeh[oö]rigkeit|adresse|anschrift)\b.*$",
    re.I,
)
# Some Liechtenstein administration rows use the documentary identity form
# ``family, given, metadata``.  The second comma is the important boundary: a
# simple ``family, given`` display is still normalized to the conventional
# given/family order, while a metadata-bound register identity keeps the exact
# documented order so the entity, relationship endpoint and derived UBO all
# refer to one stable public identity.
_LI_DOCUMENTARY_PERSON_WITH_METADATA = re.compile(
    r"^[|;:©\s]*(?:\d{1,2}[.)]?\s+)?"
    r"(?P<family>[^,|;:\d]{2,80}),\s*"
    r"(?P<given>[^,|;:\d]{2,80})"
    r"(?=,\s*(?:geb(?:oren)?\.?|born|wohnhaft|StA\.?|staatsangeh[oö]rigkeit|"
    r"nationality|adresse|anschrift)(?:\s|:))",
    re.I,
)
_PERSON_PROSE = re.compile(
    r"\b(?:gesellschaft|interesse|gelegen|erachtet|zweck|bezweckt|kann|darf|wird|werden|"
    r"sowie|insbesondere|gesch[aä]ft|t[aä]tigkeit|verwaltung|bestellt|vertretung)\b",
    re.I,
)
_PERSON_STOPWORDS = {
    "als",
    "am",
    "der",
    "die",
    "das",
    "des",
    "den",
    "dem",
    "ein",
    "eine",
    "im",
    "in",
    "mit",
    "und",
    "oder",
    "sowie",
}
_ORGANIZATION_SUFFIX = re.compile(
    r"\b(?:gmbh|gesmbh|ag|aktiengesellschaft|anstalt|establishment|stiftung|foundation|"
    r"trust|treuunternehmen|limited|ltd|llc|kg|og)\b",
    re.I,
)
_ORGANIZATION_CAPTURE = re.compile(
    r"(?P<name>[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9&'’()./-]*(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&'’()./-]+){0,10}\s+"
    r"(?:GmbH|GesmbH|AG|Aktiengesellschaft|Anstalt|Establishment|Stiftung|Foundation|Trust|"
    r"Treuunternehmen|Limited|Ltd|LLC|KG|OG))\b",
    re.I,
)
_CLAIM_COMPANY_LEGAL_FORM = (
    r"(?:GmbH\s*&\s*Co\s*KG|Gmb(?:H|i|it|t|l|1|r)|"
    r"Gesmb(?:H|i|it|t|l|1|r)|AG|Aktiengesellschaft|Anstalt|Establishment|"
    r"Stiftung|Foundation|Trust|Treuunternehmen|Limited|Ltd|LLC|KG|OG|OHG)"
)
_CLAIM_COMPANY_NAME = (
    rf"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9&'’()./-]*"
    rf"(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9&'’()./-]+){{0,10}}?\s+"
    rf"{_CLAIM_COMPANY_LEGAL_FORM}"
)
_CLAIM_COMPANY_AFTER_PREPOSITION = re.compile(
    rf"\b(?:der|des|of|in|an(?:\s+der)?)\s+(?P<name>{_CLAIM_COMPANY_NAME})\b",
    re.I,
)
_CLAIM_COMPANY_PREFIX = re.compile(
    rf"(?:^|[.;!?]\s*)(?P<name>{_CLAIM_COMPANY_NAME})\s*:\s*",
    re.I,
)


def _compact(text: str | None) -> str:
    # macOS commonly exposes filenames in decomposed Unicode form. Normalize
    # before matching so the same deed title is classified identically whether
    # its umlaut is represented as one code point or a base letter plus mark.
    normalized = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", normalized).strip()


def _transliterate(text: str | None) -> str:
    return (
        _compact(text).lower()
        .replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )


def _source_document_id(segment: SegmentLike) -> str | None:
    return getattr(segment, "source_document_id", None)


def explicit_company_claim_is_bound_to_subject(
    evidence_text: str | None,
    subject_name: str | None,
    *,
    ignored_company_names: Sequence[str] = (),
) -> bool:
    """Reject a claim that explicitly names a different company endpoint.

    Unnamed references such as ``der Gesellschaft`` remain valid because a
    formation deed already supplies a document-local subject. When a company
    is named after a binding preposition or as a clause prefix, however, every
    non-owner endpoint must match the selected subject through the existing
    deterministic company aliases. No fuzzy or page-wide name borrowing is
    permitted.
    """

    subject_aliases = company_matching_aliases(subject_name or "")
    if not subject_aliases:
        return False
    ignored_aliases = [
        company_matching_aliases(name)
        for name in ignored_company_names
        if company_matching_aliases(name)
    ]
    explicit_names = [
        match.group("name")
        for pattern in (_CLAIM_COMPANY_AFTER_PREPOSITION, _CLAIM_COMPANY_PREFIX)
        for match in pattern.finditer(_compact(evidence_text))
    ]
    material_aliases = []
    for name in dict.fromkeys(explicit_names):
        aliases = company_matching_aliases(name)
        if not aliases or any(aliases & ignored for ignored in ignored_aliases):
            continue
        material_aliases.append(aliases)
    return not material_aliases or all(aliases & subject_aliases for aliases in material_aliases)


def is_formation_document(
    segments: Sequence[SegmentLike],
    *,
    filename: str | None = None,
    classification: bool = False,
) -> bool:
    """Recognize a formation deed even when OCR splits its title wording."""

    if filename is None:
        # Downstream document-specific parsers receive stamped segments rather
        # than the routing filename. Recover the same source-local signal so a
        # legacy ASCII-sanitized deed name cannot classify correctly and then
        # lose its formation semantics one stage later.
        filename = " ".join(
            dict.fromkeys(
                str(segment.source_file)
                for segment in segments
                if getattr(segment, "source_file", None)
            )
        )
    filename_text = _compact(filename)
    document_text = _compact(" ".join(segment.text for segment in segments))
    if classification:
        if FORMATION_MARKER.search(filename_text):
            return True
        # Register excerpts can mention their historic formation instrument in
        # later filing rows.  For classification, a text-only marker is valid
        # only in the leading document/title context and together with a deed
        # or explicit company-formation clause.
        history_boundary = FORMATION_CLASSIFICATION_HISTORY_BOUNDARY.search(document_text)
        title_context = (
            document_text[: history_boundary.start()]
            if history_boundary is not None
            else document_text
        )
        leading_text = title_context[:1200]
        formation_match = FORMATION_MARKER.search(leading_text)
        register_match = OFFICIAL_REGISTER_HEADING.search(leading_text)
        return bool(
            formation_match
            and not (
                register_match
                and register_match.start() < formation_match.start()
            )
            and (
                re.search(r"\bnotariatsakt\b", leading_text, re.I)
                or re.search(r"\bfirma\s+der\s+gesellschaft\s+lautet\b", leading_text, re.I)
            )
        )
    document_text = _compact(f"{filename_text} {document_text}")
    if FORMATION_MARKER.search(document_text):
        return True
    # Not every notarial act is a formation deed.  The conjunction keeps this
    # fallback narrow while tolerating OCR that separates the title words.
    return bool(
        re.search(r"\bnotariatsakt\b", document_text, re.I)
        and re.search(r"\berrichtung\b", document_text, re.I)
        and re.search(r"\bgesellschaft\b", document_text, re.I)
    )


def normalize_person_name(value: str | None) -> str:
    """Remove honorifics/titles and normalize register ``surname, given`` rows."""

    candidate = _compact(value).strip(" ,;:-.")
    # Register table rows often retain a numeric reference or a cropped pipe
    # before the actual value.  Strip only those leading structural markers;
    # digits anywhere else continue to make a person candidate invalid.
    candidate = re.sub(r"^[|;:©\s]*(?:\d{1,2}[.)]?\s+)", "", candidate)
    candidate = _PERSON_METADATA.sub("", candidate)
    candidate = re.sub(r"\([^)]*(?:geb|born|StA\.?)[^)]*\)", "", candidate, flags=re.I)
    candidate = _compact(candidate)

    # Liechtenstein management tables commonly render people as
    # ``Surname, Given``.  Reverse only the simple two-cell name form; commas
    # carrying birth/address metadata were removed above.
    comma_parts = [_ACADEMIC_PREFIX.sub("", part.strip()) for part in candidate.split(",")]
    if len(comma_parts) == 2 and all(comma_parts):
        left_tokens = comma_parts[0].split()
        right_tokens = comma_parts[1].split()
        if len(left_tokens) <= 3 and len(right_tokens) <= 3:
            candidate = f"{comma_parts[1]} {comma_parts[0]}"

    candidate = _ACADEMIC_PREFIX.sub("", candidate)
    return normalize_person_display_name(_compact(candidate).strip(" ,;:-."))


def _normalize_liechtenstein_documentary_person_name(value: str | None) -> str | None:
    """Preserve a metadata-bound LI register identity without broad token sorting."""

    match = _LI_DOCUMENTARY_PERSON_WITH_METADATA.match(_compact(value))
    if not match:
        return None
    family = _ACADEMIC_PREFIX.sub("", _compact(match.group("family"))).strip(" ,;:-.")
    given = _ACADEMIC_PREFIX.sub("", _compact(match.group("given"))).strip(" ,;:-.")
    plain_name = _compact(f"{family} {given}")
    if not is_plausible_person_name(plain_name):
        return None
    return normalize_person_display_name(f"{family}, {given}")


def is_plausible_person_name(value: str | None) -> bool:
    """Reject prose and organizations before a register value becomes a person."""

    candidate = normalize_person_name(value)
    if not candidate or len(candidate) > 100 or ":" in candidate:
        return False
    if re.search(r"\d", candidate):
        return False
    if detect_legal_form(candidate) or _ORGANIZATION_SUFFIX.search(candidate):
        return False
    if _PERSON_PROSE.search(candidate):
        return False
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]*", candidate)
    if not 2 <= len(tokens) <= 6:
        return False
    if tokens[0].lower().strip(".") in _PERSON_STOPWORDS:
        return False
    for token in tokens:
        bare = token.strip(".'’-")
        if not bare:
            return False
        if bare.lower() in {"von", "van", "de", "zu"}:
            continue
        if len(bare) < 2 or not bare[0].isupper():
            return False
    return True


def _organization_name(value: str | None) -> str | None:
    candidate = _compact(value).strip(" ,;:-.")
    match = _ORGANIZATION_CAPTURE.search(candidate)
    if not match:
        return None
    name = _compact(match.group("name")).strip(" ,;:-.")
    return name if len(name) <= 160 else None


def _last_person_candidate(value: str) -> str | None:
    candidates = [normalize_person_name(match.group("name")) for match in _PERSON_CAPTURE.finditer(value)]
    plausible = [candidate for candidate in candidates if is_plausible_person_name(candidate)]
    return plausible[-1] if plausible else None


def _first_person_candidate(value: str, *, require_honorific: bool = False) -> str | None:
    pattern = _HONORIFIC_PERSON_CAPTURE if require_honorific else _PERSON_CAPTURE
    for match in pattern.finditer(value):
        candidate = normalize_person_name(match.group("name"))
        if is_plausible_person_name(candidate):
            return candidate
    return None


def _money_from_evidence(evidence: str) -> tuple[Decimal | None, Decimal | None, str | None]:
    parsed_amounts = parse_contribution_line_amounts(evidence)
    if parsed_amounts.subscribed_amount is not None:
        subscribed = parsed_amounts.subscribed_amount
        paid = parsed_amounts.paid_amount
        return subscribed.amount, paid.amount if paid else None, subscribed.currency
    parsed = parse_money_amount(evidence)
    if parsed is None:
        return None, None, None
    return parsed.amount, None, parsed.currency


def _trim_to_clause(value: str) -> str:
    """Keep one prose clause while leaving numeric punctuation intact."""

    compact = _compact(value)
    # Thousands separators have no following whitespace. A full stop followed
    # by a capitalized token is therefore a useful normalized-text boundary,
    # except after a known title/legal-form abbreviation.
    abbreviations = {"dr", "mag", "mmag", "prof", "ing", "lic", "dipl", "gmbh", "ag", "bzw"}
    for boundary in re.finditer(r"[.!?](?=\s+[A-ZÀ-ÖØ-Þ])", compact):
        prefix = compact[: boundary.start()]
        token_match = re.search(r"([A-Za-zÀ-ÖØ-öø-ÿ]+)$", prefix)
        if token_match and token_match.group(1).lower() in abbreviations:
            continue
        return compact[: boundary.end()]
    return compact


def parse_formation_deed_ownerships(
    segments: Sequence[SegmentLike],
    *,
    subject_name: str | None = None,
) -> list[ParsedOwnershipAssignment]:
    """Recover a sole holder only from explicit, internally consistent clauses."""

    if not is_formation_document(segments):
        return []

    capital = extract_share_capital_details(segments)
    sole_holders_by_scope: dict[tuple[str | None, str | None], dict[str, str]] = {}
    sole_holders_by_page: dict[
        tuple[str | None, str | None, int | None],
        dict[str, tuple[str, str]],
    ] = {}
    direct_pattern = re.compile(
        r"(?P<scope>allein(?:ige[rsnm]?\s+)?gesellschafter(?:in)?"
        r"(?:\s+der\s+gesellschaft)?\s*(?:ist|wird|:)?\s*(?P<person>[^;]{3,180}))",
        re.I,
    )
    for segment in segments:
        scope_key = (_source_document_id(segment), segment.source_file)
        scoped_holders = sole_holders_by_scope.setdefault(scope_key, {})
        compact = _compact(segment.text)
        for match in direct_pattern.finditer(compact):
            person_scope = re.split(
                r"\s+und\s+(?:[uü]bernimmt|zeichnet)\b|\b(?:[uü]bernimmt|zeichnet)\b",
                match.group("person"),
                maxsplit=1,
                flags=re.I,
            )[0]
            name = _first_person_candidate(person_scope)
            if name:
                scoped_holders.setdefault(_transliterate(name), name)
                sole_holders_by_page.setdefault(
                    (*scope_key, segment.page),
                    {},
                ).setdefault(
                    _transliterate(name),
                    (name, _trim_to_clause(match.group("scope"))),
                )

    candidates: list[ParsedOwnershipAssignment] = []
    for segment in segments:
        compact = _compact(segment.text)
        scope_key = (_source_document_id(segment), segment.source_file)
        scoped_holders = sole_holders_by_scope.get(scope_key, {})
        # Formation headings and operative clauses commonly live on different
        # pages. The document-wide heading and one uniquely named sole-holder
        # declaration may therefore authenticate a separately wrapped
        # subscription clause from the same source document.
        if not SOLE_HOLDER_MARKER.search(compact) and len(scoped_holders) != 1:
            continue

        scoped_candidates: list[tuple[str, str]] = []

        # ``X übernimmt die gesamte Stammeinlage`` is the strongest common
        # formulation because both the person and the all-capital qualifier
        # live in one short clause.
        for action in re.finditer(r"\b(?:[uü]bernimmt|zeichnet)\b", compact, re.I):
            before = compact[max(0, action.start() - 180) : action.start()]
            after = compact[action.end() : action.end() + 500]
            action_tail = re.split(
                r"[;!?]|\.(?=\s+[A-Za-zÀ-ÖØ-öø-ÿ])",
                after.lstrip(),
                maxsplit=1,
            )[0]
            if not CAPITAL_MARKER.search(action_tail):
                # ``übernimmt`` also governs applications, powers and other
                # formation acts. A later capital sentence cannot turn that
                # unrelated actor into a shareholder.
                continue
            bounded_action_tail = action_tail
            continuation = after.lstrip()[len(action_tail) :]
            paid_continuation = re.match(
                r"\s*;\s*(?P<paid>(?:(?:sie|er)\s+leistet\s+hierauf|"
                r"hierauf\s+geleistet|paid[ -]?up)\b.*?)"
                r"(?=\s*(?:;|[!?]|\.(?=\s+[A-Za-zÀ-ÖØ-öø-ÿ])|$))",
                continuation,
                re.I,
            )
            if paid_continuation is not None:
                # A directly adjacent, explicitly labelled paid-up clause is
                # part of the same subscription fact. Do not cross another
                # semicolon or sentence into an unrelated formation action.
                bounded_action_tail = _compact(
                    f"{action_tail}; {paid_continuation.group('paid')}"
                )
            immediate_before = re.split(r"[.!?;]", before)[-1]
            name = _last_person_candidate(immediate_before)
            fallback_claim = ""
            page_holders = sole_holders_by_page.get((*scope_key, segment.page), {})
            if name is None and len(page_holders) == 1:
                name, fallback_claim = next(iter(page_holders.values()))
            if name:
                name_position = immediate_before.rfind(name)
                scoped_before = (
                    immediate_before[name_position:]
                    if name_position >= 0
                    else fallback_claim
                )
                scope = _trim_to_clause(
                    f"{scoped_before} {action.group(0)} {bounded_action_tail}"
                )
                amount, _paid_amount, currency = _money_from_evidence(scope)
                total_marker = bool(TOTAL_CONTRIBUTION_MARKER.search(action_tail))
                matches_declared_sole_holder = (
                    len(scoped_holders) == 1
                    and _transliterate(name) in scoped_holders
                )
                matches_total_capital = bool(
                    amount is not None
                    and capital.amount is not None
                    and amount == capital.amount
                    and (
                        not currency
                        or not capital.currency
                        or currency.upper() == capital.currency.upper()
                    )
                )
                # Some notarial templates state the sole-holder capacity and
                # full subscribed amount in separate clauses.  Accept that
                # layout only when the named holder is unique and the explicit
                # subscription reconciles exactly to the document's capital.
                if not total_marker and not (
                    matches_declared_sole_holder and matches_total_capital
                ):
                    continue
                scoped_candidates.append((name, scope))

        # Also support passive deed language: ``... wird zur Gänze von X
        # übernommen``.  The bounded tail prevents an earlier notary name from
        # being treated as the shareholder.
        passive_pattern = re.compile(
            r"(?P<scope>(?:stammeinlage|stammkapital)[^.;]{0,260}?"
            r"(?:gesamte[nr]?|zur\s+g[aä]nze|vollst[aä]ndig)[^.;]{0,160}?"
            r"(?:von|durch)\s+(?P<person>[^,;]{3,100}?)\s+(?:[uü]bernommen|gezeichnet))",
            re.I,
        )
        for match in passive_pattern.finditer(compact):
            name = _first_person_candidate(match.group("person"))
            if name:
                scoped_candidates.append((name, _compact(match.group("scope"))))

        # A direct role declaration remains sufficient even if the amount is
        # stated in the immediately adjacent capital sentence.
        for match in direct_pattern.finditer(compact):
            person_scope = re.split(
                r"\s+und\s+(?:[uü]bernimmt|zeichnet)\b|\b(?:[uü]bernimmt|zeichnet)\b",
                match.group("person"),
                maxsplit=1,
                flags=re.I,
            )[0]
            name = _first_person_candidate(person_scope)
            if name:
                evidence = _trim_to_clause(match.group("scope"))
                # Keep an immediately preceding named-company prefix inside
                # the claim evidence.  Dropping ``Other GmbH:`` here would
                # make a foreign sole-holder statement look like an unnamed
                # statement about the selected formation subject.
                preceding_scope = compact[max(0, match.start() - 240) : match.start()]
                company_prefix = re.search(
                    rf"(?P<name>{_CLAIM_COMPANY_NAME})\s*:\s*$",
                    preceding_scope,
                    re.I,
                )
                if company_prefix:
                    evidence = _compact(f"{company_prefix.group('name')}: {evidence}")
                following = compact[match.end() : match.end() + 180]
                if re.match(r"\s*;\s*(?:hierauf\s+geleistet|paid[ -]?up)\b", following, re.I):
                    evidence = _compact(f"{evidence}; {_trim_to_clause(following.lstrip(' ;'))}")
                scoped_candidates.append((name, evidence))

        for name, evidence in scoped_candidates:
            amount, paid_amount, currency = _money_from_evidence(evidence)
            if re.search(r"\bgr[uü]ndungsprivilegiert", evidence, re.I) and not re.search(
                r"\b(?:[uü]bernimmt|zeichnet)\b",
                evidence,
                re.I,
            ):
                # A formation-privileged amount is neither the subscribed
                # contribution nor the paid amount.  Keep the explicit sole
                # holder but do not relabel that distinct legal figure.
                amount = None
                paid_amount = None
                currency = None
            candidates.append(
                ParsedOwnershipAssignment(
                    name=name,
                    amount=amount,
                    currency=currency,
                    ownership_percent=Decimal("100"),
                    evidence_text=evidence[:800],
                    source_file=segment.source_file,
                    source_document_id=_source_document_id(segment),
                    page=segment.page,
                    paid_amount=paid_amount,
                    provenance_type="formation_deed_sole_holder",
                )
            )

    by_name: dict[str, ParsedOwnershipAssignment] = {}
    for candidate in candidates:
        if subject_name and not explicit_company_claim_is_bound_to_subject(
            candidate.evidence_text,
            subject_name,
            ignored_company_names=(candidate.name,),
        ):
            continue
        key = _transliterate(candidate.name)
        current = by_name.get(key)
        if current is None or (current.amount is None and candidate.amount is not None):
            by_name[key] = candidate

    # Two different alleged sole shareholders are contradictory.  Returning
    # neither is safer than manufacturing two simultaneous 100% holdings.
    return list(by_name.values()) if len(by_name) <= 1 else []


def parse_formation_deed_notarial_actors(segments: Sequence[SegmentLike]) -> list[ParsedNamedActor]:
    """Recover only a person explicitly bound to the notarial substitute role.

    The actor authenticates the deed but has no company-law endpoint, so this
    parser intentionally emits an entity without manufacturing a relationship.
    """

    if not is_formation_document(segments):
        return []

    recovered: dict[str, ParsedNamedActor] = {}
    for segment in segments:
        compact = _compact(segment.text)
        for marker in NOTARIAL_SUBSTITUTE_MARKER.finditer(compact):
            raw_tail = compact[marker.end() : marker.end() + 160]
            tail = raw_tail.lstrip(" ,;:-")
            stripped_prefix_length = len(raw_tail) - len(tail)
            # A notarial introduction commonly continues with appearance or
            # representation details.  Those words are not part of the actor
            # identity and may contain other people, so stop before them.
            person_scope = re.split(
                r"[,;]|\b(?:geboren|wohnhaft|erschienen|handelnd|als\s+vertreter)\b",
                tail,
                maxsplit=1,
                flags=re.I,
            )[0]
            name = _first_person_candidate(person_scope[:100])
            if name is None:
                continue
            evidence = _compact(
                compact[
                    marker.start() : marker.end() + stripped_prefix_length + len(person_scope)
                ]
            )
            key = _transliterate(name)
            recovered.setdefault(
                key,
                ParsedNamedActor(
                    name=name,
                    entity_type="person",
                    evidence_text=evidence[:800],
                    source_file=segment.source_file,
                    source_document_id=_source_document_id(segment),
                    page=segment.page,
                ),
            )
    return list(recovered.values())


def parse_formation_deed_notarial_venue_organizations(
    segments: Sequence[SegmentLike],
) -> list[ParsedNamedActor]:
    """Keep an explicitly named notarial venue without making it the target.

    Formation deeds can identify the premises of an unrelated organization in
    their notarial introduction.  The subject parser correctly excludes that
    introduction from target resolution; this bounded parser preserves only
    the organization itself as document-local context.  It deliberately emits
    no graph edge, because a venue statement proves neither ownership nor a
    corporate role.
    """

    if not is_formation_document(segments):
        return []

    recovered: dict[str, ParsedNamedActor] = {}
    for segment in segments:
        compact = _compact(segment.text)
        for marker in NOTARIAL_VENUE_MARKER.finditer(compact):
            context_start = max(0, marker.start() - 400)
            context_end = min(len(compact), marker.end() + 400)
            if not NOTARIAL_CONTEXT_MARKER.search(compact[context_start:context_end]):
                continue

            raw_tail = compact[marker.end() : marker.end() + 200]
            tail = raw_tail.lstrip(" ,;:-")
            stripped_prefix_length = len(raw_tail) - len(tail)
            organization_match = _ORGANIZATION_CAPTURE.match(tail)
            if organization_match is None:
                continue
            name = _compact(organization_match.group("name")).strip(" ,;:-.")
            if not name or len(name) > 160:
                continue
            evidence = _compact(
                compact[
                    marker.start() : marker.end()
                    + stripped_prefix_length
                    + organization_match.end()
                ]
            )
            key = _transliterate(name)
            recovered.setdefault(
                key,
                ParsedNamedActor(
                    name=name,
                    entity_type="company",
                    evidence_text=evidence[:800],
                    source_file=segment.source_file,
                    source_document_id=_source_document_id(segment),
                    page=segment.page,
                ),
            )
    return list(recovered.values())


def parse_formation_deed_authorizations(segments: Sequence[SegmentLike]) -> list[ParsedRoleAssignment]:
    """Parse named representatives only inside a bounded power-of-attorney clause."""

    if not is_formation_document(segments):
        return []

    recovered: dict[str, ParsedRoleAssignment] = {}
    for segment in segments:
        compact = _compact(segment.text)
        # As with ownership, keep the clause page-bounded while accepting a
        # formation heading elsewhere in the same uploaded document.
        if not POA_MARKER.search(compact):
            continue
        for marker in re.finditer(r"\b(?:bevollm[aä]chtigt|erteilt)\b", compact, re.I):
            # A representative follows the operative verb. Limit the scope to
            # one short clause so later law-firm contacts or witnesses cannot
            # become additional authorization edges. ``erteilt`` is accepted
            # only where the same clause explicitly says Vollmacht.
            clause = compact[marker.start() : marker.start() + 500]
            if re.fullmatch(r"erteilt", marker.group(0), re.I) and not re.search(r"\bvollmacht\b", clause, re.I):
                continue
            clause = re.split(
                r"(?:;|\b(?:schlussbestimmungen|kanzleianschrift)\b)",
                clause,
                maxsplit=1,
                flags=re.I,
            )[0]
            clause = _trim_to_clause(clause)
            tail = clause[marker.end() - marker.start() :]
            labelled_role = re.search(
                r"^\s*(?:dem|der|den|die)?\s*bevollm[aä]chtigte(?:n|r)?\s+(?P<person>[^,;]{3,100})",
                tail,
                re.I,
            )
            labelled_scope = ""
            if labelled_role:
                labelled_scope = re.split(
                    r"\b(?:ausschlie[ßs]lich|vollmacht|zur|f[uü]r)\b",
                    labelled_role.group("person"),
                    maxsplit=1,
                    flags=re.I,
                )[0]
            name = _first_person_candidate(labelled_scope) if labelled_scope else None
            if name is None:
                name = _first_person_candidate(tail, require_honorific=True)
            if name is None:
                # Title-free deed templates are accepted only when the name is
                # immediately after the operative verb, never from arbitrary
                # later text in the section.
                immediate = re.sub(
                    r"^(?:\s*(?:hiermit|an|f[uü]r|dem|der|den|die)\b[,:]?\s*)+",
                    "",
                    tail,
                    flags=re.I,
                )
                name = _first_person_candidate(immediate[:120])
            if name is None:
                continue
            key = _transliterate(name)
            recovered.setdefault(
                key,
                ParsedRoleAssignment(
                    name=name,
                    entity_type="person",
                    relationship_type="authorized_representative_of",
                    evidence_text=_compact(clause)[:800],
                    source_file=segment.source_file,
                    source_document_id=_source_document_id(segment),
                    page=segment.page,
                ),
            )

        # Some templates use a labelled value rather than an operative verb.
        # Only the text immediately following that label is in scope.
        for labelled in re.finditer(r"\bbevollm[aä]chtigte(?:r|n)?\s*:\s*(?P<tail>[^;]{0,180})", compact, re.I):
            labelled_tail = _trim_to_clause(labelled.group("tail"))
            name = _first_person_candidate(labelled_tail, require_honorific=True)
            if name is None:
                name = _first_person_candidate(labelled_tail[:100])
            if name is None:
                continue
            key = _transliterate(name)
            recovered.setdefault(
                key,
                ParsedRoleAssignment(
                    name=name,
                    entity_type="person",
                    relationship_type="authorized_representative_of",
                    evidence_text=_compact(labelled.group(0))[:800],
                    source_file=segment.source_file,
                    source_document_id=_source_document_id(segment),
                    page=segment.page,
                ),
            )
    return list(recovered.values())


@dataclass(frozen=True)
class _LayoutLine:
    raw: str
    compact: str
    cells: tuple[str, ...]


def _layout_lines(text: str) -> list[_LayoutLine]:
    lines: list[_LayoutLine] = []
    for raw_line in (text or "").splitlines():
        compact = _compact(raw_line)
        if not compact:
            continue
        cells = tuple(
            cell
            for part in re.split(r"\s*\|\s*|\t+|\s{2,}", raw_line.strip())
            if (cell := _compact(part))
        )
        lines.append(
            _LayoutLine(
                raw=raw_line.strip(),
                compact=compact,
                cells=cells or (compact,),
            )
        )
    return lines


SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "delivery_address",
        re.compile(
            r"^(?:repr[aä]sentanz\s*/\s*zustelladresse|representative\s*/\s*delivery\s+address)\b",
            re.I,
        ),
    ),
    (
        "representative",
        re.compile(
            r"^(?:repr[aä]sentanz|representative)\b",
            re.I,
        ),
    ),
    ("delivery_address", re.compile(r"^(?:zustelladresse|delivery\s+address)\b", re.I)),
    ("managing_director", re.compile(r"^(?:gesch[aä]ftsf[uü]hrer(?:/in)?|managing\s+director)\b", re.I)),
    ("auditor", re.compile(r"^(?:revisionsstelle|abschlusspr[uü]fer(?:/in)?|auditor)\b", re.I)),
    ("ownership", re.compile(r"^(?:gesellschafter(?:/in)?|shareholders?|anteilsinhaber)\b", re.I)),
    (
        "administration",
        re.compile(r"^(?:verwaltung|organe|vertretungsberechtigte|persons?\s+and\s+functions?)\b", re.I),
    ),
    ("purpose", re.compile(r"^(?:zweck|purpose|gegenstand|unternehmenszweck)\b", re.I)),
    ("capital", re.compile(r"^(?:kapital|stammkapital|share\s+capital)\b", re.I)),
    ("seat", re.compile(r"^(?:sitz|registered\s+office)\b", re.I)),
    ("company", re.compile(r"^(?:firma|name|legal\s+form|rechtsform|register(?:nummer|\s+number))\b", re.I)),
)
ROLE_LABELS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "managing_director",
        re.compile(
            r"^(?:gesch[aä]ftsf[uü]hrer(?:/in)?|managing\s+director)"
            r"(?:\s+(?:mit\s+)?(?:einzel|kollektiv)unterschrift.*)?$",
            re.I,
        ),
        "managing_director_of",
    ),
    ("auditor", re.compile(r"^(?:revisionsstelle|abschlusspr[uü]fer(?:/in)?|auditor)$", re.I), "auditor_of"),
    (
        "representative",
        re.compile(r"^(?:repr[aä]sentanz|repr[aä]sentant(?:/in)?|representative)$", re.I),
        "authorized_representative_of",
    ),
)
TABLE_HEADER_PATTERN = re.compile(
    r"^(?:name|funktion|function|zeichnungsart|art\s+der\s+zeichnung|anteil|betrag|betrag\s+chf|adresse)$",
    re.I,
)
LI_ROLE_DELETED_MARKER = re.compile(
    r"\b(?:gel[oö]scht|geloescht|l[oö]schung|loeschung|deleted|removed|ceased)\b",
    re.I,
)


def _pipe_cells_preserving_empty_values(line: _LayoutLine) -> tuple[str, ...] | None:
    """Return aligned cells only when the source retained pipe boundaries."""

    if "|" not in line.raw:
        return None
    return tuple(_compact(cell) for cell in line.raw.split("|"))


def _li_role_grid_columns(cells: tuple[str, ...]) -> dict[str, int] | None:
    """Resolve the official LI administration/change columns by their labels."""

    normalized = [_transliterate(cell).strip(" .:-") for cell in cells]

    def unique_index(pattern: str) -> int | None:
        matches = [
            index
            for index, value in enumerate(normalized)
            if re.fullmatch(pattern, value, re.I)
        ]
        return matches[0] if len(matches) == 1 else None

    columns = {
        "entered": unique_index(r"(?:ei|eintragung|entered)"),
        "amended": unique_index(r"(?:ae|aenderung|amended)"),
        "deleted": unique_index(r"(?:loe|lo|loeschung|deleted)"),
        "name": unique_index(r"(?:angaben\s+zur\s+verwaltung|name)"),
        "role": unique_index(r"(?:funktion|function)"),
    }
    if any(index is None for index in columns.values()):
        return None
    return {key: int(index) for key, index in columns.items()}


def _li_pipe_row_starts_new_section(cells: tuple[str, ...]) -> bool:
    """Distinguish a following labelled section from a malformed grid row."""

    first_value = next((cell for cell in cells if cell), "")
    return any(pattern.match(first_value) for _kind, pattern in SECTION_PATTERNS)


def _li_deletion_cell_is_populated(value: str) -> bool:
    """Treat every material deletion-column value as proof the row is former."""

    return _compact(value).casefold() not in {"", "-", "–", "—", "0"}


def _section_kind(line: _LayoutLine) -> tuple[str, str] | None:
    # OCR often prefixes the real administration heading with change-log
    # columns ("Ei/Ae/Lö").  Require its companion function columns so a
    # cross-reference such as "siehe Angaben zur Verwaltung" does not open the
    # administration section prematurely.
    if re.search(r"\bangaben\s+zur\s+verwaltung\b", line.compact, re.I) and re.search(
        r"\b(?:funktion|zeichnungsart)\b",
        line.compact,
        re.I,
    ):
        return "administration", ""
    for kind, pattern in SECTION_PATTERNS:
        for cell in line.cells:
            match = pattern.match(cell)
            if not match:
                continue
            tail = _compact(cell[match.end() :].lstrip(" :|-"))
            return kind, tail
        match = pattern.match(line.compact)
        if match:
            return kind, _compact(line.compact[match.end() :].lstrip(" :|-"))
    return None


def _exact_role_label(value: str) -> tuple[str, str] | None:
    compact = _compact(value)
    for kind, pattern, relationship_type in ROLE_LABELS:
        if pattern.fullmatch(compact):
            return kind, relationship_type
    return None


def _candidate_from_value(value: str, *, role_kind: str) -> tuple[str, str] | None:
    if role_kind in {"auditor", "representative"}:
        organization_scope = value
        if role_kind == "representative":
            c_o_match = re.search(r"\bc\s*/\s*o\s+(?P<value>.+)$", value, re.I)
            if c_o_match:
                organization_scope = c_o_match.group("value")
        organization = _organization_name(organization_scope)
        if organization:
            return organization, "company"
    # This helper is used only inside the verified Liechtenstein register
    # parser. Prefer the metadata-bound documentary identity when available;
    # all ordinary comma names retain the existing conventional normalization.
    person = _normalize_liechtenstein_documentary_person_name(value) or normalize_person_name(value)
    if role_kind == "managing_director" and is_plausible_person_name(person):
        return person, "person"
    if role_kind in {"auditor", "representative"} and is_plausible_person_name(person):
        return person, "person"
    return None


def _row_role_assignment(line: _LayoutLine) -> tuple[str, str, str, str] | None:
    """Return name, entity type, relation, and role from one explicit row."""

    for index, cell in enumerate(line.cells):
        role = _exact_role_label(cell)
        if role is None:
            continue
        role_kind, relationship_type = role
        candidates = [*reversed(line.cells[:index]), *line.cells[index + 1 :]]
        for value in candidates:
            if TABLE_HEADER_PATTERN.fullmatch(value):
                continue
            parsed = _candidate_from_value(value, role_kind=role_kind)
            if parsed:
                return parsed[0], parsed[1], relationship_type, role_kind

    # Some extractors keep line boundaries but collapse the intra-row column
    # gaps.  In that case a role label is still an explicit right-hand anchor.
    for role_kind, pattern, relationship_type in ROLE_LABELS:
        inline = re.search(rf"^(?P<name>.+?)\s+(?P<role>{pattern.pattern.strip('^$')})(?:\s+.*)?$", line.compact, re.I)
        if not inline:
            continue
        parsed = _candidate_from_value(inline.group("name"), role_kind=role_kind)
        if parsed:
            return parsed[0], parsed[1], relationship_type, role_kind
    return None


def _is_liechtenstein_register(segments: Sequence[SegmentLike]) -> bool:
    header = _compact(" ".join(segment.text[:1600] for segment in segments[:2]))
    return bool(
        re.search(r"\bFL[-\s]?\d{1,8}(?:\.\d{3}\.\d{3}-\d)?\b", header, re.I)
        or re.search(r"\b(?:liechtenstein|[oö]ffentlichkeitsregister|amt\s+f[uü]r\s+justiz)\b", header, re.I)
    )


def parse_liechtenstein_role_assignments(segments: Sequence[SegmentLike]) -> list[ParsedRoleAssignment]:
    """Recover LI register roles while respecting purpose/section boundaries."""

    if not _is_liechtenstein_register(segments):
        return []
    recovered: dict[tuple[str, str], ParsedRoleAssignment] = {}

    for segment in segments:
        layout_lines = _layout_lines(segment.text)

        current_section: str | None = None
        pending_candidate: tuple[str, str, str] | None = None
        role_grid_columns: dict[str, int] | None = None
        for line in layout_lines:
            aligned_cells = _pipe_cells_preserving_empty_values(line)
            detected_grid_columns = (
                _li_role_grid_columns(aligned_cells)
                if aligned_cells is not None
                else None
            )
            if detected_grid_columns is not None:
                role_grid_columns = detected_grid_columns
                current_section = "administration"
                pending_candidate = None
                continue

            if LI_ROLE_DELETED_MARKER.search(line.compact):
                pending_candidate = None
                continue

            if aligned_cells is not None and role_grid_columns is not None:
                if _li_pipe_row_starts_new_section(aligned_cells):
                    role_grid_columns = None
                else:
                    required_index = max(role_grid_columns.values())
                    if len(aligned_cells) <= required_index:
                        # Once the official change columns are recognized, a
                        # shifted row is unsafe to reinterpret positionally.
                        pending_candidate = None
                        continue
                    if _li_deletion_cell_is_populated(
                        aligned_cells[role_grid_columns["deleted"]]
                    ):
                        pending_candidate = None
                        continue
                    role = _exact_role_label(
                        aligned_cells[role_grid_columns["role"]]
                    )
                    if role is None:
                        pending_candidate = None
                        continue
                    role_kind, relationship_type = role
                    parsed = _candidate_from_value(
                        aligned_cells[role_grid_columns["name"]],
                        role_kind=role_kind,
                    )
                    if parsed is not None:
                        key = (_transliterate(parsed[0]), relationship_type)
                        recovered.setdefault(
                            key,
                            ParsedRoleAssignment(
                                name=parsed[0],
                                entity_type=parsed[1],
                                relationship_type=relationship_type,
                                evidence_text=line.compact[:800],
                                source_file=segment.source_file,
                                source_document_id=_source_document_id(segment),
                                page=segment.page,
                            ),
                        )
                    pending_candidate = None
                    continue

            section = _section_kind(line)
            row_assignment = (
                None
                if section and section[0] == "delivery_address"
                else _row_role_assignment(line)
            )
            exact_role = _exact_role_label(line.compact)

            # A role-bearing table row is self-contained.  It is accepted in
            # administration/role sections, but never while purpose prose is
            # active even if the prose happens to mention an organ title.
            if row_assignment and current_section != "purpose":
                name, entity_type, relationship_type, role_kind = row_assignment
                key = (_transliterate(name), relationship_type)
                recovered.setdefault(
                    key,
                    ParsedRoleAssignment(
                        name=name,
                        entity_type=entity_type,
                        relationship_type=relationship_type,
                        evidence_text=line.compact[:800],
                        source_file=segment.source_file,
                        source_document_id=_source_document_id(segment),
                        page=segment.page,
                    ),
                )
                # The row itself already establishes the complete role. Stay
                # in administration scope so later footer/signature names are
                # not inherited as additional directors.
                current_section = "administration"
                pending_candidate = None
                continue

            # With vertically extracted columns the name can precede its role
            # on the next physical line. Resolve that pair before treating the
            # role label itself as a new section heading.
            if current_section == "administration" and exact_role and pending_candidate:
                role_kind, relationship_type = exact_role
                parsed = _candidate_from_value(pending_candidate[0], role_kind=role_kind)
                if parsed:
                    evidence = _compact(f"{pending_candidate[2]} {line.compact}")
                    key = (_transliterate(parsed[0]), relationship_type)
                    recovered.setdefault(
                        key,
                        ParsedRoleAssignment(
                            name=parsed[0],
                            entity_type=parsed[1],
                            relationship_type=relationship_type,
                            evidence_text=evidence[:800],
                            source_file=segment.source_file,
                            source_document_id=_source_document_id(segment),
                            page=segment.page,
                        ),
                    )
                pending_candidate = None
                continue

            if section:
                section_kind, tail = section
                current_section = section_kind
                pending_candidate = None
                if section_kind in {"managing_director", "auditor", "representative"} and tail:
                    parsed = _candidate_from_value(tail, role_kind=section_kind)
                    if parsed:
                        relationship_type = dict(
                            managing_director="managing_director_of",
                            auditor="auditor_of",
                            representative="authorized_representative_of",
                        )[section_kind]
                        key = (_transliterate(parsed[0]), relationship_type)
                        recovered.setdefault(
                            key,
                            ParsedRoleAssignment(
                                name=parsed[0],
                                entity_type=parsed[1],
                                relationship_type=relationship_type,
                                evidence_text=line.compact[:800],
                                source_file=segment.source_file,
                                source_document_id=_source_document_id(segment),
                                page=segment.page,
                            ),
                        )
                continue

            if current_section == "purpose":
                pending_candidate = None
                continue

            if current_section in {"managing_director", "auditor", "representative"}:
                parsed = _candidate_from_value(line.compact, role_kind=current_section)
                if not parsed:
                    continue
                relationship_type = dict(
                    managing_director="managing_director_of",
                    auditor="auditor_of",
                    representative="authorized_representative_of",
                )[current_section]
                key = (_transliterate(parsed[0]), relationship_type)
                recovered.setdefault(
                    key,
                    ParsedRoleAssignment(
                        name=parsed[0],
                        entity_type=parsed[1],
                        relationship_type=relationship_type,
                        evidence_text=line.compact[:800],
                        source_file=segment.source_file,
                        source_document_id=_source_document_id(segment),
                        page=segment.page,
                    ),
                )
                # A representation block commonly continues with its postal
                # delivery address. Once the named representative is captured,
                # subsequent lines must not be reconsidered as more people.
                current_section = "delivery_address" if current_section == "representative" else "administration"
                continue

            if current_section == "administration":
                # Administration tables sometimes put the name on one physical
                # line and the function on the next.  Retain only one adjacent
                # candidate and require the following line to be an exact role.
                role = _exact_role_label(line.compact)
                if role and pending_candidate:
                    role_kind, relationship_type = role
                    parsed = _candidate_from_value(pending_candidate[0], role_kind=role_kind)
                    if parsed:
                        evidence = _compact(f"{pending_candidate[2]} {line.compact}")
                        key = (_transliterate(parsed[0]), relationship_type)
                        recovered.setdefault(
                            key,
                            ParsedRoleAssignment(
                                name=parsed[0],
                                entity_type=parsed[1],
                                relationship_type=relationship_type,
                                evidence_text=evidence[:800],
                                source_file=segment.source_file,
                                source_document_id=_source_document_id(segment),
                                page=segment.page,
                            ),
                        )
                    pending_candidate = None
                    continue
                organization = _organization_name(line.compact)
                if organization:
                    pending_candidate = (organization, "company", line.compact)
                    continue
                person = _normalize_liechtenstein_documentary_person_name(line.compact) or normalize_person_name(
                    line.compact
                )
                # Keep the raw value until an adjacent exact role label binds
                # it. Re-normalizing an already reconciled comma name would
                # otherwise reverse the documentary order a second time.
                pending_candidate = (
                    (line.compact, "person", line.compact)
                    if is_plausible_person_name(person)
                    else None
                )

    return list(recovered.values())


def _ownership_name(line: _LayoutLine) -> str | None:
    for cell in line.cells:
        if TABLE_HEADER_PATTERN.fullmatch(cell) or parse_money_amount(cell) is not None:
            continue
        organization = _organization_name(cell)
        if organization:
            return organization
        person = normalize_person_name(cell)
        if is_plausible_person_name(person):
            return person
    organization = _organization_name(line.compact)
    if organization:
        return organization
    return None


@dataclass(frozen=True)
class _LiechtensteinCapitalGridHeader:
    columns: dict[str, int]
    ambiguity: str | None = None


LI_GRID_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("owner", re.compile(r"\b(?:gesellschafter(?:/in|in)?|shareholders?)\b", re.I)),
    (
        "subscribed",
        re.compile(
            r"\b(?:stammeinlage|capital\s+contribution|subscribed\s+(?:capital|contribution)|capital\s+subscribed)\b",
            re.I,
        ),
    ),
    (
        "paid",
        re.compile(
            r"\b(?:hierauf\s+geleistet|einbezahlt|eingezahlt|paid(?:[ -]+up)?\s+(?:capital|amount)|capital\s+paid|amount\s+paid)\b",
            re.I,
        ),
    ),
    (
        "capital",
        re.compile(r"\b(?:stammkapital|share\s+capital|total\s+capital|nominal\s+capital)\b", re.I),
    ),
)


def _liechtenstein_capital_grid_columns(
    line: _LayoutLine,
) -> _LiechtensteinCapitalGridHeader | None:
    """Bind LI monetary semantics to unique header cells, never positions."""

    columns: dict[str, int] = {}
    ambiguity: str | None = None
    recognized_cells = 0
    for index, cell in enumerate(line.cells):
        normalized = _transliterate(cell)
        matches = [kind for kind, pattern in LI_GRID_HEADER_PATTERNS if pattern.search(normalized)]
        if not matches:
            continue
        recognized_cells += 1
        if len(matches) != 1:
            ambiguity = "li_ownership_table:ambiguous_header_cell"
            continue
        kind = matches[0]
        if kind in columns:
            ambiguity = "li_ownership_table:duplicate_header_column"
            continue
        columns[kind] = index

    # A lone section title (for example ``KAPITAL | CHF 10.000``) is not a
    # shareholder-grid header. Two recognised semantic labels are sufficient
    # to identify a reduced table whose missing columns must then be handled
    # explicitly below.
    if recognized_cells < 2:
        return None
    if not {"owner", "subscribed"}.issubset(columns):
        ambiguity = ambiguity or "li_ownership_table:missing_required_header_column"
    return _LiechtensteinCapitalGridHeader(columns=columns, ambiguity=ambiguity)


def _compatible_paid_amount(
    subscribed: ParsedMoneyAmount,
    paid: ParsedMoneyAmount | None,
) -> ParsedMoneyAmount | None:
    """Keep a paid-up observation only when its header-bound amount is coherent."""

    if paid is None:
        return None
    if subscribed.currency and paid.currency and subscribed.currency.upper() != paid.currency.upper():
        return None
    if paid.amount > subscribed.amount:
        return None
    return paid


def parse_liechtenstein_ownerships(
    segments: Sequence[SegmentLike],
    *,
    ambiguities: list[str] | None = None,
) -> list[ParsedOwnershipAssignment]:
    """Parse and reconcile explicit shareholder rows from an LI section."""

    if not _is_liechtenstein_register(segments):
        return []
    ambiguity_sink = ambiguities if ambiguities is not None else []
    recovered: list[ParsedOwnershipAssignment] = []
    explicit_shareholder_names: list[str] = []
    capital = extract_share_capital_details(segments)
    header_bound_capitals: list[ParsedMoneyAmount] = []
    table_ambiguous = False

    for segment in segments:
        layout_lines = _layout_lines(segment.text)

        # Some official extracts place capital, contribution, shareholder and
        # representation headers on the same physical row.  A single-section
        # state machine necessarily loses three of those columns, so parse the
        # immediately following grid rows independently and select the second
        # monetary cell as the contribution when the first is total capital.
        grid_rows_remaining = 0
        grid_active = False
        grid_columns: dict[str, int] | None = None
        parsed_grid_rows: set[str] = set()
        for line in layout_lines:
            detected_header = _liechtenstein_capital_grid_columns(line)
            if detected_header is not None:
                if detected_header.ambiguity:
                    ambiguity_sink.append(detected_header.ambiguity)
                    table_ambiguous = True
                    grid_active = False
                    grid_columns = None
                    continue
                grid_active = True
                grid_rows_remaining = 64
                grid_columns = detected_header.columns
                continue
            role_holder = re.search(r"(?P<value>.+?)\s+gesellschafter(?:/in|in)?\s*$", line.compact, re.I)
            if role_holder:
                organization = _organization_name(role_holder.group("value"))
                if organization:
                    explicit_shareholder_names.append(organization)
            if not grid_active:
                continue
            section = _section_kind(line)
            if section and section[0] not in {"ownership", "capital", "representative", "delivery_address"}:
                grid_active = False
                continue
            grid_rows_remaining -= 1
            if grid_rows_remaining <= 0:
                grid_active = False
            owner_scope = re.split(r"\bc\s*/\s*o\b", line.compact, maxsplit=1, flags=re.I)[0]
            owner_name: str | None = None
            contribution: ParsedMoneyAmount | None = None
            paid: ParsedMoneyAmount | None = None
            row_capital: ParsedMoneyAmount | None = None
            if grid_columns and len(line.cells) > max(grid_columns.values()):
                owner_cell = line.cells[grid_columns["owner"]]
                header_bound_owner = _ownership_name(
                    _LayoutLine(raw=owner_cell, compact=owner_cell, cells=(owner_cell,))
                )
                header_bound_contribution = parse_money_amount(line.cells[grid_columns["subscribed"]])
                if header_bound_owner is not None and header_bound_contribution is not None:
                    owner_name = header_bound_owner
                    contribution = header_bound_contribution
                if contribution is not None and "paid" in grid_columns:
                    paid = _compatible_paid_amount(
                        contribution,
                        parse_money_amount(line.cells[grid_columns["paid"]]),
                    )
                if "capital" in grid_columns:
                    row_capital = parse_money_amount(line.cells[grid_columns["capital"]])

                row_looks_material = bool(
                    header_bound_owner
                    or header_bound_contribution
                    or any(parse_money_amount(cell) is not None for cell in line.cells)
                )
                if row_looks_material and (header_bound_owner is None or header_bound_contribution is None):
                    # Native PDF extraction can omit an empty repeated-capital
                    # cell and shift the remaining row left. Discard the
                    # partial positional interpretation and let the tightly
                    # bounded compressed-row rules below decide whether the
                    # row is still unambiguous.
                    owner_name = None
                    contribution = None
                    paid = None
                    row_capital = None
                if owner_name and contribution:
                    if "capital" in grid_columns and row_capital is None:
                        ambiguity_sink.append("li_ownership_table:missing_header_bound_capital_value")
                        table_ambiguous = True
                        continue
                    if row_capital is not None:
                        currencies = {
                            value.currency.upper()
                            for value in (row_capital, contribution, paid)
                            if value is not None and value.currency
                        }
                        if len(currencies) > 1 or contribution.amount > row_capital.amount:
                            ambiguity_sink.append("li_ownership_table:inconsistent_header_bound_values")
                            table_ambiguous = True
                            continue
                        header_bound_capitals.append(row_capital)
                    recovered.append(
                        ParsedOwnershipAssignment(
                            name=owner_name,
                            amount=contribution.amount,
                            currency=contribution.currency,
                            ownership_percent=None,
                            evidence_text=line.compact[:800],
                            source_file=segment.source_file,
                            source_document_id=_source_document_id(segment),
                            page=segment.page,
                            paid_amount=paid.amount if paid is not None else None,
                        )
                    )
                    parsed_grid_rows.add(line.compact)
                    continue

            # OCR can collapse empty cells, so retain the established conservative
            # fallback for one/two-money-column tables. Three monetary values are
            # never position-guessed: they require the explicit header map above.
            owner_name = owner_name or _organization_name(owner_scope)
            money_cells = [
                parsed
                for cell in line.cells
                if (parsed := parse_money_amount(cell)) is not None
            ]
            # LI register OCR can remove empty grid cells while retaining their
            # left-to-right order.  In that layout a registration number in the
            # owner cell looks like a third amount and defeats the generic
            # two-money fallback.  Recover only the explicit capital/subscribed
            # pair: the labelled header order must be intact, the row must be
            # physically compressed, both observations must carry the same
            # currency as the independently parsed capital, and the first must
            # equal that capital.  A paid amount is deliberately not inferred.
            currency_bound_money = [parsed for parsed in money_cells if parsed.currency]
            compressed_explicit_grid = bool(
                grid_columns
                and "paid" not in grid_columns
                and "capital" in grid_columns
                and len(line.cells) <= max(grid_columns.values())
                and grid_columns["capital"] < grid_columns["subscribed"] < grid_columns["owner"]
            )
            capital_currency = (capital.currency or "").upper()
            if (
                contribution is None
                and compressed_explicit_grid
                and owner_name is not None
                and capital.amount is not None
                and capital_currency
                and len(currency_bound_money) == 2
                and currency_bound_money[0].amount == capital.amount
                and all(
                    (money.currency or "").upper() == capital_currency
                    for money in currency_bound_money
                )
            ):
                contribution = currency_bound_money[1]
            reduced_compressed_grid = bool(
                grid_columns
                and set(grid_columns) == {"owner", "subscribed"}
                and len(money_cells) == 1
            )
            independently_bounded_single_value = bool(
                grid_columns
                and "capital" in grid_columns
                and "paid" not in grid_columns
                and owner_name is not None
                and capital.amount is not None
                and len(currency_bound_money) == 1
                and currency_bound_money[0].amount <= capital.amount
                and (
                    not capital.currency
                    or not currency_bound_money[0].currency
                    or capital.currency.upper() == currency_bound_money[0].currency.upper()
                )
            )
            if contribution is None and (reduced_compressed_grid or independently_bounded_single_value):
                contribution = money_cells[0]
            elif contribution is None and owner_name is not None and money_cells:
                # Once a header advertises several monetary meanings, lost cell
                # boundaries make positional selection unsafe, especially for
                # reordered paid/subscribed/capital columns.
                ambiguity_sink.append("li_ownership_table:collapsed_monetary_columns")
                table_ambiguous = True
                continue
            if owner_name and contribution is not None:
                recovered.append(
                    ParsedOwnershipAssignment(
                        name=owner_name,
                        amount=contribution.amount,
                        currency=contribution.currency,
                        ownership_percent=None,
                        evidence_text=line.compact[:800],
                        source_file=segment.source_file,
                        source_document_id=_source_document_id(segment),
                        page=segment.page,
                        paid_amount=paid.amount if paid is not None else None,
                    )
                )
                parsed_grid_rows.add(line.compact)

        current_section: str | None = None
        pending_name: tuple[str, str] | None = None
        for line in layout_lines:
            if line.compact in parsed_grid_rows:
                continue
            section = _section_kind(line)
            if section:
                current_section = section[0]
                pending_name = None
                # A labelled ownership row may share the heading line.
                if current_section != "ownership" or not section[1]:
                    continue
                line = _LayoutLine(
                    raw=section[1],
                    compact=section[1],
                    cells=(section[1],),
                )
            if current_section != "ownership":
                continue
            if all(TABLE_HEADER_PATTERN.fullmatch(cell) for cell in line.cells):
                continue

            name = _ownership_name(line)
            amount_info = parse_money_amount(line.compact)
            if name and amount_info:
                recovered.append(
                    ParsedOwnershipAssignment(
                        name=name,
                        amount=amount_info.amount,
                        currency=amount_info.currency,
                        ownership_percent=None,
                        evidence_text=line.compact[:800],
                        source_file=segment.source_file,
                        source_document_id=_source_document_id(segment),
                        page=segment.page,
                    )
                )
                pending_name = None
                continue
            if name:
                pending_name = (name, line.compact)
                continue
            if pending_name and amount_info:
                recovered.append(
                    ParsedOwnershipAssignment(
                        name=pending_name[0],
                        amount=amount_info.amount,
                        currency=amount_info.currency,
                        ownership_percent=None,
                        evidence_text=_compact(f"{pending_name[1]} {line.compact}")[:800],
                        source_file=segment.source_file,
                        source_document_id=_source_document_id(segment),
                        page=segment.page,
                    )
                )
                pending_name = None

    if table_ambiguous:
        # Do not let the secondary section parser reinterpret a table after its
        # header binding proved incomplete or contradictory.
        return []

    bound_capital_values = {
        (value.amount, (value.currency or "").upper())
        for value in header_bound_capitals
    }
    if len(bound_capital_values) > 1:
        ambiguity_sink.append("li_ownership_table:conflicting_total_capital_values")
        return []
    if bound_capital_values:
        capital_amount, bound_currency = next(iter(bound_capital_values))
        capital_currency = bound_currency or None
    else:
        capital_amount = capital.amount
        capital_currency = capital.currency

    # Prefer a later explicit administration-row spelling over OCR damage in a
    # compact grid, but only for a very close company-name match in this same
    # LI document.
    if explicit_shareholder_names:
        recovered = [
            replace(
                assignment,
                name=max(
                    explicit_shareholder_names,
                    key=lambda candidate: SequenceMatcher(
                        None,
                        _transliterate(candidate),
                        _transliterate(assignment.name),
                    ).ratio(),
                ),
            )
            if max(
                SequenceMatcher(
                    None,
                    _transliterate(candidate),
                    _transliterate(assignment.name),
                ).ratio()
                for candidate in explicit_shareholder_names
            )
            >= 0.92
            else assignment
            for assignment in recovered
        ]

    # Coalesce exact duplicate rows, but fail closed for conflicting amounts.
    by_name: dict[str, ParsedOwnershipAssignment] = {}
    conflicting: set[str] = set()
    for assignment in recovered:
        key = _transliterate(assignment.name)
        current = by_name.get(key)
        if current and (
            current.amount != assignment.amount
            or current.currency != assignment.currency
            or (
                current.paid_amount is not None
                and assignment.paid_amount is not None
                and current.paid_amount != assignment.paid_amount
            )
        ):
            conflicting.add(key)
            continue
        if current is None or (current.paid_amount is None and assignment.paid_amount is not None):
            by_name[key] = assignment
    for key in conflicting:
        by_name.pop(key, None)
    reconciled = list(by_name.values())
    if not reconciled:
        return []

    if capital_amount is None:
        ambiguity_sink.append("li_ownership_table:total_capital_unavailable")
        return reconciled
    currencies = {assignment.currency for assignment in reconciled if assignment.currency}
    normalized_capital_currency = (capital_currency or "").upper()
    currency_conflict = len(currencies) > 1 or bool(
        normalized_capital_currency
        and currencies
        and {currency.upper() for currency in currencies} != {normalized_capital_currency}
    )
    if currency_conflict:
        ambiguity_sink.append("li_ownership_table:capital_currency_conflict")
        return reconciled
    if any(assignment.amount is None for assignment in reconciled):
        return reconciled
    total = sum((assignment.amount or Decimal("0")) for assignment in reconciled)
    if bound_capital_values:
        if total > capital_amount + Decimal("0.01"):
            ambiguity_sink.append("li_ownership_table:contribution_total_exceeds_capital")
            return reconciled
        # Repeating total capital in the same header-bound row supplies a
        # denominator for every listed holder even when the extract contains
        # only a subset of all shareholder rows.
        return [
            replace(
                assignment,
                ownership_percent=((assignment.amount or Decimal("0")) * Decimal("100") / capital_amount).quantize(
                    Decimal("0.000001"), rounding=ROUND_HALF_UP
                ),
            )
            for assignment in reconciled
        ]
    if abs(total - capital_amount) > Decimal("0.01"):
        ambiguity_sink.append("li_ownership_table:contribution_total_mismatch")
        return reconciled

    return [
        replace(
            assignment,
            ownership_percent=((assignment.amount or Decimal("0")) * Decimal("100") / capital_amount).quantize(
                Decimal("0.000001"), rounding=ROUND_HALF_UP
            ),
        )
        for assignment in reconciled
    ]
