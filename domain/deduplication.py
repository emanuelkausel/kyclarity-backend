"""Deterministic entity and relationship normalization and deduplication.

These helpers keep merge and dedupe rules close to the graph layer instead of
the HTTP orchestration module. The logic remains conservative so conflicting
facts are not silently fused.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
import logging
import re
from typing import Any

from config.jurisdictions import (
    JURISDICTIONS_CONFIG,
    normalize_austrian_registration_number,
    normalize_person_display_name,
    strip_person_titles,
)
from config.runtime import PERSON_SUFFIX_TOKENS
from domain.entity_utils import (
    entity_merge_priority,
    extract_birth_date_token,
    is_likely_ocr_person_name_variant,
    person_birth_token,
)
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    company_matching_aliases,
    company_core_name,
    confidence_rank,
    normalize_company_display_name,
    normalize_relationship_endpoint_name,
    normalize_whitespace,
    person_core_name,
    person_name_tokens,
    tokens_match_loosely,
)
from domain.relationship_patterns import partnership_role_from_evidence
from parsers import share_capital as share_capital_parser
from schemas import Entity, Relationship
from services.parser_service import (
    detect_entity_jurisdiction,
    extract_ownership_row_hints,
    extract_registration_number,
    normalize_ownership_percent,
    strip_person_birth_details,
)


EXPLICIT_SHAREHOLDER_ROLE_PROVENANCE = "explicit_shareholder_role"
_SHAREHOLDER_ROLE_PATTERN = re.compile(
    r"\b(?:shareholders?|stockholders?|gesellschafter(?:/in|in|innen)?|"
    r"anteilsinhaber(?:/in|in|innen)?|sole\s+(?:shareholder|stockholder))\b",
    re.I,
)
_OWNERSHIP_ECONOMIC_FIELDS = (
    "ownership_percent",
    "amount",
    "paid_amount",
    "currency",
    "amount_kind",
)
_ASSERTION_PROVENANCE_FIELDS = (
    "source_document_id",
    "source_file",
    "page",
    "evidence_text",
    "extraction_method",
)


def _relationship_name_is_quoted(name: str | None, evidence_text: str | None) -> bool:
    """Match one endpoint inside its bounded evidence without fuzzy borrowing."""

    normalized_name = canonicalize_name(normalize_whitespace(name or ""))
    normalized_evidence = canonicalize_name(normalize_whitespace(evidence_text or ""))
    return bool(normalized_name and normalized_name in normalized_evidence)


def _reference_payload(reference: Any) -> dict[str, Any]:
    return reference.model_dump(mode="json") if hasattr(reference, "model_dump") else dict(reference)


def _has_exact_reference(
    relationship: Relationship,
    *,
    provenance_types: set[str] | None = None,
) -> bool:
    """Require one complete reference that exactly dereferences the fact tuple."""

    relationship_payload = relationship.model_dump(mode="json")
    assertion = tuple(relationship_payload.get(field) for field in _ASSERTION_PROVENANCE_FIELDS)
    if any(value in (None, "") for value in assertion):
        return False
    return any(
        (
            provenance_types is None
            or reference.get("provenance_type") in provenance_types
        )
        and tuple(reference.get(field) for field in _ASSERTION_PROVENANCE_FIELDS) == assertion
        for reference in map(_reference_payload, relationship.evidence_references)
    )


def _has_exact_formation_deed_reference(relationship: Relationship) -> bool:
    """Recognize a complete assertion from the bounded sole-holder parser."""

    return _has_exact_reference(
        relationship,
        provenance_types={"formation_deed_sole_holder"},
    )


def _has_explicit_shareholder_role_provenance(relationship: Relationship) -> bool:
    return _has_exact_reference(
        relationship,
        provenance_types={EXPLICIT_SHAREHOLDER_ROLE_PROVENANCE},
    )


def _shareholder_role_is_explicitly_bound(relationship: Relationship) -> bool:
    """Keep a legal shareholder role only when its local assertion proves it.

    Ordinary model-labelled ``shareholder_of`` edges still canonicalize to the
    economic ``owns`` edge. A separate role edge is retained only when both
    endpoints occur in a role-bearing quote, or when a complete local-parser
    reference proves that the parser already bound the page-local clause to
    the document subject. This prevents a shareholder marker for another
    company from authenticating the requested target.
    """

    if _has_explicit_shareholder_role_provenance(relationship):
        return True
    if relationship.relationship_type != "shareholder_of":
        return False
    evidence = normalize_whitespace(relationship.evidence_text or "")
    if not evidence or not share_capital_parser.has_ownership_context(evidence):
        return False
    if not _relationship_name_is_quoted(relationship.from_entity_name, evidence):
        return False
    if _SHAREHOLDER_ROLE_PATTERN.search(evidence) and _relationship_name_is_quoted(
        relationship.to_entity_name,
        evidence,
    ):
        return _has_exact_reference(relationship)
    # The formation-deed parser may bind the target through a page-local
    # company clause instead of repeating its name in the contribution clause.
    # Ordinary ownership tables intentionally retain only the economic edge.
    return _has_exact_formation_deed_reference(relationship)


def _has_ownership_economics(relationship: Relationship) -> bool:
    return any(getattr(relationship, field) is not None for field in _OWNERSHIP_ECONOMIC_FIELDS)


def _shareholder_role_variant(relationship: Relationship) -> Relationship:
    """Project the legal role without duplicating its economic contribution."""

    payload = relationship.model_dump(mode="json")
    payload["relationship_type"] = "shareholder_of"
    payload["ownership_basis"] = "unknown"
    for field in _OWNERSHIP_ECONOMIC_FIELDS:
        payload[field] = None

    references = [_reference_payload(reference) for reference in relationship.evidence_references]
    assertion = tuple(getattr(relationship, field) for field in _ASSERTION_PROVENANCE_FIELDS)
    tagged = False
    for reference in references:
        if (
            tuple(reference.get(field) for field in _ASSERTION_PROVENANCE_FIELDS) == assertion
            and reference.get("provenance_type") in {
                "formation_deed_sole_holder",
                EXPLICIT_SHAREHOLDER_ROLE_PROVENANCE,
            }
        ):
            reference["provenance_type"] = EXPLICIT_SHAREHOLDER_ROLE_PROVENANCE
            tagged = True
    if not tagged:
        references.append(
            {
                "source_document_id": relationship.source_document_id,
                "source_file": relationship.source_file,
                "page": relationship.page,
                "evidence_text": relationship.evidence_text,
                "extraction_method": relationship.extraction_method,
                "provenance_type": EXPLICIT_SHAREHOLDER_ROLE_PROVENANCE,
            }
        )
    payload["evidence_references"] = references
    return Relationship.model_validate(payload)


def _relationship_normalization_variants(relationship: Relationship) -> list[Relationship]:
    """Return an economic edge plus a separately evidenced legal role."""

    if not _shareholder_role_is_explicitly_bound(relationship):
        return [relationship]
    role_variant = _shareholder_role_variant(relationship)
    if not _has_ownership_economics(relationship):
        return [role_variant]
    return [relationship, role_variant]


def _preserve_identity_source_case(entity: Entity) -> bool:
    """Keep machine-readable identity names in their established source case."""

    evidence = entity.evidence_text or ""
    source_file = entity.source_file or ""
    return bool(
        re.search(
            r"\b(?:passport|reisepass|personalausweis|identity\s+card|pass[-\s]?nr)\b|P<[A-Z]{3}",
            f"{source_file} {evidence}",
            re.I,
        )
    )


def normalize_entity(entity: Entity) -> Entity:
    payload = entity.model_dump()
    normalized_name = re.sub(r"\s+", " ", entity.name).strip()
    if entity.entity_type == "person":
        title_free_name = strip_person_birth_details(strip_person_titles(normalized_name))
        normalized_name = (
            title_free_name
            if _preserve_identity_source_case(entity)
            else normalize_person_display_name(title_free_name)
        ) or normalized_name
    elif entity.entity_type == "company":
        normalized_name = normalize_company_display_name(normalized_name)
    payload["name"] = normalized_name
    if entity.entity_type == "person":
        payload["canonical_name"] = canonicalize_name(
            strip_person_birth_details(strip_person_titles(entity.canonical_name or normalized_name))
        )
    else:
        payload["canonical_name"] = canonicalize_name(normalized_name)

    # Corporate register excerpts often repeat the filing number on every line.
    # Reattaching that value to people creates false identifiers and leaks
    # company metadata into personal records, so only non-person entities may
    # backfill a registration number from broad evidence text.
    if entity.entity_type == "person":
        payload["registration_number"] = payload.get("registration_number")
    else:
        payload["registration_number"] = payload.get("registration_number") or extract_registration_number(entity.evidence_text)
    payload["jurisdiction"] = detect_entity_jurisdiction(entity)
    return Entity.model_validate(payload)


def normalize_reclassified_relationship_economics(
    payload: dict[str, Any],
    *,
    original_relationship_type: str,
) -> dict[str, Any]:
    """Normalize the economic tuple when evidence changes an edge's legal role.

    A percentage, contribution, paid amount, currency, and amount kind form one
    economic assertion.  Keeping only some of them after changing ``owns`` to a
    legal role manufactures a hybrid fact and can also violate the strict
    ``Relationship`` schema.  A limited-partner liability is the sole role
    exception, and is rebuilt only from an explicit, currency-bound Haftsumme
    statement rather than relabelling a model-supplied capital contribution.
    """

    relationship_type = payload.get("relationship_type")
    if relationship_type == original_relationship_type:
        return payload
    if relationship_type in {"owns", "shareholder_of"}:
        return payload

    payload["ownership_percent"] = None
    payload["ownership_basis"] = "unknown"
    for field in ("amount", "paid_amount", "currency", "amount_kind"):
        payload[field] = None

    if relationship_type != "limited_partner_of":
        return payload

    evidence = normalize_whitespace(payload.get("evidence_text") or "")
    liability_marker = re.search(
        r"\b(?:haftsumme|haftungs(?:betrag|summe)|liability\s+(?:amount|sum))\b",
        evidence,
        re.I,
    )
    if liability_marker is None:
        return payload

    # Scope parsing to the liability marker and its short local tail.  This
    # prevents an unrelated capital value elsewhere in the evidence excerpt
    # from being reinterpreted as the partner's liability.
    liability_scope = evidence[liability_marker.start() : liability_marker.end() + 120]
    explicit_liability_candidates = {
        (candidate.amount, candidate.currency): candidate
        for candidate in share_capital_parser.extract_money_amount_candidates(liability_scope)
        if candidate.source_kind == "document_explicit"
        and "currency_bound_match" in candidate.decision_trace
        and candidate.currency is not None
    }
    # A bare register number may inherit a nearby currency in the generic
    # parser, while two distinct currency-bound amounts make the local excerpt
    # genuinely ambiguous.  Only one explicit value is safe to relabel.
    if len(explicit_liability_candidates) != 1:
        return payload
    parsed_liability = next(iter(explicit_liability_candidates.values()))
    payload["amount"] = share_capital_parser.decimal_to_float(parsed_liability.amount)
    payload["currency"] = parsed_liability.currency
    payload["amount_kind"] = "liability_amount"
    return payload


def normalize_relationship(relationship: Relationship) -> Relationship:
    """Normalize relationship payloads without inventing unsupported ownership facts."""

    payload = relationship.model_dump()
    payload["from_entity_name"] = normalize_whitespace(relationship.from_entity_name)
    payload["to_entity_name"] = normalize_whitespace(relationship.to_entity_name)
    payload["ownership_percent"] = normalize_ownership_percent(relationship.ownership_percent)
    evidence_lower = (payload.get("evidence_text") or "").lower()
    partnership_role = partnership_role_from_evidence(payload.get("evidence_text"))
    if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
        payload["relationship_type"] = partnership_role
    if relationship.relationship_type == "director_of" and re.search(
        r"geschäftsführer|geschaeftsfuehrer|\bgf\b|managing director|g[ée]rant",
        evidence_lower,
        re.I,
    ):
        payload["relationship_type"] = "managing_director_of"
    if relationship.relationship_type in {"other_role", "director_of"} and re.search(r"kommanditist|limited partner", evidence_lower, re.I):
        payload["relationship_type"] = "limited_partner_of"
    if relationship.relationship_type in {"other_role", "director_of", "controls"} and re.search(r"komplement[aä]r|general partner", evidence_lower, re.I):
        payload["relationship_type"] = "general_partner_of"
    if relationship.relationship_type == "beneficiary_of" and re.search(r"stiftung|foundation", evidence_lower, re.I):
        payload["relationship_type"] = "beneficiary_of_foundation"
    if relationship.relationship_type == "trustee_of" and re.search(r"stiftungsvorstand|foundation board|stiftungsrat|trustee", evidence_lower, re.I):
        payload["relationship_type"] = "foundation_board_member_of"
    if relationship.relationship_type == "settlor_of" and re.search(r"stifter|founder", evidence_lower, re.I):
        payload["relationship_type"] = "founder_of_foundation"
    payload = normalize_reclassified_relationship_economics(
        payload,
        original_relationship_type=relationship.relationship_type,
    )
    # Unbound ``shareholder_of`` labels remain aliases of ``owns``. A
    # source-bound role-only projection is different: it records the legal
    # shareholder capacity while the separate ``owns`` edge carries all
    # percentage/capital fields used for UBO computation.
    if payload["relationship_type"] == "shareholder_of" and not (
        _shareholder_role_is_explicitly_bound(relationship)
        and not _has_ownership_economics(relationship)
    ):
        payload["relationship_type"] = "owns"
    if payload["ownership_percent"] is not None and payload["relationship_type"] != "owns":
        payload["ownership_percent"] = None
    if payload.get("currency"):
        currency = normalize_whitespace(str(payload["currency"])).upper()
        payload["currency"] = {"€": "EUR", "$": "USD", "£": "GBP"}.get(currency, currency)
    if payload.get("amount_kind"):
        payload["amount_kind"] = normalize_whitespace(str(payload["amount_kind"])).lower()
    if payload["ownership_percent"] is not None and payload["relationship_type"] == "owns":
        evidence = payload.get("evidence_text") or ""
        if "%" not in evidence and "percent" not in evidence.lower():
            hints = extract_ownership_row_hints(evidence)
            if hints:
                payload["evidence_text"] = max(hints, key=len)
    return Relationship.model_validate(payload)


def choose_preferred_value(current: Any, candidate: Any) -> Any:
    if current in (None, "", []):
        return candidate
    if candidate in (None, "", []):
        return current
    if isinstance(current, str) and isinstance(candidate, str):
        return candidate if len(candidate) > len(current) else current
    if isinstance(current, list) and isinstance(candidate, list):
        return candidate if len(candidate) > len(current) else current
    return current


FACT_PROVENANCE_FIELDS = (
    "source_document_id",
    "source_file",
    "page",
    "extraction_method",
)


def source_contexts_share_identity(
    first: dict[str, Any] | Any,
    second: dict[str, Any] | Any,
) -> bool:
    """Return whether two partial source contexts identify the same document."""

    first_payload = first.model_dump(mode="json") if hasattr(first, "model_dump") else dict(first)
    second_payload = second.model_dump(mode="json") if hasattr(second, "model_dump") else dict(second)
    first_document_id = first_payload.get("source_document_id")
    second_document_id = second_payload.get("source_document_id")
    first_file = first_payload.get("source_file")
    second_file = second_payload.get("source_file")
    if first_document_id and second_document_id and first_document_id != second_document_id:
        return False
    if first_file and second_file and first_file != second_file:
        return False
    return bool(
        (first_document_id and second_document_id and first_document_id == second_document_id)
        or (first_file and second_file and first_file == second_file)
    )


def material_fields_can_be_combined(
    first: dict[str, Any] | Any,
    second: dict[str, Any] | Any,
) -> bool:
    """Permit complementary values only inside one proven source assertion."""

    first_payload = first.model_dump(mode="json") if hasattr(first, "model_dump") else dict(first)
    second_payload = second.model_dump(mode="json") if hasattr(second, "model_dump") else dict(second)
    first_has_identity = bool(first_payload.get("source_document_id") or first_payload.get("source_file"))
    second_has_identity = bool(second_payload.get("source_document_id") or second_payload.get("source_file"))
    if not first_has_identity and not second_has_identity:
        # Preserve compatibility for old in-memory facts that predate scoped
        # provenance. New request paths always stamp a document boundary.
        return True
    if not source_contexts_share_identity(first_payload, second_payload):
        return False

    # A shared document is not a shared assertion: two pages or two clauses in
    # the same filing may describe different percentages or capital concepts.
    # Only exact assertion-local fields may therefore complement each other.
    # The transport identifiers may be partial (ID versus filename) because
    # ``source_contexts_share_identity`` already proves their compatibility.
    for field in ("page", "evidence_text", "extraction_method"):
        first_value = first_payload.get(field)
        second_value = second_payload.get(field)
        if first_value in (None, "") or second_value in (None, ""):
            return False
        if first_value != second_value:
            return False
    return True


def align_fact_provenance(
    payload: dict[str, Any],
    primary_payload: dict[str, Any],
    fallback_payload: dict[str, Any],
    *,
    prefer_percentage_evidence: bool = False,
    preferred_assertion: dict[str, Any] | None = None,
) -> None:
    """Keep public top-level evidence and its source tuple atomic.

    Merged facts retain every source in ``evidence_references``. Their legacy
    top-level provenance can describe only one assertion, so all context fields
    must come from the same assertion as the selected evidence text. Missing
    fields remain missing instead of being borrowed from another document.
    """

    evidence_candidates = [
        candidate
        for candidate in (primary_payload, fallback_payload)
        if candidate.get("evidence_text")
    ]
    if prefer_percentage_evidence:
        percentage_candidates = [
            candidate
            for candidate in evidence_candidates
            if re.search(
                r"\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)",
                str(candidate.get("evidence_text") or ""),
                re.I,
            )
        ]
        if percentage_candidates:
            evidence_candidates = percentage_candidates

    selected_percent = normalize_ownership_percent(payload.get("ownership_percent"))

    def percentage_is_quoted(candidate: dict[str, Any]) -> bool:
        if selected_percent is None:
            return False
        quoted_values = []
        for raw_value in re.findall(
            r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*(?:%|percent\b|prozent\b)",
            str(candidate.get("evidence_text") or ""),
            re.I,
        ):
            try:
                quoted_values.append(float(raw_value.replace(",", ".")))
            except ValueError:
                continue
        return any(abs(value - selected_percent) <= 0.05 for value in quoted_values)

    def material_match_score(candidate: dict[str, Any]) -> tuple[int, int, int]:
        """Rank complete source assertions by agreement with selected values."""

        exact_matches = 0
        contradictions = 0
        quoted_matches = 0
        if selected_percent is not None:
            candidate_percent = normalize_ownership_percent(candidate.get("ownership_percent"))
            if candidate_percent is not None:
                if abs(candidate_percent - selected_percent) <= 0.05:
                    exact_matches += 1
                    quoted_matches += int(percentage_is_quoted(candidate))
                else:
                    contradictions += 1
        selected_status = normalize_whitespace(str(payload.get("status") or "")).casefold()
        candidate_status = normalize_whitespace(str(candidate.get("status") or "")).casefold()
        if selected_status and candidate_status:
            if candidate_status == selected_status:
                exact_matches += 1
            else:
                contradictions += 1
        for field in (
            "registration_number",
            "address",
            "registered_seat",
            "registered_address",
            "amount",
            "paid_amount",
            "currency",
            "amount_kind",
        ):
            selected_value = payload.get(field)
            candidate_value = candidate.get(field)
            if selected_value in (None, "") or candidate_value in (None, ""):
                continue
            if str(candidate_value).casefold() == str(selected_value).casefold():
                exact_matches += 1
            else:
                contradictions += 1
        return (-contradictions, exact_matches, quoted_matches)

    evidence_source = (
        preferred_assertion
        if preferred_assertion and preferred_assertion.get("evidence_text")
        else
        max(
            evidence_candidates,
            key=lambda candidate: (
                material_match_score(candidate),
                candidate.get("page") is not None,
                candidate.get("source_document_id") is not None,
                candidate.get("source_file") is not None,
                candidate.get("extraction_method") is not None,
                len(str(candidate.get("evidence_text") or "")),
            ),
        )
        if evidence_candidates
        else primary_payload
    )
    payload["evidence_text"] = evidence_source.get("evidence_text") or ""
    for field in FACT_PROVENANCE_FIELDS:
        payload[field] = evidence_source.get(field)


def _selected_entity_assertion(
    payload: dict[str, Any],
    primary_payload: dict[str, Any],
    fallback_payload: dict[str, Any],
) -> dict[str, Any]:
    """Choose the assertion that supplied the most material selected field."""

    selected = primary_payload
    # Status and addresses alter legal/lifecycle interpretation and therefore
    # outrank display metadata when selecting the compatibility provenance
    # tuple. Each comparison is against complete original assertions.
    for field in (
        "registration_number",
        "registered_seat",
        "address",
        "registered_address",
        "status",
    ):
        selected_value = payload.get(field)
        if selected_value in (None, ""):
            continue
        primary_matches = primary_payload.get(field) == selected_value
        fallback_matches = fallback_payload.get(field) == selected_value
        if fallback_matches and not primary_matches:
            selected = fallback_payload
        elif primary_matches and not fallback_matches:
            selected = primary_payload
    return selected


STATUS_PRECEDENCE = {
    "bankruptcy": 0,
    "restructuring_without_self_administration": 1,
    "dissolved": 2,
}


def _merge_company_status(payload: dict[str, Any], fallback_payload: dict[str, Any]) -> None:
    """Union lifecycle evidence and resolve the summary status explicitly."""

    current_status = payload.get("status")
    fallback_status = fallback_payload.get("status")
    current_details = payload.get("status_details") or {}
    fallback_details = fallback_payload.get("status_details") or {}
    if hasattr(current_details, "model_dump"):
        current_details = current_details.model_dump(mode="json")
    if hasattr(fallback_details, "model_dump"):
        fallback_details = fallback_details.model_dump(mode="json")
    if not isinstance(current_details, dict):
        current_details = {}
    if not isinstance(fallback_details, dict):
        fallback_details = {}

    events: list[dict[str, Any]] = []
    seen_events: set[tuple[Any, ...]] = set()
    for raw_event in [
        *(current_details.get("events") or []),
        *(fallback_details.get("events") or []),
    ]:
        event = raw_event.model_dump(mode="json") if hasattr(raw_event, "model_dump") else raw_event
        if not isinstance(event, dict):
            continue
        key = (
            event.get("status_type"),
            event.get("status"),
            event.get("event_date"),
            event.get("source_document_id"),
            event.get("page"),
            event.get("evidence_text"),
        )
        if key in seen_events:
            continue
        seen_events.add(key)
        events.append(event)

    observed_statuses = {
        status
        for status in (
            current_status,
            fallback_status,
            *(current_details.get("observed_statuses") or []),
            *(fallback_details.get("observed_statuses") or []),
            *(event.get("status") for event in events),
        )
        if isinstance(status, str) and status
    }
    if observed_statuses:
        payload["status"] = min(
            observed_statuses,
            key=lambda status: (STATUS_PRECEDENCE.get(status, 100), status),
        )

    has_unexplained_conflict = bool(
        current_status
        and fallback_status
        and current_status != fallback_status
        and not events
    )
    status_conflict = bool(
        current_details.get("status_conflict")
        or fallback_details.get("status_conflict")
        or has_unexplained_conflict
    )
    if events or observed_statuses and (current_details or fallback_details or status_conflict):
        payload["status_details"] = {
            "events": events,
            "observed_statuses": sorted(observed_statuses),
            "status_conflict": status_conflict,
            "status_resolution": (
                "unresolved_conflict"
                if status_conflict
                else "explicit_precedence"
                if len(observed_statuses) > 1
                else "single_explicit_status"
            ),
        }


def entity_similarity(a: Entity, b: Entity) -> float:
    if a.entity_type != b.entity_type:
        return 0.0
    if a.entity_type == "person":
        return difflib.SequenceMatcher(None, person_core_name(a.name), person_core_name(b.name)).ratio()
    return difflib.SequenceMatcher(None, company_core_name(a.name), company_core_name(b.name)).ratio()


def _explicit_person_birth_token(entity: Entity) -> str:
    """Return only a date explicitly introduced as a birth fact."""

    for value in (entity.name, entity.canonical_name, entity.evidence_text):
        if token := extract_birth_date_token(value):
            return token
        explicit_match = re.search(
            r"\b(?:date\s+of\s+birth|birth\s+date|d\.?\s*o\.?\s*b\.?|born(?:\s+on)?|"
            r"geburtsdatum)\s*[:.,-]?\s*"
            r"(?:(\d{2})[./-](\d{2})[./-](\d{4})|(\d{4})[./-](\d{2})[./-](\d{2}))\b",
            value or "",
            re.I,
        )
        if explicit_match:
            day, month, year, iso_year, iso_month, iso_day = explicit_match.groups()
            return (
                f"{year}_{month}_{day}"
                if year is not None
                else f"{iso_year}_{iso_month}_{iso_day}"
            )
    return ""


def _normalized_registration_identity(value: str | None) -> str:
    """Compare formatting variants without repairing identifier characters."""

    return re.sub(r"[^a-z0-9]", "", normalize_whitespace(value or "").casefold())


def _validated_registration_identity(entity: Entity) -> str:
    """Return a register identity only when a configured format accepts it."""

    raw_value = normalize_whitespace(entity.registration_number or "")
    if not raw_value:
        return ""
    jurisdiction = normalize_whitespace(entity.jurisdiction or "").casefold()
    profiles = [
        profile
        for profile in JURISDICTIONS_CONFIG.values()
        if not jurisdiction or jurisdiction in {profile.code.casefold(), profile.name.casefold()}
    ]
    for profile in profiles:
        if profile.code == "AT":
            canonical = normalize_austrian_registration_number(raw_value)
            if canonical is None:
                continue
        elif any(re.fullmatch(pattern, raw_value, re.I) for pattern in profile.registration_patterns):
            canonical = raw_value
        else:
            continue
        compact = _normalized_registration_identity(canonical)
        return f"{profile.code.casefold()}:{compact}" if compact else ""
    return ""


def _facts_are_cross_document(a: Entity, b: Entity) -> bool:
    """Recognize a real document boundary without penalizing legacy facts."""

    if a.source_document_id and b.source_document_id:
        return a.source_document_id != b.source_document_id
    if a.source_file and b.source_file:
        return a.source_file != b.source_file
    return False


def _persons_share_strong_identity_anchor(a: Entity, b: Entity) -> bool:
    """Allow dossier-level person joins only with a shared explicit anchor."""

    a_birth = _explicit_person_birth_token(a)
    b_birth = _explicit_person_birth_token(b)
    if a_birth and b_birth and a_birth == b_birth:
        return True
    a_identifier = _normalized_registration_identity(a.registration_number)
    b_identifier = _normalized_registration_identity(b.registration_number)
    return bool(a_identifier and b_identifier and a_identifier == b_identifier)


def person_names_conflict(a: Entity, b: Entity) -> bool:
    a_explicit_birth = _explicit_person_birth_token(a)
    b_explicit_birth = _explicit_person_birth_token(b)
    if a_explicit_birth and b_explicit_birth and a_explicit_birth != b_explicit_birth:
        return True
    a_birth = person_birth_token(a)
    b_birth = person_birth_token(b)
    a_tokens = person_name_tokens(strip_person_birth_details(a.name))
    b_tokens = person_name_tokens(strip_person_birth_details(b.name))
    if not a_tokens or not b_tokens:
        return True
    if is_likely_ocr_person_name_variant(a, b):
        return False
    if (a_tokens[-1] in PERSON_SUFFIX_TOKENS) != (b_tokens[-1] in PERSON_SUFFIX_TOKENS):
        return True
    a_base = [token for token in a_tokens if token not in PERSON_SUFFIX_TOKENS]
    b_base = [token for token in b_tokens if token not in PERSON_SUFFIX_TOKENS]
    if not a_base or not b_base:
        return True
    if a_base[0] != b_base[0]:
        return True
    if a_base[-1] == b_base[-1]:
        return False

    # Register excerpts often omit the birth date in one line but include it in
    # another. When the same first name recurs with a near-identical surname
    # and at least one birth token is present, treat that as likely OCR drift
    # instead of a hard conflict.
    if (a_birth or b_birth) and tokens_match_loosely(a_base[-1], b_base[-1], min_ratio=0.83):
        return False
    if a_base[-1] != b_base[-1]:
        return True
    return True


def company_names_conflict(a: Entity, b: Entity) -> bool:
    a_core = company_core_name(a.name)
    b_core = company_core_name(b.name)
    if not a_core or not b_core:
        return True
    return not bool(set(a_core.split()) & set(b_core.split()))


def metadata_blocks_entity_dedupe(a: Entity, b: Entity) -> bool:
    a_registration = _normalized_registration_identity(a.registration_number)
    b_registration = _normalized_registration_identity(b.registration_number)
    if a_registration and b_registration and a_registration != b_registration:
        return True
    for field in ("registered_seat", "registered_address"):
        first_value = normalize_whitespace(getattr(a, field, None) or "").casefold()
        second_value = normalize_whitespace(getattr(b, field, None) or "").casefold()
        if first_value and second_value and first_value != second_value:
            # No filing date precedence exists at this layer. Keeping both
            # assertions separate is safer than silently manufacturing one
            # hybrid company record from conflicting register locations.
            return True
    if a.entity_type == "person":
        a_birth = _explicit_person_birth_token(a)
        b_birth = _explicit_person_birth_token(b)
        if a_birth and b_birth and a_birth != b_birth:
            return True
        if a.jurisdiction and b.jurisdiction and a.jurisdiction != b.jurisdiction:
            return True
        if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
            return True
    if a.jurisdiction and b.jurisdiction and a.jurisdiction != b.jurisdiction and entity_similarity(a, b) < 0.98:
        return True
    if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
        return entity_similarity(a, b) < 0.98
    return False


def should_deduplicate_entity_pair(a: Entity, b: Entity) -> bool:
    if a.entity_type != b.entity_type or metadata_blocks_entity_dedupe(a, b):
        return False
    if (
        a.entity_type == "person"
        and _facts_are_cross_document(a, b)
        and not _persons_share_strong_identity_anchor(a, b)
    ):
        # Names are not identifiers. Two filings can legitimately describe
        # different people with the same name, so a document boundary survives
        # unless both assertions carry the same strong identity anchor.
        return False
    a_registration_identity = _validated_registration_identity(a)
    b_registration_identity = _validated_registration_identity(b)
    if (
        a.entity_type == "company"
        and a_registration_identity
        and a_registration_identity == b_registration_identity
    ):
        # A complete register identity is stronger than a legal-name conflict
        # and is the only automatic basis for cross-name rename consolidation.
        return True
    if a.canonical_name == b.canonical_name:
        return True
    if a.entity_type == "person":
        a_tokens = [token for token in person_name_tokens(strip_person_birth_details(a.name)) if token not in PERSON_SUFFIX_TOKENS]
        b_tokens = [token for token in person_name_tokens(strip_person_birth_details(b.name)) if token not in PERSON_SUFFIX_TOKENS]
        a_birth = person_birth_token(a)
        b_birth = person_birth_token(b)
        if person_names_conflict(a, b):
            return False
        same_first_name = bool(a_tokens and b_tokens and a_tokens[0] == b_tokens[0])
        loose_last_name_match = bool(
            a_tokens and b_tokens and tokens_match_loosely(a_tokens[-1], b_tokens[-1], min_ratio=0.83)
        )
        birth_compatible = not (a_birth and b_birth and a_birth != b_birth)
        return (
            person_core_name(a.name) == person_core_name(b.name)
            or is_likely_ocr_person_name_variant(a, b)
            or (same_first_name and loose_last_name_match and birth_compatible and (a_birth or b_birth or (a.address and b.address)))
            or entity_similarity(a, b) >= 0.97
            or (
                a.address
                and b.address
                and normalize_whitespace(a.address).lower() == normalize_whitespace(b.address).lower()
                and entity_similarity(a, b) >= 0.95
            )
        )
    if company_names_conflict(a, b):
        return False
    if company_matching_aliases(a.name) & company_matching_aliases(b.name):
        return True
    return (
        company_core_name(a.name) == company_core_name(b.name)
        or entity_similarity(a, b) >= 0.97
        or (
            _normalized_registration_identity(a.registration_number)
            and _normalized_registration_identity(a.registration_number)
            == _normalized_registration_identity(b.registration_number)
        )
    )


def deduplicate_entities_with_notes(entities: list[Entity]) -> tuple[list[Entity], list[str]]:
    """Expose near-miss entity collisions instead of hiding them behind forced merges."""

    deduped = deduplicate_entities(entities)
    normalized = [normalize_entity(entity) for entity in entities]
    notes: list[str] = []
    for index, current in enumerate(normalized):
        for candidate in normalized[index + 1 :]:
            if current.entity_type != candidate.entity_type:
                continue
            if should_deduplicate_entity_pair(current, candidate):
                continue
            similarity = entity_similarity(current, candidate)
            if similarity < 0.94:
                continue
            notes.append(
                f"Ambiguous similar {current.entity_type} entities kept separate: {current.name} / {candidate.name}"
            )
    return deduped, sorted(set(notes))


def merge_semantic_entity_pair(current: Entity, candidate: Entity) -> Entity:
    current_priority = entity_merge_priority(current)
    candidate_priority = entity_merge_priority(candidate)
    if candidate_priority != current_priority:
        chosen = candidate if candidate_priority > current_priority else current
    else:
        chosen = min(
            (current, candidate),
            key=lambda entity: (
                canonicalize_name(entity.name),
                _normalized_registration_identity(entity.registration_number),
                entity.source_document_id or "",
                entity.entity_id,
            ),
        )
    fallback = current if chosen is candidate else candidate
    if not chosen.registration_number and fallback.registration_number:
        chosen, fallback = fallback, chosen
    chosen_payload = chosen.model_dump(mode="json")
    payload = dict(chosen_payload)
    fallback_payload = fallback.model_dump(mode="json")
    for field in (
        "registration_number",
        "jurisdiction",
        "address",
        "registered_seat",
        "registered_address",
    ):
        payload[field] = choose_preferred_value(payload.get(field), fallback_payload.get(field))
    _merge_company_status(payload, fallback_payload)
    _merge_fact_evidence_references(payload, fallback_payload)
    align_fact_provenance(
        payload,
        chosen_payload,
        fallback_payload,
        preferred_assertion=_selected_entity_assertion(
            payload,
            chosen_payload,
            fallback_payload,
        ),
    )
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    payload["canonical_name"] = choose_preferred_value(payload.get("canonical_name"), fallback.canonical_name)
    if chosen.entity_type == "person" and not person_names_conflict(chosen, fallback):
        chosen_birth = person_birth_token(chosen)
        fallback_birth = person_birth_token(fallback)
        if fallback_birth and not chosen_birth:
            preferred_person = chosen
        elif chosen_birth and not fallback_birth:
            preferred_person = fallback
        else:
            preferred_person = min(
                (chosen, fallback),
                key=lambda entity: (
                    len(normalize_whitespace(strip_person_birth_details(entity.name))),
                    len(normalize_whitespace(entity.name)),
                    -sum(not character.isascii() for character in entity.name),
                ),
            )
        title_free_name = normalize_whitespace(strip_person_birth_details(preferred_person.name))
        preferred_name = (
            title_free_name
            if _preserve_identity_source_case(preferred_person)
            else normalize_person_display_name(title_free_name)
        ) or preferred_person.name
        payload["name"] = preferred_name
        payload["canonical_name"] = canonicalize_name(
            strip_person_birth_details(strip_person_titles(preferred_name))
        )
    return Entity.model_validate(payload)


def _merge_entity_bucket(
    entities: list[Entity],
    merge_pair: Callable[[Entity, Entity], Entity],
) -> list[Entity]:
    """Merge compatible facts while preserving ambiguous company identities."""

    registration_identities = {
        identity
        for entity in entities
        if entity.entity_type == "company"
        if (identity := _validated_registration_identity(entity))
    }
    ambiguous_company_name = len(registration_identities) > 1
    merged: list[Entity] = []
    for entity in entities:
        for index, current in enumerate(merged):
            if ambiguous_company_name and entity.entity_type == current.entity_type == "company":
                current_identity = _validated_registration_identity(current)
                entity_identity = _validated_registration_identity(entity)
                if not current_identity or current_identity != entity_identity:
                    # A name-only assertion cannot be assigned deterministically
                    # when the same name denotes multiple registered companies.
                    continue
            if should_deduplicate_entity_pair(current, entity):
                merged[index] = merge_pair(current, entity)
                break
        else:
            merged.append(entity)
    return merged


def _consolidate_registered_company_entities(
    entities: list[Entity],
    merge_pair: Callable[[Entity, Entity], Entity],
) -> list[Entity]:
    """Join legal-name variants only through an identical valid register ID."""

    consolidated: list[Entity] = []
    positions_by_registration: dict[str, list[int]] = {}
    for entity in entities:
        registration_identity = (
            _validated_registration_identity(entity)
            if entity.entity_type == "company"
            else ""
        )
        for position in positions_by_registration.get(registration_identity, []):
            current = consolidated[position]
            if should_deduplicate_entity_pair(current, entity):
                consolidated[position] = merge_pair(current, entity)
                break
        else:
            position = len(consolidated)
            consolidated.append(entity)
            if registration_identity:
                positions_by_registration.setdefault(registration_identity, []).append(position)
    return consolidated


def base_entity_key(entity: Entity) -> tuple[str, str]:
    if entity.entity_type == "person":
        tokens = [
            token
            for token in person_name_tokens(strip_person_birth_details(entity.name))
            if token not in PERSON_SUFFIX_TOKENS
        ]
        if len(tokens) >= 2:
            # Bucket on a bounded given-name prefix so a single OCR vowel
            # expansion (for example an omitted umlaut) reaches the stricter
            # pairwise person-name comparator instead of remaining isolated.
            key = f"{tokens[0][:6]} {tokens[-1][:3]}"
        else:
            key = person_core_name(entity.name)
    else:
        key = company_core_name(entity.name)
    return entity.entity_type, key[:12]


def deduplicate_entities(entities: list[Entity]) -> list[Entity]:
    """Apply conservative semantic deduplication before exact merging."""

    buckets: dict[tuple[str, str], list[Entity]] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        buckets.setdefault(base_entity_key(normalized), []).append(normalized)

    deduped: list[Entity] = []
    for bucket in buckets.values():
        deduped.extend(_merge_entity_bucket(bucket, merge_semantic_entity_pair))
    deduped = _consolidate_registered_company_entities(
        deduped,
        merge_semantic_entity_pair,
    )

    log_event(
        logging.INFO,
        f"Entity semantic dedupe reduced {len(entities)} to {len(deduped)}",
        step="entity_dedupe",
        status="ok",
    )
    return deduped


def should_deduplicate_relationship_pair(a: Relationship, b: Relationship) -> bool:
    if a.relationship_type != b.relationship_type:
        return False
    if (
        a.ownership_percent is not None
        and b.ownership_percent is not None
        and a.ownership_percent != b.ownership_percent
    ):
        return False
    if a.ownership_basis != b.ownership_basis and "unknown" not in {a.ownership_basis, b.ownership_basis}:
        return False
    if _relationship_economic_metadata_conflicts(a, b):
        return False
    # Once document-scoped provenance is available, never erase the boundary
    # between two different documents merely because their endpoint names are
    # similar. Legacy relationships without IDs remain backwards-compatible.
    a_document_id = getattr(a, "source_document_id", None)
    b_document_id = getattr(b, "source_document_id", None)
    if a_document_id and b_document_id and a_document_id != b_document_id:
        return False
    from_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.from_entity_name), normalize_relationship_endpoint_name(b.from_entity_name)
    ).ratio()
    to_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.to_entity_name), normalize_relationship_endpoint_name(b.to_entity_name)
    ).ratio()
    return from_similarity >= 0.95 and to_similarity >= 0.95


def _comparable_decimal(value: Any) -> Decimal | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _relationship_economic_metadata_conflicts(a: Relationship, b: Relationship) -> bool:
    """Reject silent merges of two materially different economic assertions."""

    for field in ("amount", "paid_amount"):
        a_value = _comparable_decimal(getattr(a, field, None))
        b_value = _comparable_decimal(getattr(b, field, None))
        if a_value is not None and b_value is not None and a_value != b_value:
            return True
    for field in ("currency", "amount_kind"):
        a_value = normalize_whitespace(str(getattr(a, field, None) or "")).lower()
        b_value = normalize_whitespace(str(getattr(b, field, None) or "")).lower()
        if a_value and b_value and a_value != b_value:
            return True
    return False


def _merge_fact_evidence_references(payload: dict[str, Any], fallback_payload: dict[str, Any]) -> None:
    """Union explicit and primary fact provenance without losing a source."""

    if "evidence_references" not in payload:
        return
    merged: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    references = [
        *(payload.get("evidence_references") or []),
        *(fallback_payload.get("evidence_references") or []),
    ]
    for fact_payload in (payload, fallback_payload):
        if fact_payload.get("evidence_text"):
            references.append(
                {
                    "source_document_id": fact_payload.get("source_document_id"),
                    "source_file": fact_payload.get("source_file"),
                    "page": fact_payload.get("page"),
                    "evidence_text": fact_payload.get("evidence_text"),
                    "extraction_method": fact_payload.get("extraction_method"),
                    "provenance_type": "source",
                }
            )
    for reference in references:
        if hasattr(reference, "model_dump"):
            reference = reference.model_dump(mode="json")
        if not isinstance(reference, dict):
            continue
        reference = dict(reference)
        for fact_context in (payload, fallback_payload):
            if not source_contexts_share_identity(reference, fact_context):
                continue
            # A matching filename can safely restore a request-local document
            # ID (and vice versa). Page and method stay assertion-specific and
            # are never borrowed merely because the document is the same.
            for field in ("source_document_id", "source_file"):
                if reference.get(field) is None and fact_context.get(field) is not None:
                    reference[field] = fact_context[field]
        marker = (
            reference.get("source_document_id"),
            reference.get("source_file"),
            reference.get("page"),
            reference.get("evidence_text"),
            reference.get("extraction_method"),
            reference.get("provenance_type"),
        )
        if marker in seen:
            continue
        seen.add(marker)
        merged.append(reference)
    payload["evidence_references"] = merged


def _merge_ownership_basis(payload: dict[str, Any], fallback_payload: dict[str, Any]) -> None:
    """Prefer a supported direct/indirect basis over the legacy unknown value."""

    current = payload.get("ownership_basis")
    fallback = fallback_payload.get("ownership_basis")
    if current in (None, "unknown") and fallback not in (None, "unknown"):
        payload["ownership_basis"] = fallback


def relationship_assertion_sort_key(relationship: Relationship) -> tuple[Any, ...]:
    """Rank equally supported assertions without depending on input order."""

    evidence = normalize_whitespace(relationship.evidence_text or "")
    complete_context_fields = sum(
        value not in (None, "")
        for value in (
            relationship.source_document_id,
            relationship.source_file,
            relationship.page,
            relationship.extraction_method,
        )
    )
    return (
        -complete_context_fields,
        -len(evidence),
        evidence.casefold(),
        (relationship.source_file or "").casefold(),
        relationship.page or 0,
        (relationship.extraction_method or "").casefold(),
        relationship.source_document_id or "",
        relationship.relationship_id,
    )


def merge_semantic_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        if confidence_rank(candidate.confidence) != confidence_rank(current.confidence):
            chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        else:
            chosen = min((current, candidate), key=relationship_assertion_sort_key)
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    fallback_payload = fallback.model_dump()
    combine_material_fields = material_fields_can_be_combined(payload, fallback_payload)
    for field in (
        "ownership_percent",
        "amount",
        "paid_amount",
        "currency",
        "amount_kind",
    ):
        if field in payload and combine_material_fields:
            payload[field] = choose_preferred_value(payload.get(field), fallback_payload.get(field))
    _merge_fact_evidence_references(payload, fallback_payload)
    if combine_material_fields:
        _merge_ownership_basis(payload, fallback_payload)
    align_fact_provenance(
        payload,
        chosen.model_dump(mode="json"),
        fallback_payload,
        prefer_percentage_evidence=payload.get("ownership_percent") is not None,
    )
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    payload["from_entity_name"] = choose_preferred_value(payload.get("from_entity_name"), fallback.from_entity_name)
    payload["to_entity_name"] = choose_preferred_value(payload.get("to_entity_name"), fallback.to_entity_name)
    return Relationship.model_validate(payload)


def relationship_similarity_key(relationship: Relationship) -> tuple[str, str, str]:
    return (
        normalize_relationship_endpoint_name(relationship.from_entity_name)[:14],
        normalize_relationship_endpoint_name(relationship.to_entity_name)[:14],
        relationship.relationship_type,
    )


def deduplicate_relationships(relationships: list[Relationship]) -> list[Relationship]:
    """Collapse semantically duplicate edges while preserving the best evidence."""

    buckets: dict[tuple[str, str, str], list[Relationship]] = {}
    for relationship in relationships:
        for variant in _relationship_normalization_variants(relationship):
            normalized = normalize_relationship(variant)
            buckets.setdefault(relationship_similarity_key(normalized), []).append(normalized)

    deduped: list[Relationship] = []
    for bucket in buckets.values():
        bucket_deduped: list[Relationship] = []
        for relationship in bucket:
            for index, current in enumerate(bucket_deduped):
                if should_deduplicate_relationship_pair(current, relationship):
                    bucket_deduped[index] = merge_semantic_relationship_pair(current, relationship)
                    break
            else:
                bucket_deduped.append(relationship)
        deduped.extend(bucket_deduped)

    log_event(
        logging.INFO,
        f"Relationship semantic dedupe reduced {len(relationships)} to {len(deduped)}",
        step="relationship_dedupe",
        status="ok",
    )
    return deduped


def merge_entity_pair(current: Entity, candidate: Entity) -> Entity:
    current_priority = entity_merge_priority(current)
    candidate_priority = entity_merge_priority(candidate)
    if candidate_priority != current_priority:
        chosen = candidate if candidate_priority > current_priority else current
    else:
        chosen = min(
            (current, candidate),
            key=lambda entity: (
                canonicalize_name(entity.name),
                _normalized_registration_identity(entity.registration_number),
                entity.source_document_id or "",
                entity.entity_id,
            ),
        )
    fallback = current if chosen is candidate else candidate
    chosen_payload = chosen.model_dump(mode="json")
    payload = dict(chosen_payload)
    fallback_payload = fallback.model_dump(mode="json")
    for field in (
        "jurisdiction",
        "registration_number",
        "address",
        "registered_seat",
        "registered_address",
    ):
        payload[field] = choose_preferred_value(payload.get(field), fallback_payload.get(field))
    _merge_company_status(payload, fallback_payload)
    _merge_fact_evidence_references(payload, fallback_payload)
    align_fact_provenance(
        payload,
        chosen_payload,
        fallback_payload,
        preferred_assertion=_selected_entity_assertion(
            payload,
            chosen_payload,
            fallback_payload,
        ),
    )
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    return Entity.model_validate(payload)


def merge_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        if confidence_rank(candidate.confidence) != confidence_rank(current.confidence):
            chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        else:
            chosen = min((current, candidate), key=relationship_assertion_sort_key)
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    fallback_payload = fallback.model_dump()
    combine_material_fields = material_fields_can_be_combined(payload, fallback_payload)
    for field in (
        "ownership_percent",
        "amount",
        "paid_amount",
        "currency",
        "amount_kind",
    ):
        if field in payload and combine_material_fields:
            payload[field] = choose_preferred_value(payload.get(field), fallback_payload.get(field))
    _merge_fact_evidence_references(payload, fallback_payload)
    if combine_material_fields:
        _merge_ownership_basis(payload, fallback_payload)
    align_fact_provenance(
        payload,
        chosen.model_dump(mode="json"),
        fallback_payload,
        prefer_percentage_evidence=payload.get("ownership_percent") is not None,
    )
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    return Relationship.model_validate(payload)


def merge_entities(entities: list[Entity]) -> list[Entity]:
    buckets: dict[tuple[str, str], list[Entity]] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        key = (
            normalized.canonical_name,
            normalized.entity_type,
        )
        buckets.setdefault(key, []).append(normalized)
    flattened = [
        entity
        for bucket in buckets.values()
        for entity in _merge_entity_bucket(bucket, merge_entity_pair)
    ]
    flattened = _consolidate_registered_company_entities(flattened, merge_entity_pair)
    log_event(logging.INFO, f"Merged {len(flattened)} entities", step="merge_entities", status="ok")
    return flattened


def merge_relationships(relationships: list[Relationship]) -> list[Relationship]:
    merged: dict[tuple[str, str, str], list[Relationship]] = {}
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        key = (
            canonicalize_name(normalized.from_entity_name),
            canonicalize_name(normalized.to_entity_name),
            normalized.relationship_type,
        )
        candidates = merged.setdefault(key, [])
        for index, current in enumerate(candidates):
            if should_deduplicate_relationship_pair(current, normalized):
                candidates[index] = merge_relationship_pair(current, normalized)
                break
        else:
            candidates.append(normalized)
    flattened = [relationship for candidates in merged.values() for relationship in candidates]
    log_event(logging.INFO, f"Merged {len(flattened)} relationships", step="merge_relationships", status="ok")
    return flattened
