"""Entity-centric deterministic helpers shared across post-processing steps.

These helpers stay outside the backend facade so merge ranking, stable ID
construction, and address-node materialization remain reusable without pulling
in HTTP orchestration concerns.
"""

from __future__ import annotations

import difflib
import re
import uuid
from datetime import date
from typing import Any

from config.runtime import PERSON_SUFFIX_TOKENS
from domain.normalization import canonicalize_name, confidence_rank, normalize_whitespace, person_name_tokens
from parsers import share_capital as share_capital_parser
from schemas import Entity


def extract_embedded_date(text: str | None) -> str | None:
    """Extract a canonical YYYY_MM_DD token from free-form dates when present."""

    if not text:
        return None
    match = re.search(r"\b(\d{2})[./-](\d{2})[./-](\d{4})\b", text)
    if match:
        day, month, year = match.groups()
        return f"{year}_{month}_{day}"
    match = re.search(r"\b(\d{4})[./-](\d{2})[./-](\d{2})\b", text)
    if match:
        year, month, day = match.groups()
        return f"{year}_{month}_{day}"
    return None


def extract_birth_date_token(text: str | None) -> str | None:
    """Return a date only when an established birth label introduces it."""

    if not text:
        return None
    match = re.search(
        r"\b(?:geb\.?|geboren(?:\s+am)?|date\s+of\s+birth|birth\s+date|"
        r"d\.?\s*o\.?\s*b\.?|born(?:\s+on)?|geburtsdatum)\s*[:.,-]?\s*"
        r"(?:(\d{2})[./-](\d{2})[./-](\d{4})|(\d{4})[./-](\d{2})[./-](\d{2}))\b",
        text,
        re.I,
    )
    if match:
        day, month, year, iso_year, iso_month, iso_day = match.groups()
        try:
            parsed = date(
                int(year or iso_year),
                int(month or iso_month),
                int(day or iso_day),
            )
        except ValueError:
            return None
        return parsed.strftime("%Y_%m_%d")
    return None


def slugify_identifier(text: str | None) -> str:
    normalized = canonicalize_name(text or "")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def person_birth_token(entity: Entity) -> str:
    """Return only a date explicitly labelled as a birth date.

    Register role rows contain many legally relevant event dates.  Treating an
    arbitrary date in a person's evidence as a date of birth can merge distinct
    people and previously leaked role-start dates into public identifiers.
    """

    return (
        extract_birth_date_token(entity.name)
        or extract_birth_date_token(entity.canonical_name)
        or extract_birth_date_token(entity.evidence_text)
        or ""
    )


def is_likely_ocr_person_name_variant(a: Entity, b: Entity) -> bool:
    if a.entity_type != "person" or b.entity_type != "person":
        return False
    a_tokens = [token for token in person_name_tokens(a.name) if token not in PERSON_SUFFIX_TOKENS]
    b_tokens = [token for token in person_name_tokens(b.name) if token not in PERSON_SUFFIX_TOKENS]
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    a_birth = person_birth_token(a)
    b_birth = person_birth_token(b)
    if a_birth != b_birth or not a_birth:
        return False
    # A shared explicit birth date is a strong local identity anchor. Permit a
    # single-character OCR/transliteration drift in the given name only when
    # the surname is exact; this covers forms such as ``ä`` versus ``a``/``ae``
    # without merging unrelated people who merely have similar names.
    first_names_match = a_tokens[0] == b_tokens[0] or (
        a_tokens[-1] == b_tokens[-1]
        and difflib.SequenceMatcher(None, a_tokens[0], b_tokens[0]).ratio() >= 0.88
        and abs(len(a_tokens[0]) - len(b_tokens[0])) <= 1
    )
    if not first_names_match:
        return False
    a_last = a_tokens[-1]
    b_last = b_tokens[-1]
    if a_last == b_last:
        return True
    similarity = difflib.SequenceMatcher(None, a_last, b_last).ratio()
    return similarity >= 0.83 and abs(len(a_last) - len(b_last)) <= 1


def entity_merge_priority(entity: Entity) -> tuple[int, int, int, int, int]:
    return (
        confidence_rank(entity.confidence),
        1 if entity.registration_number else 0,
        1 if person_birth_token(entity) else 0,
        1 if entity.address else 0,
        len(normalize_whitespace(entity.evidence_text or entity.name or "")),
    )


def _derived_address_evidence_references(
    entity: Entity,
    normalized_address: str,
) -> list[dict[str, Any]]:
    """Bind a materialized address to the source fact that supplied it."""

    address_evidence_key = canonicalize_name(normalized_address)
    matching_references: list[dict[str, Any]] = []
    for source_reference in entity.evidence_references:
        reference = source_reference.model_dump(mode="json")
        reference_evidence = normalize_whitespace(reference.get("evidence_text") or "")
        # A company may carry ownership, role, and address references at once.
        # Only evidence that actually contains this address may support the
        # materialized address node.
        if not reference_evidence or address_evidence_key not in canonicalize_name(reference_evidence):
            continue

        # A merged company can legitimately carry an address sourced from a
        # different filing than its preferred top-level name evidence. Preserve
        # the reference tuple as one atomic assertion; never fill its missing
        # page or method from an unrelated top-level source.
        same_source_context = not (
            reference.get("source_document_id")
            and entity.source_document_id
            and reference["source_document_id"] != entity.source_document_id
        ) and not (
            reference.get("source_file")
            and entity.source_file
            and reference["source_file"] != entity.source_file
        ) and bool(
            (reference.get("source_document_id") and entity.source_document_id)
            or (reference.get("source_file") and entity.source_file)
        )
        if same_source_context:
            reference["source_document_id"] = reference.get("source_document_id") or entity.source_document_id
            reference["source_file"] = reference.get("source_file") or entity.source_file
            reference["page"] = reference.get("page") or entity.page
            reference["extraction_method"] = (
                reference.get("extraction_method")
                or entity.extraction_method
                or "deterministic_derived"
            )
        else:
            reference["extraction_method"] = reference.get("extraction_method") or "deterministic_derived"
        reference["evidence_text"] = reference_evidence[:800]
        reference["provenance_type"] = reference.get("provenance_type") or "derived_address"
        matching_references.append(reference)

    top_level_contains_address = address_evidence_key in canonicalize_name(entity.evidence_text or "")
    same_context_references = [
        reference
        for reference in matching_references
        if not (
            reference.get("source_document_id")
            and entity.source_document_id
            and reference["source_document_id"] != entity.source_document_id
        )
        and not (
            reference.get("source_file")
            and entity.source_file
            and reference["source_file"] != entity.source_file
        )
    ]
    if same_context_references:
        return same_context_references
    if top_level_contains_address:
        # The selected top-level fact itself is the strongest address evidence.
        # Do not attach a foreign duplicate merely because it quotes the same
        # address string.
        return [{
            "source_document_id": entity.source_document_id,
            "source_file": entity.source_file,
            "page": entity.page,
            "evidence_text": normalized_address[:800],
            "extraction_method": entity.extraction_method or "deterministic_derived",
            "provenance_type": "derived_address",
        }]
    if matching_references:
        return matching_references
    return []


def _address_entity_source_payload(
    references: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select one complete address assertion without mixing source tuples."""

    if not references:
        return None
    reference = references[0]
    return {
        "source_document_id": reference.get("source_document_id"),
        "source_file": reference.get("source_file"),
        "page": reference.get("page"),
        "evidence_text": reference.get("evidence_text") or "",
        "extraction_method": reference.get("extraction_method") or "deterministic_derived",
    }


def ensure_address_entities(entities: list[Entity]) -> list[Entity]:
    """Materialize address entities for structured `registered_at` edges."""

    expanded = list(entities)
    existing_addresses = {
        canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type == "address"
    }
    for entity in entities:
        # ``registered_address`` is an explicit first-class schema field.  Do
        # not require an upstream extractor to duplicate it into the legacy
        # generic ``address`` field before graph materialization.
        normalized_address = normalize_whitespace(
            entity.registered_address or entity.address or ""
        )
        if not normalized_address:
            continue
        address_key = canonicalize_name(normalized_address)
        if not address_key or address_key in existing_addresses:
            continue
        address_references = _derived_address_evidence_references(entity, normalized_address)
        address_source = _address_entity_source_payload(address_references)
        if address_source is None:
            # An address without a source-bound assertion would create a public
            # node with manufactured provenance. Retain the structured company
            # field, but do not turn it into a graph entity.
            continue
        address_entity = Entity.model_validate(
            {
                "entity_id": f"synthetic-address-{uuid.uuid4()}",
                "entity_type": "address",
                "name": normalized_address,
                "canonical_name": canonicalize_name(normalized_address),
                "jurisdiction": entity.jurisdiction,
                "registration_number": None,
                "address": normalized_address,
                "source_file": address_source["source_file"],
                "source_document_id": address_source["source_document_id"],
                "page": address_source["page"],
                "evidence_text": address_source["evidence_text"],
                # The address node is derived, while its underlying observation
                # still came from the parent's parser/OCR path. Preserve that
                # method and express derivation through provenance_type.
                "extraction_method": address_source["extraction_method"],
                "evidence_references": address_references,
                "confidence": entity.confidence,
            }
        )
        expanded.append(address_entity)
        existing_addresses[address_key] = address_entity
    return expanded


GENERIC_EQUAL_CONTRIBUTION_TRACE = "matched_generic_equal_contribution_note"


def _is_bounded_generic_equal_contribution_group(
    entries: list[share_capital_parser.RawShareholderEntry],
) -> bool:
    """Allow only a fully bound homogeneous ``amount each`` fallback group.

    Generic extraction notes are weaker than document rows and normally cannot
    establish their own capital. The legacy equal-contribution case is safe only
    when one bounded note applies the same currency-bound amount to every
    distinct shareholder in one source scope. OCR grids and mixed fallback
    candidates never satisfy this contract.
    """

    if len(entries) < 2:
        return False
    names = [canonicalize_name(entry.name) for entry in entries]
    if any(not name for name in names) or len(set(names)) != len(names):
        return False
    if any(entry.source_kind != "llm_evidence_fallback" for entry in entries):
        return False
    if any(entry.decision_trace != (GENERIC_EQUAL_CONTRIBUTION_TRACE,) for entry in entries):
        return False
    if any(entry.ownership_percent is not None for entry in entries):
        return False

    raw_evidence = [(entry.evidence_text or "").strip() for entry in entries]
    if any(not evidence or len(evidence) > 800 for evidence in raw_evidence):
        return False
    normalized_evidence = {normalize_whitespace(evidence).casefold() for evidence in raw_evidence}
    if len(normalized_evidence) != 1:
        return False
    evidence = raw_evidence[0]
    if not re.search(r"\b(?:each|je)\b", evidence, re.I):
        return False
    if not re.search(r"\b(?:shareholders?|gesellschafter(?:/in|innen?)?)\b", evidence, re.I):
        return False

    amounts = {entry.amount for entry in entries}
    currencies = {(entry.currency or "").upper() for entry in entries}
    if len(amounts) != 1 or next(iter(amounts)) <= 0 or len(currencies) != 1 or "" in currencies:
        return False

    # The shared note must contain exactly the economic value copied onto the
    # entries; unrelated totals or currencies make the fallback ambiguous.
    expected_money = (next(iter(amounts)), next(iter(currencies)))
    evidence_money = {
        (candidate.amount, (candidate.currency or "").upper())
        for candidate in share_capital_parser.extract_money_amount_candidates(evidence)
        if candidate.currency
    }
    if evidence_money != {expected_money}:
        return False

    source_scopes = {
        (entry.source_document_id, entry.source_file, entry.page)
        for entry in entries
    }
    source_document_id, source_file, page = (
        next(iter(source_scopes)) if len(source_scopes) == 1 else (None, None, None)
    )
    return len(source_scopes) == 1 and bool(source_document_id or source_file) and page is not None


def derive_share_capital_from_contributions(
    contributions: list[dict[str, Any]],
) -> tuple[float | None, str | None]:
    """Derive missing capital only from a strongly reconciled contribution set."""

    normalized_entries = share_capital_parser.coerce_contribution_entries(contributions)
    if len(normalized_entries) < 2:
        return None, None
    # A derived total must not make weak OCR candidates self-validating. The
    # sole fallback exception is a complete, homogeneous ``amount each`` note
    # already bound to every distinct shareholder in one document scope.
    explicit_document_rows = all(entry.source_kind == "document_explicit" for entry in normalized_entries)
    bounded_equal_note = _is_bounded_generic_equal_contribution_group(normalized_entries)
    if not explicit_document_rows and not bounded_equal_note:
        return None, None
    currencies = {entry.currency.upper() for entry in normalized_entries if entry.currency}
    if len(currencies) != 1 or any(entry.currency is None for entry in normalized_entries):
        return None, None
    total = sum((entry.amount for entry in normalized_entries), share_capital_parser.coerce_share_capital_decimal(0))
    if total is None or total <= 0:
        return None, None
    evidence = (
        "Summe der gebundenen gleich hohen Gesellschaftereinlagen"
        if bounded_equal_note
        else "Summe der expliziten Gesellschaftereinlagen"
    )
    return share_capital_parser.decimal_to_float(total), evidence
