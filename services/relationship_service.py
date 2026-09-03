"""Deterministic ownership and relationship graph normalization helpers.

This module keeps relationship filtering, endpoint repair, ownership
normalization, and consistency validation together so the backend entrypoint
does not need to hold graph-maintenance details inline.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections import defaultdict
from typing import Any

from config.jurisdictions import strip_person_titles
from domain.deduplication import (
    align_fact_provenance,
    choose_preferred_value,
    deduplicate_relationships,
    material_fields_can_be_combined,
    normalize_relationship,
    normalize_reclassified_relationship_economics,
    relationship_assertion_sort_key,
    source_contexts_share_identity,
)
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    confidence_rank,
    normalize_relationship_endpoint_name,
    normalize_whitespace,
    transliterate_text,
)
from domain.relationship_patterns import (
    PARTNERSHIP_GENERAL_PARTNER_PATTERN,
    PARTNERSHIP_LIMITED_PARTNER_PATTERN,
    partnership_role_from_evidence,
)
from domain.reference_resolution import (
    build_entity_alias_index,
    resolve_entity_reference,
    resolve_entity_reference_detailed,
)
from domain.target_resolution import resolve_company_entity, resolve_shareholder_target_entity, resolve_target_entity
from parsers import share_capital as share_capital_parser
from schemas import Entity, Relationship
from services.parser_service import (
    extract_ownership_row_hints,
    has_register_ownership_markers,
    looks_like_shareholder_name_line,
    normalize_ownership_percent,
    strip_person_birth_details,
    strip_registry_enumerator,
)


SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN = re.compile(
    r"\b(?:gmbh\s*&\s*co\s*kg|kommanditgesellschaft|offene\s+gesellschaft|"
    r"offene\s+handelsgesellschaft|kg|og|ohg|limited\s+partnership)\b",
    re.I,
)
REGISTER_LEGAL_FORM_STOP_PATTERN = re.compile(
    r"^(?:sitz(?:\s+in)?|geschaeftsanschrift|geschäftsanschrift|geschaeftszweig|geschäftszweig|"
    r"kapital|stichtag|geschaeftsfuehrer|geschäftsführer|gesellschafter|firma)\b",
    re.I,
)
PARTNERSHIP_SECTION_STOP_PATTERN = re.compile(
    r"^(?:firma|rechtsform|sitz(?:\s+in)?|geschaeftsanschrift|geschaeftszweig|kapital|"
    r"geschaeftsfuehrer(?:/in)?|masseverwalter(?:/in)?|insolvenzverwalter(?:/in)?|"
    r"revisionsstelle|vertretungsbefugnis|prokurist(?:/in)?|aufsichtsrat|personen|"
    r"vollzugsuebersicht|information\s+der|business\s+register|stichtag|zweck)\b",
    re.I,
)
PARTNERSHIP_GENERAL_SECTION_PATTERN = re.compile(
    r"\b(?:komplement(?:aer|[aä])r?(?:/in|in)?|general\s+partner|"
    r"unbeschr(?:aenkt|[aä]nkt)\s+haftende(?:/r)?\s+gesellschafter(?:/in|in)?)\b",
    re.I,
)

CORPORATE_ENDPOINT_TYPES = ("company", "foundation", "trust")
ACTOR_ENDPOINT_TYPES = ("person", "company", "foundation", "trust")
ADDRESS_RELATIONSHIP_TYPES = {"registered_at", "registered_address", "registered_seat"}
INSOLVENCY_AND_AUTHORIZATION_RELATIONSHIP_TYPES = {
    "insolvency_administrator_of",
    "deputy_insolvency_administrator_of",
    "authorized_representative_of",
}
# These Phase-2 facts have legally meaningful endpoint roles. If an endpoint
# already resolves to an entity of another type, keeping the edge would assert
# a different fact rather than merely leave endpoint resolution incomplete.
STRICT_ENDPOINT_RELATIONSHIP_TYPES = {
    *ADDRESS_RELATIONSHIP_TYPES,
    *INSOLVENCY_AND_AUTHORIZATION_RELATIONSHIP_TYPES,
    "auditor_of",
}

EVIDENCE_CONTEXT_FIELDS = (
    "source_document_id",
    "source_file",
    "page",
    "extraction_method",
)


def _complete_evidence_reference(
    reference: dict[str, Any] | Any,
    *fact_contexts: dict[str, Any] | Any,
    default_extraction_method: str | None = None,
    default_provenance_type: str | None = None,
) -> dict[str, Any]:
    """Fill a derived reference only from a compatible source-fact context.

    Parser fallbacks can preserve a filename and page while losing the
    request-local document ID. A matching relationship or entity still owns
    that trusted transport context. Conflicting document/file identities are
    never crossed, so multi-document facts remain source-local.
    """

    payload = reference.model_dump(mode="json") if hasattr(reference, "model_dump") else dict(reference)
    compatible_contexts: list[dict[str, Any]] = []
    for raw_context in fact_contexts:
        context = (
            raw_context.model_dump(mode="json")
            if hasattr(raw_context, "model_dump")
            else dict(raw_context)
        )
        payload_has_identity = bool(payload.get("source_document_id") or payload.get("source_file"))
        if payload_has_identity and not source_contexts_share_identity(payload, context):
            continue
        if not payload_has_identity:
            continue
        compatible_contexts.append(context)

    # Only the missing half of an already anchored transport identity may be
    # completed. Inspect every compatible context because an earlier partial
    # fact may not carry it; conflicting candidates remain unresolved.
    for field in ("source_document_id", "source_file"):
        if payload.get(field) is not None:
            continue
        candidates = {
            context.get(field)
            for context in compatible_contexts
            if context.get(field) is not None
        }
        if len(candidates) == 1:
            payload[field] = candidates.pop()

    evidence_text = payload.get("evidence_text")
    payload["evidence_text"] = evidence_text[:800] if evidence_text else None
    if not payload.get("extraction_method") and default_extraction_method:
        payload["extraction_method"] = default_extraction_method
    if not payload.get("provenance_type") and default_provenance_type:
        payload["provenance_type"] = default_provenance_type
    return payload


def _explicit_register_legal_form_values(text: str | None) -> list[str]:
    """Return only values bounded by an explicit RECHTSFORM heading."""

    lines = [normalize_whitespace(line) for line in (text or "").splitlines() if normalize_whitespace(line)]
    values: list[str] = []
    for index, line in enumerate(lines):
        stripped = strip_registry_enumerator(line)
        match = re.match(r"^rechtsform(?:\s*[:|]\s*)?(?P<tail>.*)$", stripped, re.I)
        if not match:
            continue
        tail = normalize_whitespace(match.group("tail"))
        if tail:
            values.append(tail)
        for candidate in lines[index + 1 : index + 3]:
            candidate = strip_registry_enumerator(candidate)
            if REGISTER_LEGAL_FORM_STOP_PATTERN.match(candidate):
                break
            if candidate:
                values.append(candidate)
                break

    compact = normalize_whitespace(text or "")
    if not values and compact:
        flattened = re.search(
            r"\brechtsform\b\s*(?P<form>.{1,100}?)(?=\b(?:sitz|geschaeftsanschrift|geschäftsanschrift|"
            r"geschaeftszweig|geschäftszweig|kapital|stichtag|geschaeftsfuehrer|geschäftsführer|gesellschafter)\b|$)",
            compact,
            re.I,
        )
        if flattened:
            value = strip_registry_enumerator(flattened.group("form"))
            if value:
                values.append(value)
    return values


def _supports_partnership_roles(target_entity: Entity | None, target_name: str, evidence_text: str | None) -> bool:
    if target_entity and target_entity.entity_type == "company":
        target_context = " ".join(part for part in [target_entity.name, target_entity.canonical_name] if part)
        legal_form_values = _explicit_register_legal_form_values(target_entity.evidence_text)
    else:
        target_context = target_name
        legal_form_values = []
    combined = transliterate_text(normalize_whitespace(target_context))
    return bool(SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN.search(combined)) or any(
        SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN.search(transliterate_text(value)) for value in legal_form_values
    )


def _is_plausible_partnership_role_source(source_entity: Entity | None, source_name: str, evidence_text: str | None) -> bool:
    if source_entity is not None and source_entity.entity_type in {"person", "company"}:
        return True
    if not share_capital_parser.is_valid_shareholder_candidate(source_name, evidence_text):
        return False
    compact = normalize_whitespace(source_name)
    if len(compact) > 120:
        return False
    if re.search(r"\b\d{2,}[%/|]\b", compact):
        return False
    return True


def filter_irrelevant_relationships(relationships: list[Relationship], entities: list[Entity]) -> list[Relationship]:
    """Remove noisy or low-value edges before percentage derivation and UBO reasoning."""

    entity_lookup = {entity.name: entity for entity in entities}
    filtered: list[Relationship] = []
    for relationship in relationships:
        target_entity = entity_lookup.get(relationship.to_entity_name)
        source_entity = entity_lookup.get(relationship.from_entity_name)
        evidence = (relationship.evidence_text or "").lower()
        if relationship.relationship_type == "mentioned_in":
            continue
        if target_entity and target_entity.entity_type == "government_body":
            continue
        if source_entity and source_entity.entity_type == "government_body":
            continue
        if relationship.relationship_type == "shareholder_of":
            if not share_capital_parser.is_valid_shareholder_candidate(relationship.from_entity_name, relationship.evidence_text):
                continue
            if relationship.ownership_percent is None and not share_capital_parser.has_ownership_context(relationship.evidence_text):
                continue
        payload = relationship.model_dump()
        partnership_role = partnership_role_from_evidence(relationship.evidence_text)
        if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
            payload["relationship_type"] = partnership_role
            payload["ownership_percent"] = None
        if relationship.relationship_type == "director_of" and re.search(r"geschäftsführer|geschaeftsfuehrer|managing director|g[ée]rant", evidence, re.I):
            payload["relationship_type"] = "managing_director_of"
        if relationship.relationship_type in {"director_of", "other_role"} and re.search(r"kommanditist|limited partner", evidence, re.I):
            payload["relationship_type"] = "limited_partner_of"
        if relationship.relationship_type in {"director_of", "other_role", "controls"} and re.search(r"komplement[aä]r|general partner", evidence, re.I):
            payload["relationship_type"] = "general_partner_of"
        if relationship.relationship_type == "director_of" and re.search(r"stiftungsvorstand|foundation board", evidence, re.I):
            payload["relationship_type"] = "foundation_board_member_of"
        if relationship.relationship_type == "director_of" and re.search(r"aufsichtsrat|supervisory board", evidence, re.I):
            payload["relationship_type"] = "supervisory_board_member_of"
        if relationship.relationship_type in {"beneficiary_of", "other_role"} and re.search(r"begünstig|beneficiar", evidence, re.I):
            payload["relationship_type"] = "beneficiary_of_foundation"
        if relationship.relationship_type in {"settlor_of", "other_role"} and re.search(r"stifter|founder", evidence, re.I):
            payload["relationship_type"] = "founder_of_foundation"
        if re.search(r"\bverschmelz", evidence, re.I):
            payload["relationship_type"] = "merged_with"
        if re.search(r"\buebertragende gesellschaft\b|\bübertragende gesellschaft\b", evidence, re.I):
            payload["relationship_type"] = "absorbed_entity_of"
        payload = normalize_reclassified_relationship_economics(
            payload,
            original_relationship_type=relationship.relationship_type,
        )
        normalized_type = payload["relationship_type"]
        if normalized_type in {"general_partner_of", "limited_partner_of"}:
            if not _supports_partnership_roles(target_entity, relationship.to_entity_name, relationship.evidence_text):
                continue
            if not _is_plausible_partnership_role_source(source_entity, relationship.from_entity_name, relationship.evidence_text):
                continue
        filtered.append(Relationship.model_validate(payload))
    return filtered


def contribution_lookup_key(name: str | None) -> str:
    return canonicalize_name(strip_person_birth_details(strip_person_titles(name or "")))


def contribution_source_scope(value: dict[str, Any] | Any) -> tuple[str, str] | None:
    """Return the strongest available request-local source boundary."""

    payload = value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
    if payload.get("source_document_id"):
        return ("document", str(payload["source_document_id"]))
    if payload.get("source_file"):
        return ("file", str(payload["source_file"]))
    return None


def compute_share_percentages(
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    *,
    capital_currency: str | None = None,
) -> dict[str, float]:
    decisions = share_capital_parser.compute_share_percentage_decisions(
        share_capital,
        contributions,
        capital_currency=capital_currency,
    )
    percentages: dict[str, float] = {}
    for contribution in contributions:
        key = contribution_lookup_key(contribution.get("name"))
        raw_key = canonicalize_name(contribution.get("name") or "")
        decision = decisions.get(raw_key)
        if key and decision is not None:
            percentages[key] = share_capital_parser.decimal_to_float(decision.percent)
    return percentages


def target_structure_kind(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list,
) -> str:
    """Classify the document subject so ownership derivation respects legal form."""

    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    if target is None:
        return "capital_company"

    # The target's own name is strong subject-level evidence. Do not scan the
    # whole document here: merger histories routinely mention unrelated KGs.
    target_identity = transliterate_text(normalize_whitespace(f"{target.name} {target.canonical_name}"))
    if SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN.search(target_identity):
        return "partnership"

    target_document_id = getattr(target, "source_document_id", None)
    matching_segments = [
        segment
        for segment in segments
        if (
            target_document_id
            and getattr(segment, "source_document_id", None) == target_document_id
        )
        or (
            not target_document_id
            and (not target.source_file or getattr(segment, "source_file", None) == target.source_file)
        )
    ]
    relevant_segments = matching_segments or list(segments)
    legal_form_values: list[str] = []
    for segment in relevant_segments:
        legal_form_values.extend(_explicit_register_legal_form_values(getattr(segment, "text", "")))
    if legal_form_values:
        return (
            "partnership"
            if any(
                SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN.search(transliterate_text(value))
                for value in legal_form_values
            )
            else "capital_company"
        )

    target_legal_form_values = _explicit_register_legal_form_values(target.evidence_text)
    return (
        "partnership"
        if any(
            SUBJECT_PARTNERSHIP_LEGAL_FORM_PATTERN.search(transliterate_text(value))
            for value in target_legal_form_values
        )
        else "capital_company"
    )


def _extract_registry_role_name(line: str) -> str | None:
    compact = normalize_whitespace(line)
    if not compact:
        return None
    match = re.match(r"^(?:\d+\s+)?([A-Z])\s+(.+)$", compact)
    candidate = normalize_whitespace(match.group(2)) if match else compact
    candidate = strip_registry_enumerator(candidate, allow_alpha_marker=False)
    candidate = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*[\d.,' ]+\b.*$", "", candidate, flags=re.I).strip(" ,;:-")
    if not candidate:
        return None
    if re.match(r"^(vertritt|eingetragen|antrag|seite|geschaeftsfall|geschäftsfall)\b", candidate, re.I):
        return None
    if candidate.startswith(".") or re.fullmatch(r"[.\-_\s]+", candidate):
        return None
    if "..." in candidate or re.search(r"\.{3,}", compact):
        return None
    if re.fullmatch(r"\d+(?:[.,]\d+)?", candidate):
        return None
    if re.search(r"\b(?:eur|usd|chf|gbp)\b", compact, re.I) and not looks_like_shareholder_name_line(candidate):
        return None
    return candidate


def _segments_for_target(target: Entity, segments: list) -> list:
    """Keep register-role recovery within the document that owns the subject."""

    target_document_id = getattr(target, "source_document_id", None)
    if target_document_id:
        scoped = [
            segment
            for segment in segments
            if getattr(segment, "source_document_id", None) == target_document_id
        ]
        if scoped:
            return scoped
    if target.source_file:
        scoped = [segment for segment in segments if getattr(segment, "source_file", None) == target.source_file]
        if scoped:
            return scoped
    return list(segments)


def extract_partnership_role_details(
    segments: list,
    entities: list[Entity],
    relationships: list[Relationship],
) -> list[dict[str, Any]]:
    """Recover partner roles and explicit Haftsumme values with row provenance."""

    if target_structure_kind(entities, relationships, segments) != "partnership":
        return []
    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    if target is None or target.entity_type != "company":
        return []

    alias_index = build_entity_alias_index(entities)
    recovered: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for segment in _segments_for_target(target, segments):
        header_role: str | None = None
        liability_heading = False
        pending_name: str | None = None
        pending_raw_name = ""
        pending_lines: list[str] = []

        def flush_role_block() -> None:
            nonlocal pending_name, pending_raw_name, pending_lines
            if not header_role or not pending_name:
                pending_name = None
                pending_raw_name = ""
                pending_lines = []
                return

            matched_entity = resolve_entity_reference(
                pending_name,
                alias_index=alias_index,
                preferred_types=("person", "company"),
            )
            source_name = matched_entity.name if matched_entity is not None else pending_name
            evidence_text = "\n".join(pending_lines)[:800]
            amount = None
            currency = None
            amount_kind = None
            if header_role == "limited_partner_of" and (
                liability_heading or re.search(r"\bhaftsumme\b", evidence_text, re.I)
            ):
                parsed_amount = share_capital_parser.parse_contribution_line_amount(evidence_text)
                # A currency-bound terminal value distinguishes a Haftsumme
                # from dates, row numbers, and other register metadata.
                if parsed_amount is not None and parsed_amount.currency is not None:
                    amount = share_capital_parser.decimal_to_float(parsed_amount.amount)
                    currency = parsed_amount.currency
                    amount_kind = "liability_amount"

            structured_row = bool(re.match(r"^(?:\d{1,2}\s+)?[A-Z]\s+", pending_raw_name))
            confidence = "high" if structured_row or amount is not None else "medium"
            key = (canonicalize_name(source_name), canonicalize_name(target.name), header_role)
            if key not in seen:
                recovered.append(
                    {
                        "name": source_name,
                        "target_name": target.name,
                        "relationship_type": header_role,
                        "amount": amount,
                        "currency": currency,
                        "amount_kind": amount_kind,
                        "source_file": getattr(segment, "source_file", None),
                        "source_document_id": getattr(segment, "source_document_id", None),
                        "page": getattr(segment, "page", None),
                        "evidence_text": evidence_text,
                        "extraction_method": getattr(segment, "extraction_method", None) or "deterministic_parser",
                        "confidence": confidence,
                    }
                )
                seen.add(key)
            pending_name = None
            pending_raw_name = ""
            pending_lines = []

        for raw_line in getattr(segment, "text", "").splitlines():
            compact = normalize_whitespace(raw_line)
            transliterated = transliterate_text(compact)
            if not compact:
                continue
            if (
                PARTNERSHIP_GENERAL_SECTION_PATTERN.search(compact)
                or PARTNERSHIP_GENERAL_SECTION_PATTERN.search(transliterated)
                or PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(compact)
                or PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(transliterated)
            ):
                flush_role_block()
                header_role = "general_partner_of"
                liability_heading = False
                continue
            if PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(compact) or PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(
                transliterated
            ):
                flush_role_block()
                header_role = "limited_partner_of"
                liability_heading = bool(re.search(r"\bhaftsumme\b", compact, re.I))
                continue
            if PARTNERSHIP_SECTION_STOP_PATTERN.match(transliterated):
                flush_role_block()
                header_role = None
                liability_heading = False
                continue
            if header_role is None:
                continue

            extracted_name = _extract_registry_role_name(compact)
            if extracted_name:
                flush_role_block()
                pending_name = extracted_name
                pending_raw_name = compact
                pending_lines = [compact]
                continue
            if pending_name and (
                re.search(r"\b(?:eur|usd|chf|gbp|pln|czk|huf)\b|[€$£]", compact, re.I)
                or re.search(r"\bvertritt\b", compact, re.I)
            ):
                pending_lines.append(compact)
        flush_role_block()

    return recovered


def extract_partnership_role_relationships(
    segments: list,
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Build KG/OG role edges without turning liability into ownership."""

    details = extract_partnership_role_details(segments, entities, relationships)
    recovered = [
        Relationship.model_validate(
            {
                "relationship_id": f"rel-{uuid.uuid4()}",
                "from_entity_name": detail["name"],
                "to_entity_name": detail["target_name"],
                "relationship_type": detail["relationship_type"],
                "ownership_percent": None,
                "ownership_basis": "unknown",
                "amount": detail["amount"],
                "currency": detail["currency"],
                "amount_kind": detail["amount_kind"],
                "source_file": detail["source_file"],
                "source_document_id": detail["source_document_id"],
                "page": detail["page"],
                "evidence_text": detail["evidence_text"],
                "extraction_method": detail["extraction_method"],
                "evidence_references": [
                    {
                        "source_document_id": detail["source_document_id"],
                        "source_file": detail["source_file"],
                        "page": detail["page"],
                        "evidence_text": detail["evidence_text"],
                        "extraction_method": detail["extraction_method"],
                        "provenance_type": "register_role_section",
                    }
                ],
                "confidence": detail["confidence"],
            }
        )
        for detail in details
    ]
    notes = []
    if recovered:
        notes.append(
            "Partnership register roles were extracted as partner relationships. "
            "Liability amounts were not converted into ownership percentages; explicit Haftsumme values were retained as structured relationship amounts."
        )
    return recovered, notes


def apply_share_capital_relationship_updates(
    relationships: list[Relationship],
    entities: list[Entity],
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    *,
    structure_kind: str = "capital_company",
    capital_currency: str | None = None,
    share_capital_by_scope: dict[tuple[str, str], tuple[float, str | None]] | None = None,
    capital_reference: dict[str, Any] | None = None,
    capital_reference_by_scope: dict[tuple[str, str], dict[str, Any]] | None = None,
    require_capital_provenance: bool = False,
) -> list[Relationship]:
    """Reconcile parsed capital contributions with extracted ownership relationships."""

    if structure_kind == "partnership":
        return relationships
    if (share_capital is None or share_capital <= 0) and not share_capital_by_scope:
        return relationships

    company = resolve_shareholder_target_entity(entities, relationships)
    if not company:
        return relationships

    contributions_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    contributions_by_scope: dict[tuple[str, str] | None, list[dict[str, Any]]] = defaultdict(list)
    for contribution in contributions:
        contributions_by_name[contribution_lookup_key(contribution.get("name"))].append(contribution)
        contributions_by_scope[contribution_source_scope(contribution)].append(contribution)

    percentage_by_scope: dict[tuple[str, str] | None, dict[str, float]] = {}
    for scope, scoped_contributions in contributions_by_scope.items():
        scoped_capital = share_capital
        scoped_currency = capital_currency
        if share_capital_by_scope and scope in share_capital_by_scope:
            scoped_capital, scoped_currency = share_capital_by_scope[scope]
        elif len(contributions_by_scope) > 1:
            # A dossier-level capital value belongs to one source assertion.
            # Never reuse it across multiple documents when its scope is not
            # known; explicit percentages on relationships remain available.
            percentage_by_scope[scope] = {}
            continue
        percentage_by_scope[scope] = compute_share_percentages(
            scoped_capital,
            scoped_contributions,
            capital_currency=scoped_currency,
        )

    def matching_contribution(relationship: Relationship) -> dict[str, Any] | None:
        candidates = contributions_by_name.get(contribution_lookup_key(relationship.from_entity_name), [])
        scoped = [
            contribution
            for contribution in candidates
            if source_contexts_share_identity(relationship, contribution)
        ]
        if len(scoped) == 1:
            return scoped[0]
        if len(scoped) > 1:
            economic_values = {
                (
                    contribution.get("amount"),
                    contribution.get("paid_amount"),
                    contribution.get("currency"),
                    contribution.get("ownership_percent"),
                )
                for contribution in scoped
            }
            return scoped[0] if len(economic_values) == 1 else None
        # Unscoped legacy facts may consume a contribution only when the name
        # has one unambiguous candidate in the complete request.
        if contribution_source_scope(relationship) is None and len(candidates) == 1:
            return candidates[0]
        return None

    def denominator_reference_for(
        relationship: Relationship | dict[str, Any],
        contribution: dict[str, Any],
    ) -> dict[str, Any] | None:
        scope = contribution_source_scope(contribution) or contribution_source_scope(relationship)
        reference = (capital_reference_by_scope or {}).get(scope) or capital_reference
        if not reference:
            return None
        if not source_contexts_share_identity(reference, contribution):
            return None
        completed = _complete_evidence_reference(
            reference,
            contribution,
            relationship,
            default_extraction_method="deterministic_parser",
            default_provenance_type="share_capital_denominator",
        )
        completed["provenance_type"] = "share_capital_denominator"
        required_fields = (
            "source_document_id",
            "source_file",
            "page",
            "evidence_text",
            "extraction_method",
        )
        return completed if all(completed.get(field) is not None for field in required_fields) else None

    def append_evidence_reference(payload: dict[str, Any], reference: dict[str, Any]) -> None:
        references = list(payload.get("evidence_references") or [])
        reference_key = tuple(reference.get(field) for field in (*EVIDENCE_CONTEXT_FIELDS, "evidence_text", "provenance_type"))
        existing_keys = {
            tuple(
                (item.model_dump(mode="json") if hasattr(item, "model_dump") else item).get(field)
                for field in (*EVIDENCE_CONTEXT_FIELDS, "evidence_text", "provenance_type")
            )
            for item in references
            if isinstance(item, dict) or hasattr(item, "model_dump")
        }
        if reference_key not in existing_keys:
            references.append(reference)
        payload["evidence_references"] = references
    updated: list[Relationship] = []
    seen_keys: set[tuple[str, str, tuple[str, str] | None]] = set()

    def attach_contribution_metadata(
        payload: dict[str, Any],
        contribution: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Add capital facts and return the contribution's source assertion.

        Economic values may complement an existing ownership assertion, but
        its legacy top-level source tuple must never be filled field-by-field
        from the contribution. The caller selects one complete assertion for
        that tuple after deciding which evidence text represents the edge.
        """

        field_mapping = {
            "amount": contribution.get("amount"),
            "paid_amount": contribution.get("paid_amount"),
            "currency": contribution.get("currency"),
            "amount_kind": "subscribed_capital" if contribution.get("amount") is not None else None,
        }
        for field, value in field_mapping.items():
            if payload.get(field) is None and value is not None:
                payload[field] = value

        evidence_text = contribution.get("evidence_text")
        if not evidence_text:
            return None
        reference = _complete_evidence_reference(
            {
                "source_document_id": contribution.get("source_document_id"),
                "source_file": contribution.get("source_file"),
                "page": contribution.get("page"),
                "evidence_text": evidence_text[:800],
                "extraction_method": contribution.get("extraction_method"),
                "provenance_type": "share_capital_section",
            },
            contribution,
            payload,
            company,
            default_extraction_method="deterministic_parser",
            default_provenance_type="share_capital_section",
        )
        references = list(payload.get("evidence_references") or [])
        reference_key = tuple(reference.get(field) for field in reference)
        existing_keys = {
            tuple(
                (item.model_dump(mode="json") if hasattr(item, "model_dump") else item).get(field)
                for field in reference
            )
            for item in references
            if isinstance(item, dict) or hasattr(item, "model_dump")
        }
        if reference_key not in existing_keys:
            references.append(reference)
        payload["evidence_references"] = references
        return reference

    for relationship in relationships:
        payload = relationship.model_dump()
        evidence = payload.get("evidence_text") or ""
        explicit_percent = normalize_ownership_percent(payload.get("ownership_percent"))
        parsed_percent = (
            explicit_percent
            if explicit_percent is not None
            else normalize_ownership_percent(evidence)
        )
        if payload["relationship_type"] in {"owns", "shareholder_of"}:
            contribution = matching_contribution(relationship)
            if contribution:
                original_assertion = dict(payload)
                contribution_assertion = attach_contribution_metadata(payload, contribution)
                selected_assertion = original_assertion
                if contribution_assertion is not None and source_contexts_share_identity(
                    original_assertion,
                    contribution_assertion,
                ):
                    # Completing a missing transport field is safe only after
                    # an existing document ID or filename proves both facts
                    # belong to the same source.
                    selected_assertion = _complete_evidence_reference(
                        original_assertion,
                        contribution_assertion,
                    )
                derived = percentage_by_scope.get(contribution_source_scope(contribution), {}).get(
                    contribution_lookup_key(payload["from_entity_name"])
                )
                if derived is not None and parsed_percent is None:
                    denominator_reference = denominator_reference_for(relationship, contribution)
                    if require_capital_provenance and denominator_reference is None:
                        derived = None
                    elif denominator_reference is not None:
                        append_evidence_reference(payload, denominator_reference)
                if derived is not None and parsed_percent is None:
                    payload["to_entity_name"] = company.name
                    payload["ownership_percent"] = derived
                    payload["relationship_type"] = "owns"
                    payload["ownership_basis"] = "direct"
                    contribution_evidence = (
                        contribution_assertion.get("evidence_text")
                        if contribution_assertion is not None
                        else None
                    )
                    payload["evidence_text"] = choose_preferred_value(evidence, contribution_evidence)
                    if contribution_assertion is not None and (
                        not evidence
                        or len(str(contribution_evidence or "")) > len(str(evidence))
                    ):
                        selected_assertion = contribution_assertion
                elif parsed_percent is not None:
                    payload["ownership_percent"] = parsed_percent
                    payload["relationship_type"] = "owns"
                    payload["ownership_basis"] = "direct"
                # The public compatibility fields can describe only one
                # assertion. Other documents remain in evidence_references.
                align_fact_provenance(payload, selected_assertion, selected_assertion)
                payload["evidence_references"] = [
                    _complete_evidence_reference(reference, selected_assertion)
                    if source_contexts_share_identity(reference, selected_assertion)
                    else reference
                    for reference in payload.get("evidence_references") or []
                ]
            elif parsed_percent is not None:
                payload["ownership_percent"] = parsed_percent
                payload["relationship_type"] = "owns"
            seen_keys.add(
                (
                    canonicalize_name(payload["from_entity_name"]),
                    canonicalize_name(payload["to_entity_name"]),
                    contribution_source_scope(payload),
                )
            )
        updated.append(Relationship.model_validate(payload))

    for contribution in contributions:
        if not share_capital_parser.is_valid_shareholder_candidate(contribution.get("name"), contribution.get("evidence_text")):
            log_event(
                logging.INFO,
                "Rejected one shareholder candidate due to low-confidence contribution evidence",
                step="shareholder_parse",
                status="filtered",
            )
            continue
        contribution_key = (
            canonicalize_name(contribution["name"]),
            canonicalize_name(company.name),
            contribution_source_scope(contribution),
        )
        if contribution_key in seen_keys:
            continue
        derived = percentage_by_scope.get(contribution_source_scope(contribution), {}).get(
            contribution_lookup_key(contribution["name"])
        )
        if derived is None:
            continue
        denominator_reference = denominator_reference_for(contribution, contribution)
        if require_capital_provenance and denominator_reference is None:
            continue
        source_kind = contribution.get("source_kind")
        payload = {
            "relationship_id": f"rel-{uuid.uuid4()}",
            "from_entity_name": contribution["name"],
            "to_entity_name": company.name,
            "relationship_type": "owns",
            "ownership_percent": derived,
            "ownership_basis": "direct",
            "source_document_id": contribution.get("source_document_id"),
            "source_file": contribution.get("source_file"),
            "page": contribution.get("page"),
            "evidence_text": contribution.get("evidence_text") or contribution["name"],
            "extraction_method": contribution.get("extraction_method") or "deterministic_parser",
            "confidence": "high" if source_kind == "document_explicit" else "medium",
        }
        attach_contribution_metadata(payload, contribution)
        if denominator_reference is not None:
            append_evidence_reference(payload, denominator_reference)
        updated.append(Relationship.model_validate(payload))
    return updated


def relationship_endpoint_type_preferences(relationship_type: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the deterministic entity types allowed at each endpoint."""

    if relationship_type in ADDRESS_RELATIONSHIP_TYPES:
        return CORPORATE_ENDPOINT_TYPES, ("address",)
    if relationship_type in {
        "owns",
        "shareholder_of",
        "general_partner_of",
        "limited_partner_of",
        "controls",
        "manages",
        "managing_director_of",
        "director_of",
        "foundation_board_member_of",
        "founder_of_foundation",
        "beneficiary_of_foundation",
        "supervisory_board_member_of",
        "beneficiary_of",
        "trustee_of",
        "settlor_of",
    }:
        return ACTOR_ENDPOINT_TYPES, CORPORATE_ENDPOINT_TYPES
    if relationship_type in INSOLVENCY_AND_AUTHORIZATION_RELATIONSHIP_TYPES:
        return ("person", "company"), CORPORATE_ENDPOINT_TYPES
    if relationship_type == "auditor_of":
        # Register auditors can be natural persons or audit companies.
        return ("company", "person"), CORPORATE_ENDPOINT_TYPES
    if relationship_type == "mentioned_in":
        return ACTOR_ENDPOINT_TYPES, ("document",)
    if relationship_type in {"merged_with", "absorbed_entity_of"}:
        return CORPORATE_ENDPOINT_TYPES, CORPORATE_ENDPOINT_TYPES
    return (
        ("person", "company", "foundation", "trust", "government_body", "document", "address"),
        ("company", "foundation", "trust", "person", "government_body", "document", "address"),
    )


def _resolved_endpoint_type_violation(
    endpoint_name: str,
    *,
    alias_index: dict[str, list[Entity]],
    allowed_types: tuple[str, ...],
) -> str | None:
    """Return the conflicting resolved type while allowing missing endpoints.

    Missing endpoint entities are handled by the conservative materialization
    pass. This check only blocks an edge when the supplied endpoint already
    resolves and is demonstrably of a disallowed type.
    """

    allowed_alias_index = {
        alias: [entity for entity in candidates if entity.entity_type in allowed_types]
        for alias, candidates in alias_index.items()
    }
    allowed_entity = resolve_entity_reference(
        endpoint_name,
        alias_index=allowed_alias_index,
        preferred_types=allowed_types,
    )
    if allowed_entity is not None:
        return None
    resolved_entity = resolve_entity_reference(endpoint_name, alias_index=alias_index)
    return resolved_entity.entity_type if resolved_entity is not None else None


def relationship_repair_key(relationship: Relationship) -> str:
    return relationship.relationship_id


def repair_relationship_targets(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> tuple[list[Relationship], set[str]]:
    """Repair obviously wrong relationship endpoints without inventing new facts."""

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships)
    shareholder_target = resolve_shareholder_target_entity(entities, relationships)
    contribution_keys = {contribution_lookup_key(item.get("name")) for item in contributions}
    target_like_entity = target_entity or shareholder_target
    repaired: list[Relationship] = []
    repaired_keys: set[str] = set()

    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        payload = normalized.model_dump()
        original_state = (
            payload["from_entity_name"],
            payload["to_entity_name"],
            payload["relationship_type"],
            normalize_ownership_percent(payload.get("ownership_percent")),
        )
        source_types, target_types = relationship_endpoint_type_preferences(normalized.relationship_type)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index, preferred_types=source_types)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index, preferred_types=target_types)
        to_entity_any = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)
        if from_entity is not None and from_entity.entity_type in {"person", "company", "foundation", "trust"}:
            payload["from_entity_name"] = from_entity.name

        if (
            normalized.relationship_type in {"owns", "shareholder_of", "managing_director_of", "general_partner_of", "controls"}
            and to_entity_any is not None
            and to_entity_any.entity_type not in {"company", "foundation", "trust"}
            and target_like_entity is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        if normalized.relationship_type == "registered_at":
            if to_entity is None or to_entity.entity_type != "address":
                source_entity = from_entity or resolve_entity_reference(
                    normalized.from_entity_name,
                    alias_index=alias_index,
                    preferred_types=("company", "person", "foundation", "trust"),
                )
                if source_entity and source_entity.address:
                    address_entity = resolve_entity_reference(
                        source_entity.address,
                        alias_index=alias_index,
                        preferred_types=("address",),
                    )
                    payload["to_entity_name"] = address_entity.name if address_entity is not None else source_entity.address

        if (
            normalized.relationship_type in {"owns", "shareholder_of"}
            and target_like_entity is not None
            and contribution_lookup_key(normalized.from_entity_name) in contribution_keys
            and contribution_lookup_key(normalized.to_entity_name) != contribution_lookup_key(target_like_entity.name)
            and share_capital is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        percent = normalize_ownership_percent(payload.get("ownership_percent"))
        payload["ownership_percent"] = percent
        candidate = Relationship.model_validate(payload)
        if candidate.relationship_type in {"owns", "shareholder_of", "controls"}:
            if normalize_relationship_endpoint_name(candidate.from_entity_name) == normalize_relationship_endpoint_name(candidate.to_entity_name):
                continue
        candidate_state = (
            candidate.from_entity_name,
            candidate.to_entity_name,
            candidate.relationship_type,
            normalize_ownership_percent(candidate.ownership_percent),
        )
        if candidate_state != original_state:
            repaired_keys.add(relationship_repair_key(candidate))
        repaired.append(candidate)

    return deduplicate_relationships(repaired), repaired_keys


def validate_relationship_graph(
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Apply strict deterministic graph validation before final response assembly."""

    alias_index = build_entity_alias_index(entities)
    notes: list[str] = []
    validated: list[Relationship] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_pairs: defaultdict[tuple[str, str], set[float]] = defaultdict(set)
    adjacency: defaultdict[str, list[str]] = defaultdict(list)

    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        from_name = normalize_relationship_endpoint_name(normalized.from_entity_name)
        to_name = normalize_relationship_endpoint_name(normalized.to_entity_name)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index)

        if normalized.relationship_type in STRICT_ENDPOINT_RELATIONSHIP_TYPES:
            source_types, target_types = relationship_endpoint_type_preferences(normalized.relationship_type)
            invalid_source_type = _resolved_endpoint_type_violation(
                normalized.from_entity_name,
                alias_index=alias_index,
                allowed_types=source_types,
            )
            invalid_target_type = _resolved_endpoint_type_violation(
                normalized.to_entity_name,
                alias_index=alias_index,
                allowed_types=target_types,
            )
            if invalid_source_type is not None:
                notes.append(
                    f"Suppressed {normalized.relationship_type} edge: source endpoint resolved as disallowed type {invalid_source_type}."
                )
                continue
            if invalid_target_type is not None:
                if normalized.relationship_type in ADDRESS_RELATIONSHIP_TYPES:
                    notes.append(
                        f"Suppressed invalid {normalized.relationship_type} edge that did not resolve to an address "
                        f"(resolved as {invalid_target_type})."
                    )
                else:
                    notes.append(
                        f"Suppressed {normalized.relationship_type} edge: target endpoint resolved as disallowed type {invalid_target_type}."
                    )
                continue

        if normalized.relationship_type in {"owns", "shareholder_of"}:
            if from_name == to_name:
                notes.append(f"Suppressed self-referential ownership edge on {normalized.to_entity_name}.")
                continue
            if to_entity is not None and to_entity.entity_type in {"address", "document", "government_body"}:
                notes.append(
                    f"Suppressed invalid ownership edge to non-ownable target: {normalized.from_entity_name} -> {normalized.to_entity_name}."
                )
                continue
            percent = normalize_ownership_percent(normalized.ownership_percent)
            if raw_percent_input is not None and percent is None:
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({raw_percent_input})."
                )
                continue
            if percent is not None and not (0 <= percent <= 100):
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({percent})."
                )
                continue
            if normalized.relationship_type == "owns" and percent is not None:
                ownership_totals[to_name] += percent
                ownership_pairs[(from_name, to_name)].add(round(percent, 4))
                if from_entity is not None and from_entity.entity_type in {"company", "foundation", "trust"}:
                    adjacency[from_name].append(to_name)

        validated.append(normalized)

    for (from_name, to_name), percentages in ownership_pairs.items():
        meaningful = {value for value in percentages if value is not None}
        if len(meaningful) > 1:
            notes.append(
                f"duplicate owner-target conflict: {from_name} -> {to_name} has conflicting ownership percentages {sorted(meaningful)}."
            )

    for target_name, total in ownership_totals.items():
        if total > 100.5:
            notes.append(f"target total > 100 on {target_name}: ownership percentages sum to {round(total, 4)}.")

    visited: set[str] = set()
    active: set[str] = set()

    def walk(node: str, path: list[str]) -> None:
        visited.add(node)
        active.add(node)
        for nxt in adjacency.get(node, []):
            if nxt in active:
                notes.append(f"circular ownership loop detected: {' -> '.join(path + [nxt])}.")
                continue
            if nxt not in visited:
                walk(nxt, path + [nxt])
        active.discard(node)

    for node in list(adjacency.keys()):
        if node not in visited:
            walk(node, [node])

    return validated, sorted(set(note for note in notes if note))


def build_ownership_consistency_notes(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> list[str]:
    """Emit deterministic audit notes for materially inconsistent ownership totals."""

    target_entity = resolve_target_entity(entities, relationships)
    if target_entity is None:
        return []

    incoming = [
        relationship
        for relationship in relationships
        if relationship.relationship_type == "owns"
        and normalize_relationship_endpoint_name(relationship.to_entity_name) == normalize_relationship_endpoint_name(target_entity.name)
        and relationship.ownership_percent is not None
    ]
    if not incoming:
        return []

    total_percent = round(sum(relationship.ownership_percent or 0 for relationship in incoming), 4)
    notes: list[str] = []
    if total_percent > 100.5:
        notes.append(f"Ownership percentages on target exceed 100% ({total_percent}).")
    elif total_percent < 99.5 and share_capital is not None and len(contributions) >= 2:
        notes.append(f"Ownership percentages on target do not sum to ~100% ({total_percent}).")
    return notes


def has_explicit_percent_evidence(relationship: Relationship) -> bool:
    evidence = relationship.evidence_text or ""
    return relationship.ownership_percent is not None and bool(re.search(r"\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)", evidence, re.I))


def relationship_structural_support_score(relationship: Relationship, *, repaired: bool) -> tuple[int, int, int, int]:
    """Rank ownership edges by deterministic support strength."""

    evidence = relationship.evidence_text or ""
    return (
        1 if has_explicit_percent_evidence(relationship) else 0,
        1 if has_register_ownership_markers(evidence) or bool(extract_ownership_row_hints(evidence)) else 0,
        1 if relationship.ownership_percent is not None else 0,
        0 if repaired else 1,
    )


def relationship_conflict_penalty(notes: list[str]) -> bool:
    return any(
        marker in note.lower()
        for note in notes
        for marker in (
            "target total > 100",
            "circular ownership loop",
            "inconsistent direct vs indirect chain",
            "duplicate owner-target conflict",
        )
    )


def reweight_relationship_confidence(
    relationship: Relationship,
    *,
    explicit_percent: bool = False,
    derived_percent: bool = False,
    repaired: bool = False,
    conflicting: bool = False,
) -> Relationship:
    """Cap confidence after normalization without upgrading source evidence."""

    payload = relationship.model_dump()
    if relationship.relationship_type != "owns":
        return relationship

    confidence_order = {"low": 0, "medium": 1, "high": 2}

    def cap_confidence(maximum: str) -> None:
        current = str(payload.get("confidence") or "low")
        if confidence_order.get(current, 0) > confidence_order[maximum]:
            payload["confidence"] = maximum

    if conflicting:
        payload["confidence"] = "low"
    elif explicit_percent and repaired:
        cap_confidence("medium")
    elif derived_percent:
        cap_confidence("low" if repaired else "medium")
    elif repaired:
        cap_confidence("low")
    return Relationship.model_validate(payload)


def merge_ownership_relationship_pair(
    current: Relationship,
    candidate: Relationship,
    *,
    current_repaired: bool = False,
    candidate_repaired: bool = False,
) -> tuple[Relationship, bool]:
    """Choose one canonical ownership edge per owner/target pair."""

    current_explicit = has_explicit_percent_evidence(current)
    candidate_explicit = has_explicit_percent_evidence(candidate)
    if candidate_explicit != current_explicit:
        chosen, fallback = (candidate, current) if candidate_explicit else (current, candidate)
    elif relationship_structural_support_score(candidate, repaired=candidate_repaired) != relationship_structural_support_score(current, repaired=current_repaired):
        chosen, fallback = (
            (candidate, current)
            if relationship_structural_support_score(candidate, repaired=candidate_repaired)
            > relationship_structural_support_score(current, repaired=current_repaired)
            else (current, candidate)
        )
    elif (candidate.ownership_percent is not None) != (current.ownership_percent is not None):
        chosen, fallback = (candidate, current) if candidate.ownership_percent is not None else (current, candidate)
    elif confidence_rank(candidate.confidence) != confidence_rank(current.confidence):
        chosen, fallback = (
            (candidate, current)
            if confidence_rank(candidate.confidence) > confidence_rank(current.confidence)
            else (current, candidate)
        )
    else:
        chosen = min((current, candidate), key=relationship_assertion_sort_key)
        fallback = current if chosen is candidate else candidate

    chosen_payload = chosen.model_dump(mode="json")
    payload = dict(chosen_payload)
    chosen_source_context = {
        field: payload.get(field)
        for field in (*EVIDENCE_CONTEXT_FIELDS, "evidence_text")
    }
    fallback_percent = normalize_ownership_percent(fallback.ownership_percent)
    chosen_percent = normalize_ownership_percent(payload.get("ownership_percent"))
    fallback_payload = fallback.model_dump(mode="json")
    combine_material_fields = material_fields_can_be_combined(payload, fallback_payload)
    if chosen_percent is None and fallback_percent is not None and combine_material_fields:
        payload["ownership_percent"] = fallback_percent
    economic_values_compatible = True
    for field in ("amount", "paid_amount", "currency", "amount_kind"):
        current_value = payload.get(field)
        fallback_value = fallback_payload.get(field)
        if current_value is None and combine_material_fields:
            payload[field] = fallback_value
        elif fallback_value is not None and current_value != fallback_value:
            # Conflicting economic values are not interchangeable metadata.
            # Preserve both source assertions below, but expose no winner.
            economic_values_compatible = False
            payload[field] = None
    if (
        has_explicit_percent_evidence(chosen)
        and payload.get("confidence") == "medium"
        and fallback.confidence == "high"
        and chosen_percent is not None
        and fallback_percent is not None
        and abs(chosen_percent - fallback_percent) <= 0.5
        and economic_values_compatible
        and not current_repaired
        and not candidate_repaired
    ):
        # Keep the more precise explicit percentage while retaining the high
        # confidence of a second, numerically compatible assertion. This is not
        # a general confidence upgrade: low, repaired, missing, or conflicting
        # support remains governed by the conservative reweighting below.
        payload["confidence"] = "high"
    references_with_context = [
        *((reference, chosen_source_context) for reference in payload.get("evidence_references") or []),
        *((reference, fallback_payload) for reference in fallback_payload.get("evidence_references") or []),
    ]
    for fact_payload in (payload, fallback_payload):
        if fact_payload.get("evidence_text"):
            references_with_context.append(
                (
                    {
                        "source_document_id": fact_payload.get("source_document_id"),
                        "source_file": fact_payload.get("source_file"),
                        "page": fact_payload.get("page"),
                        "evidence_text": fact_payload.get("evidence_text")[:800],
                        "extraction_method": fact_payload.get("extraction_method"),
                        "provenance_type": "source",
                    },
                    fact_payload,
                )
            )
    merged_references: list[dict[str, Any]] = []
    seen_references: set[tuple[Any, ...]] = set()
    for reference, source_context in references_with_context:
        if not isinstance(reference, dict) and not hasattr(reference, "model_dump"):
            continue
        reference = _complete_evidence_reference(reference, source_context)
        for compatible_context in (chosen_source_context, fallback_payload):
            if source_contexts_share_identity(reference, compatible_context):
                reference = _complete_evidence_reference(reference, compatible_context)
        reference_key = (
            reference.get("source_document_id"),
            reference.get("source_file"),
            reference.get("page"),
            reference.get("evidence_text"),
            reference.get("extraction_method"),
            reference.get("provenance_type"),
        )
        if reference_key in seen_references:
            continue
        seen_references.add(reference_key)
        merged_references.append(reference)
    payload["evidence_references"] = merged_references
    align_fact_provenance(
        payload,
        chosen_payload,
        fallback_payload,
        prefer_percentage_evidence=payload.get("ownership_percent") is not None,
    )
    if combine_material_fields:
        payload["ownership_basis"] = (
            "direct"
            if payload.get("ownership_basis") == "direct" or fallback.ownership_basis == "direct"
            else choose_preferred_value(payload.get("ownership_basis"), fallback.ownership_basis)
        )
    merged_repaired = candidate_repaired if chosen is candidate else current_repaired
    merged_repaired = merged_repaired or fallback is not None and (candidate_repaired if fallback is candidate else current_repaired)
    return Relationship.model_validate(payload), merged_repaired


def validate_indirect_ownership_consistency(
    entities: list[Entity],
    relationships: list[Relationship],
) -> list[str]:
    """Add audit notes when direct edges materially disagree with indirect chains."""

    entity_by_name = {canonicalize_name(entity.name): entity for entity in entities}
    outgoing: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        outgoing[source_key].append(relationship)

    notes: set[str] = set()

    def walk(current_key: str, target_key: str, percent: float, path: list[str], visited: set[str]) -> None:
        if current_key in visited:
            return
        visited = visited | {current_key}
        for relationship in outgoing.get(current_key, []):
            next_key = canonicalize_name(relationship.to_entity_name)
            if relationship.ownership_percent is None:
                continue
            effective = round((percent * relationship.ownership_percent) / 100, 4)
            next_path = [*path, relationship.to_entity_name]
            if next_key == target_key and len(next_path) > 2:
                direct_edge = next(
                    (
                        edge
                        for edge in outgoing.get(canonicalize_name(path[0]), [])
                        if canonicalize_name(edge.to_entity_name) == target_key
                    ),
                    None,
                )
                if direct_edge and direct_edge.ownership_percent is not None:
                    if abs(direct_edge.ownership_percent - effective) > 1.0:
                        notes.add(
                            "Indirect ownership chain materially disagrees with a direct edge: "
                            f"{' -> '.join(next_path)} ({effective}%) vs direct {direct_edge.ownership_percent}%."
                        )
            next_entity = entity_by_name.get(next_key)
            if next_entity and next_entity.entity_type in {"company", "foundation", "trust"}:
                walk(next_key, target_key, effective, next_path, visited)

    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        source_entity = entity_by_name.get(source_key)
        if not source_entity or source_entity.entity_type not in {"company", "foundation", "trust"}:
            continue
        walk(source_key, target_key, 100.0, [relationship.from_entity_name], set())

    return sorted(notes)


def normalize_ownership_graph(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    repaired_relationship_keys: set[str] | None = None,
) -> tuple[list[Relationship], list[str]]:
    """Normalize ownership edges into a unique, auditable, deterministic graph."""

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships) or resolve_shareholder_target_entity(entities, relationships)
    repaired_relationship_keys = repaired_relationship_keys or set()
    notes: list[str] = []
    non_ownership: list[Relationship] = []
    ownership_by_pair: dict[tuple[str, str], Relationship] = {}
    ownership_pair_repaired: dict[tuple[str, str], bool] = {}
    ownership_pair_conflicted: set[tuple[str, str]] = set()
    ownership_pair_economic_conflicted: set[tuple[str, str]] = set()

    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type != "owns":
            non_ownership.append(normalized)
            continue

        owner_resolution = resolve_entity_reference_detailed(
            normalized.from_entity_name,
            alias_index=alias_index,
            preferred_types=("person", "company", "foundation", "trust"),
        )
        owner_entity = owner_resolution.entity
        target = resolve_entity_reference(
            normalized.to_entity_name,
            alias_index=alias_index,
            preferred_types=("company", "foundation", "trust"),
        )

        owner_name = normalized.from_entity_name
        if owner_entity is not None and owner_entity.entity_type in {"company", "foundation", "trust"}:
            owner_name = owner_entity.name
        if target is None and target_entity is not None and contribution_lookup_key(normalized.from_entity_name) in {
            contribution_lookup_key(item.get("name")) for item in contributions
        }:
            target = target_entity
        if owner_entity is not None and owner_entity.entity_type == "address":
            continue
        if target is None or target.entity_type not in {"company", "foundation", "trust"}:
            continue
        if normalize_relationship_endpoint_name(owner_name) == normalize_relationship_endpoint_name(target.name):
            continue

        payload = normalized.model_dump()
        payload["from_entity_name"] = owner_name
        payload["to_entity_name"] = target.name
        payload["ownership_percent"] = normalize_ownership_percent(payload.get("ownership_percent"))
        if owner_resolution.status == "ambiguous":
            # Two document-bound people with the same name are not one owner.
            # Preserve each source edge for audit, but suppress its numeric
            # effect until a birth date or verified identifier disambiguates
            # the endpoint. Keeping it out of the name-keyed merge also avoids
            # combining evidence from different people.
            payload["ownership_percent"] = None
            payload["ownership_basis"] = "unknown"
            payload["confidence"] = "low"
            non_ownership.append(Relationship.model_validate(payload))
            notes.append(
                f"Ambiguous ownership source endpoint kept non-numeric: {normalized.from_entity_name}."
            )
            continue
        candidate = Relationship.model_validate(payload)
        if candidate.ownership_percent is not None and not (0 <= candidate.ownership_percent <= 100):
            continue

        pair_key = (
            normalize_relationship_endpoint_name(candidate.from_entity_name),
            normalize_relationship_endpoint_name(candidate.to_entity_name),
        )
        current = ownership_by_pair.get(pair_key)
        candidate_repaired = relationship_repair_key(candidate) in repaired_relationship_keys
        if current:
            current_percent = normalize_ownership_percent(current.ownership_percent)
            candidate_percent = normalize_ownership_percent(candidate.ownership_percent)
            percent_conflict = (
                current_percent is not None
                and candidate_percent is not None
                and abs(current_percent - candidate_percent) > 0.5
            )
            if percent_conflict:
                notes.append(
                    f"duplicate owner-target conflict on {candidate.to_entity_name}: {candidate.from_entity_name} has conflicting percentages {current_percent} and {candidate_percent}."
                )
                ownership_pair_conflicted.add(pair_key)
            economic_conflict = any(
                getattr(current, field, None) is not None
                and getattr(candidate, field, None) is not None
                and getattr(current, field, None) != getattr(candidate, field, None)
                for field in ("amount", "paid_amount", "currency", "amount_kind")
            )
            if economic_conflict:
                notes.append(
                    f"duplicate owner-target economic conflict on {candidate.to_entity_name}: "
                    f"{candidate.from_entity_name} has contradictory capital metadata."
                )
                ownership_pair_economic_conflicted.add(pair_key)
            merged_relationship, merged_repaired = merge_ownership_relationship_pair(
                current,
                candidate,
                current_repaired=ownership_pair_repaired.get(pair_key, False),
                candidate_repaired=candidate_repaired,
            )
            if pair_key in ownership_pair_conflicted:
                # Keep the existence of the asserted ownership relation and
                # every source reference, but do not choose between mutually
                # exclusive percentages. This prevents a false UBO result.
                merged_payload = merged_relationship.model_dump()
                merged_payload["ownership_percent"] = None
                merged_payload["ownership_basis"] = "unknown"
                merged_payload["confidence"] = "low"
                merged_relationship = Relationship.model_validate(merged_payload)
            ownership_by_pair[pair_key] = merged_relationship
            ownership_pair_repaired[pair_key] = merged_repaired
        else:
            ownership_by_pair[pair_key] = candidate
            ownership_pair_repaired[pair_key] = candidate_repaired

    grouped_by_target: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in ownership_by_pair.values():
        grouped_by_target[normalize_relationship_endpoint_name(relationship.to_entity_name)].append(relationship)

    normalized_ownership: list[Relationship] = []
    for _target_key, edges in grouped_by_target.items():
        target_note_start = len(notes)
        explicit_edges = [edge for edge in edges if has_explicit_percent_evidence(edge)]
        derived_edges = [edge for edge in edges if edge not in explicit_edges]
        total_explicit = round(sum(edge.ownership_percent or 0 for edge in explicit_edges), 4)
        total_derived = round(sum(edge.ownership_percent or 0 for edge in derived_edges), 4)
        explicit_ranked = sorted(
            explicit_edges,
            key=lambda edge: (
                confidence_rank(edge.confidence),
                bool(edge.source_file),
                edge.page is not None,
                len(edge.evidence_text or ""),
            ),
            reverse=True,
        )

        if explicit_edges and abs(total_explicit - 100.0) <= 1.0:
            chosen_edges = explicit_edges + [
                edge
                for edge in derived_edges
                if normalize_relationship_endpoint_name(edge.from_entity_name)
                not in {normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges}
            ]
        elif explicit_edges and total_explicit > 100.5:
            chosen_edges = []
            running_total = 0.0
            precedence_groups: dict[tuple[int, bool, bool, int], list[Relationship]] = defaultdict(list)
            for edge in explicit_ranked:
                precedence_groups[
                    (
                        confidence_rank(edge.confidence),
                        bool(edge.source_file),
                        edge.page is not None,
                        len(edge.evidence_text or ""),
                    )
                ].append(edge)

            equal_rank_conflict = False
            for precedence in sorted(precedence_groups, reverse=True):
                group = precedence_groups[precedence]
                group_total = round(sum(edge.ownership_percent or 0.0 for edge in group), 4)
                if running_total + group_total <= 100.5:
                    chosen_edges.extend(group)
                    running_total = round(running_total + group_total, 4)
                    continue
                if len(group) > 1:
                    # Picking one equally supported row would make the result
                    # depend on upload/parser order. Preserve the asserted
                    # relationships, but expose no numeric winner for this
                    # internally inconsistent target.
                    equal_rank_conflict = True
                    break
                edge = group[0]
                notes.append(
                    f"target total > 100 on {edge.to_entity_name}: suppressed weaker conflicting explicit ownership row for {edge.from_entity_name}."
                )

            if equal_rank_conflict:
                chosen_edges = []
                for edge in explicit_edges:
                    unresolved_payload = edge.model_dump()
                    unresolved_payload["ownership_percent"] = None
                    unresolved_payload["ownership_basis"] = "unknown"
                    unresolved_payload["confidence"] = "low"
                    chosen_edges.append(Relationship.model_validate(unresolved_payload))
                notes.append(
                    f"target total > 100 on {edges[0].to_entity_name}: equal-ranked explicit ownership rows are ambiguous; all explicit percentages were suppressed."
                )
        elif explicit_edges:
            explicit_owner_keys = {normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges}
            chosen_edges = explicit_edges + [
                edge
                for edge in derived_edges
                if normalize_relationship_endpoint_name(edge.from_entity_name) not in explicit_owner_keys
            ]
            if derived_edges:
                notes.append(f"explicit vs derived conflict on {edges[0].to_entity_name}: explicit ownership rows took precedence.")
        else:
            chosen_edges = derived_edges

        if total_explicit > 100.5:
            notes.append(f"target total > 100 on {edges[0].to_entity_name}: explicit ownership percentages sum to {total_explicit}.")
        elif not explicit_edges and total_derived > 100.5:
            notes.append(f"target total > 100 on {edges[0].to_entity_name}: derived ownership percentages sum to {total_derived}.")
        elif total_explicit and total_explicit < 99.5 and len(chosen_edges) >= 2:
            notes.append(f"Ownership explicit percentages on {edges[0].to_entity_name} are incomplete ({total_explicit}).")
        elif not total_explicit and total_derived and total_derived < 99.5 and len(chosen_edges) >= 2:
            notes.append(f"Ownership derived percentages on {edges[0].to_entity_name} are incomplete ({total_derived}).")

        target_conflicting = relationship_conflict_penalty(notes[target_note_start:])
        for edge in chosen_edges:
            pair_key = (
                normalize_relationship_endpoint_name(edge.from_entity_name),
                normalize_relationship_endpoint_name(edge.to_entity_name),
            )
            normalized_ownership.append(
                reweight_relationship_confidence(
                    edge,
                    explicit_percent=has_explicit_percent_evidence(edge),
                    derived_percent=edge.ownership_percent is not None and not has_explicit_percent_evidence(edge),
                    repaired=ownership_pair_repaired.get(pair_key, False),
                    conflicting=(
                        target_conflicting
                        or pair_key in ownership_pair_conflicted
                        or pair_key in ownership_pair_economic_conflicted
                    ),
                )
            )

    notes.extend(
        f"inconsistent direct vs indirect chain: {note}"
        for note in validate_indirect_ownership_consistency(entities, normalized_ownership)
    )
    final_relationships = non_ownership + normalized_ownership
    final_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            normalize_relationship_endpoint_name(relationship.to_entity_name),
            normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
            relationship.page if relationship.page is not None else -1,
            relationship.source_file or "",
        )
    )
    return final_relationships, sorted(set(note for note in notes if note))
