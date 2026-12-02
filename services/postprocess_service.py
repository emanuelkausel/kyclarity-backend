"""Final post-processing and response assembly helpers.

The backend keeps extraction, normalization, and API serialization separate so
privacy decisions and graph truth maintenance stay deterministic and auditable.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from config.jurisdictions import detect_legal_form, strip_person_titles
from config.runtime import RESPONSE_INCLUDE_EVIDENCE_TEXT, RESPONSE_INCLUDE_LEGACY_IDS, RESPONSE_INCLUDE_SOURCE_FILE
from domain.deduplication import (
    deduplicate_entities,
    deduplicate_entities_with_notes,
    deduplicate_relationships,
    merge_entities,
    merge_relationships,
    normalize_entity,
    normalize_relationship,
)
from domain.entity_utils import (
    derive_share_capital_from_contributions,
    ensure_address_entities,
    person_birth_token,
)
from domain.logging_utils import log_event
from domain.normalization import (
    canonicalize_name,
    confidence_rank,
    normalize_relationship_endpoint_name,
    normalize_whitespace,
)
from domain.reference_resolution import build_entity_alias_index, resolve_entity_reference, resolve_entity_reference_detailed
from domain.target_resolution import TargetResolutionResult, resolve_target_entity, resolve_target_entity_detailed
from parsers import share_capital as share_capital_parser
from parsers.corporate_sections import is_formation_document, parse_liechtenstein_ownerships
from schemas import Entity, FinalUBOResult, Relationship, UBOAnalysis
from services.parser_service import (
    build_parser_entity,
    build_parser_fallback_segments,
    infer_entity_type_from_name,
    normalize_person_entity,
    normalize_ownership_percent,
    refine_identity_person_name_from_evidence,
    recover_contributions_from_extracted_evidence,
    strip_person_birth_details,
)
from services.relationship_service import (
    ADDRESS_RELATIONSHIP_TYPES,
    STRICT_ENDPOINT_RELATIONSHIP_TYPES,
    apply_share_capital_relationship_updates,
    build_ownership_consistency_notes,
    contribution_source_scope,
    extract_partnership_role_relationships,
    filter_irrelevant_relationships,
    normalize_ownership_graph,
    relationship_endpoint_type_preferences as graph_relationship_endpoint_type_preferences,
    repair_relationship_targets,
    target_structure_kind,
    validate_relationship_graph,
)
from services.ubo_service import build_ubo_analysis

STRUCTURAL_RELATIONSHIP_TYPES = {
    "owns",
    "controls",
    "shareholder_of",
    "limited_partner_of",
    "general_partner_of",
    "foundation_board_member_of",
    "founder_of_foundation",
    "beneficiary_of_foundation",
    "supervisory_board_member_of",
    "beneficiary_of",
    "trustee_of",
    "settlor_of",
}
PUBLIC_EVIDENCE_TEXT_LIMIT = 400
PUBLIC_PROVENANCE_SOURCE_FILE_WITHHELD = "[source file withheld by response policy]"
PUBLIC_PROVENANCE_EVIDENCE_TEXT_WITHHELD = "[evidence withheld by response policy]"
PARTNERSHIP_GRAPH_RELATIONSHIP_TYPES = {"limited_partner_of", "general_partner_of"}
FOUNDATION_GRAPH_RELATIONSHIP_TYPES = {
    "foundation_board_member_of",
    "founder_of_foundation",
    "beneficiary_of_foundation",
    "supervisory_board_member_of",
}


def _resolution_confidence_from_statuses(statuses: list[str]) -> str:
    """Collapse endpoint matching outcomes without borrowing fact confidence.

    ``EntityResolutionResult.confidence`` reflects the confidence of the
    matched entity fact.  It must not lower or raise confidence in the separate
    question of whether a relationship endpoint was resolved unambiguously.
    """

    if any(status in {"ambiguous", "unresolved"} for status in statuses):
        return "low"
    if any(status == "low_confidence" for status in statuses):
        return "medium"
    if any(status != "resolved" for status in statuses):
        return "low"
    return "high"


def _aggregate_factual_confidence(confidences: list[str]) -> str | None:
    """Return the weakest asserted fact confidence, or ``None`` for no facts."""

    normalized = [level for level in confidences if level in {"high", "medium", "low"}]
    if not normalized:
        return None
    if "low" in normalized:
        return "low"
    if "medium" in normalized:
        return "medium"
    return "high"


def _relationship_resolution_status(from_status: str, to_status: str) -> str:
    """Expose endpoint resolution state explicitly so the frontend never infers it."""

    endpoint_statuses = [from_status, to_status]
    if any(status == "ambiguous" for status in endpoint_statuses):
        return "ambiguous"
    if any(status == "unresolved" for status in endpoint_statuses):
        return "unresolved"
    if any(status == "low_confidence" for status in endpoint_statuses):
        return "low_confidence"
    return "resolved"


def _is_structural_relationship(relationship_type: str) -> bool:
    """Flag graph-defining edges explicitly instead of forcing UI type-string heuristics."""

    return relationship_type in STRUCTURAL_RELATIONSHIP_TYPES


def _relationship_category(relationship_type: str) -> str:
    """Expose stable semantic buckets for graph filters and counters."""

    if relationship_type in {"owns", "shareholder_of"}:
        return "ownership"
    if relationship_type in {"limited_partner_of", "general_partner_of"}:
        return "partnership_role"
    if relationship_type == "controls":
        return "control"
    if relationship_type in {
        "manages",
        "director_of",
        "managing_director_of",
        "foundation_board_member_of",
        "supervisory_board_member_of",
    }:
        return "organ_role"
    if relationship_type in {"insolvency_administrator_of", "deputy_insolvency_administrator_of"}:
        return "insolvency_role"
    if relationship_type == "auditor_of":
        return "audit_role"
    if relationship_type == "authorized_representative_of":
        return "authorization_role"
    if relationship_type in {"registered_at", "registered_address", "registered_seat"}:
        return "address"
    return "other"


def _bounded_public_evidence(value: str | None) -> str | None:
    """Return a short verbatim excerpt suitable for an authenticated response."""

    if not value:
        return None
    return value.strip()[:PUBLIC_EVIDENCE_TEXT_LIMIT] or None


def _public_evidence_references(fact: Entity | Relationship, *, include_provenance: bool) -> list[dict[str, Any]]:
    """Serialize references and make the legacy top-level tuple dereferenceable.

    The top-level provenance fields are retained for compatibility, but they
    must identify exactly one assertion in ``evidence_references``. Copying the
    already source-bound fact tuple into that list is representation only; no
    field is derived or borrowed from a second source.
    """

    references: list[dict[str, Any]] = []
    raw_references = [reference.model_dump(mode="json") for reference in fact.evidence_references]
    top_level_reference = {
        "source_document_id": fact.source_document_id,
        "source_file": fact.source_file,
        "page": fact.page,
        "evidence_text": fact.evidence_text or None,
        "extraction_method": fact.extraction_method,
        "provenance_type": "source",
    }
    top_level_tuple = tuple(
        top_level_reference.get(field)
        for field in (
            "source_document_id",
            "source_file",
            "page",
            "evidence_text",
            "extraction_method",
        )
    )
    if any(value is not None for value in top_level_tuple) and not any(
        tuple(
            reference.get(field)
            for field in (
                "source_document_id",
                "source_file",
                "page",
                "evidence_text",
                "extraction_method",
            )
        )
        == top_level_tuple
        for reference in raw_references
    ):
        raw_references.append(top_level_reference)

    seen_assertions: set[tuple[Any, ...]] = set()
    for raw_reference in raw_references:
        payload = dict(raw_reference)
        source_file = Path(payload["source_file"]).name if payload.get("source_file") else None
        payload["source_file"] = maybe_public_field("source_file", source_file)
        payload["evidence_text"] = maybe_public_field(
            "evidence_text",
            _bounded_public_evidence(payload.get("evidence_text")),
        )
        # Redaction, basename projection, and evidence bounding can make two
        # internally distinct references identical at the public boundary.
        # Deduplicate after those transformations so the public top-level
        # five-tuple still dereferences to exactly one complete assertion.
        assertion_key = tuple(
            payload.get(field)
            for field in (
                "source_document_id",
                "source_file",
                "page",
                "evidence_text",
                "extraction_method",
            )
        )
        if assertion_key in seen_assertions:
            continue
        seen_assertions.add(assertion_key)
        references.append(payload)
    return references


def _public_status_details(
    value: dict[str, Any] | None,
    *,
    parent_fact: Entity,
    include_provenance: bool,
) -> dict[str, Any] | None:
    """Serialize status events with one complete source-bound assertion."""

    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if not isinstance(value, dict):
        return None

    def public_event_date(raw_value: Any) -> str | None:
        """Normalize supported documentary dates and reject ambiguous values."""

        if not isinstance(raw_value, str):
            return None
        token = raw_value.strip()
        for date_format in ("%Y-%m-%d", "%d.%m.%Y"):
            try:
                return datetime.strptime(token, date_format).date().isoformat()
            except ValueError:
                continue
        return None

    public_value: dict[str, Any] = {
        "observed_statuses": [
            status for status in value.get("observed_statuses") or [] if isinstance(status, str)
        ][:12],
        "status_conflict": bool(value.get("status_conflict")),
        "status_resolution": value.get("status_resolution"),
    }
    events = value.get("events")
    if isinstance(events, list):
        public_events: list[dict[str, Any]] = []
        parent_references = _public_evidence_references(
            parent_fact,
            include_provenance=include_provenance,
        )
        for event in events:
            if not isinstance(event, dict):
                continue
            source_file = maybe_public_field(
                "source_file",
                Path(event["source_file"]).name if event.get("source_file") else None,
            )
            evidence_text = maybe_public_field(
                "evidence_text",
                _bounded_public_evidence(event.get("evidence_text")),
            )
            event_source_key = (
                event.get("source_document_id"),
                source_file,
                event.get("page"),
                evidence_text,
            )
            matching_references = [
                reference
                for reference in parent_references
                if tuple(
                    reference.get(field_name)
                    for field_name in (
                        "source_document_id",
                        "source_file",
                        "page",
                        "evidence_text",
                    )
                )
                == event_source_key
            ]
            extraction_methods = {
                reference.get("extraction_method")
                for reference in matching_references
                if reference.get("extraction_method")
            }
            extraction_method = (
                next(iter(extraction_methods))
                if len(extraction_methods) == 1
                else None
            )
            event_references = [
                reference
                for reference in matching_references
                if reference.get("extraction_method") == extraction_method
            ]
            public_events.append(
                {
                    "status_type": event.get("status_type"),
                    "status": event.get("status"),
                    "event_date": public_event_date(event.get("event_date")),
                    "source_document_id": event.get("source_document_id"),
                    "source_file": source_file,
                    "page": event.get("page"),
                    "evidence_text": evidence_text,
                    "extraction_method": extraction_method,
                    "evidence_references": event_references,
                    "confidence": event.get("confidence"),
                }
            )
        public_value["events"] = public_events
    return public_value or None


def _infer_graph_type(
    entities: list[Entity],
    relationships: list[Relationship],
    target_entity: Entity | None,
) -> str | None:
    """Label the graph conservatively so the UI does not need to reverse-engineer legal form."""

    structural_types = {relationship.relationship_type for relationship in relationships if _is_structural_relationship(relationship.relationship_type)}
    has_partnership = bool(structural_types & PARTNERSHIP_GRAPH_RELATIONSHIP_TYPES)
    has_foundation = (
        (target_entity is not None and target_entity.entity_type == "foundation")
        or bool(structural_types & FOUNDATION_GRAPH_RELATIONSHIP_TYPES)
    )
    has_ownership = bool(structural_types & {"owns", "shareholder_of", "controls"})

    if has_foundation and (has_partnership or has_ownership):
        return "mixed"
    if has_foundation:
        return "foundation"
    if has_partnership and has_ownership:
        return "mixed"
    if has_partnership:
        return "partnership"
    if has_ownership or structural_types:
        return "ownership"
    return None


def _make_graph_payload(
    *,
    target_entity_id: str | None,
    target_resolution_status: str,
    graph_type: str | None,
    entity_resolution_confidence: str,
    relationship_resolution_confidence: str,
    target_candidates: list[dict[str, Any]] | None = None,
    global_graph_status: str | None = None,
    connected_subgraph_only: bool = False,
) -> dict[str, Any]:
    return {
        "target_entity_id": target_entity_id,
        "target_resolution_status": target_resolution_status,
        "graph_type": graph_type,
        "entity_resolution_confidence": entity_resolution_confidence,
        "relationship_resolution_confidence": relationship_resolution_confidence,
        "target_candidates": target_candidates or [],
        "global_graph_status": global_graph_status,
        "connected_subgraph_only": connected_subgraph_only,
        "confidence_dimensions": {
            "target_resolution_confidence": _resolution_confidence_from_statuses(
                [target_resolution_status],
            ),
            "relationship_endpoint_resolution_confidence": relationship_resolution_confidence,
        },
    }


def _partnership_liability_only_not_applicable(
    structure_kind: str,
    relationships: list[Relationship],
    analysis: UBOAnalysis,
) -> bool:
    """Reserve ``not_applicable`` for proven liability-only partnership data.

    A partnership may still contain usable economic ownership or control
    evidence.  Liability amounts alone are not ownership, but their presence
    must not suppress an independently resolved percentage or controller.
    """

    if structure_kind != "partnership":
        return False
    has_explicit_liability = any(
        relationship.relationship_type == "limited_partner_of"
        and relationship.amount_kind == "liability_amount"
        and relationship.amount is not None
        for relationship in relationships
    )
    has_safe_ownership_percentage = bool(
        analysis.resolved_direct_ownership_percent > 0
        or analysis.resolved_ultimate_ownership_percent > 0
        or analysis.ownership_ubos
    )
    has_control_conclusion = bool(analysis.control_ubos)
    return (
        has_explicit_liability
        and not has_safe_ownership_percentage
        and not has_control_conclusion
    )


def _relationship_has_current_material_source(
    relationship: Relationship,
    historical_source_document_ids: set[str],
) -> bool:
    """Keep only assertions whose material value is bound to a current source.

    The top-level provenance tuple identifies the assertion that supplied the
    relationship's material fields. Evidence references can corroborate only
    the existence of an edge; they cannot prove that a percentage copied from
    another document is current. Mixed historical/current analysis therefore
    filters before semantic merging, and an unbound assertion fails closed.
    """

    return bool(
        relationship.source_document_id
        and relationship.source_document_id not in historical_source_document_ids
    )


def _normalize_ambiguity_message(message: str) -> str:
    """Collapse verbose ambiguity prose into stable machine-usable codes."""

    normalized = normalize_whitespace(message)
    lowered = normalized.lower()
    if not normalized:
        return normalized
    if normalized.startswith("chart_ambiguous_entity:"):
        return "chart:ambiguous_entity"
    if normalized.startswith("chart_ambiguous_edge:"):
        return "chart:ambiguous_edge"
    if normalized.startswith("chart_unresolved_percentage:"):
        return "chart:unresolved_percentage"
    if normalized.startswith("chart_unresolved_direction:"):
        return "chart:unresolved_direction"
    if normalized.startswith("chart_unsupported_region:"):
        return "chart:unsupported_region"
    if normalized.startswith("chart_weak_evidence:"):
        return "chart:weak_evidence"
    if normalized.startswith("chart:") or normalized.startswith("target_entity:") or normalized.startswith("ubo:"):
        return normalized
    if "liability amounts were not converted into ownership percentages" in lowered:
        return "partnership:liability_not_ownership"
    if "ocr-corrupted section" in lowered:
        return "chart:ocr_corruption_detected"
    if "labels" in lowered and "do not explicitly link each person to a specific entity" in lowered:
        return "chart:role_attribution_ambiguous"
    if "r.c.s. luxembourg" in lowered and "without clearly associated entity names" in lowered:
        return "chart:registration_reference_unbound"
    if "owner/owned entity" in lowered and "not clearly indicated" in lowered:
        return "chart:ownership_target_ambiguous"
    if "does not clearly specify which entity owns which" in lowered:
        return "chart:ownership_target_ambiguous"
    if "cannot be determined from the chunk" in lowered:
        return "chart:ownership_target_ambiguous"
    if "owner/parent entity is not explicitly stated" in lowered:
        return "chart:ownership_context_missing"
    if "do not clearly specify which entity owns which" in lowered:
        return "chart:ownership_context_missing"
    if "not clearly tied to a specific owned entity" in lowered:
        return "chart:ownership_context_missing"
    if "standalone percentages" in lowered and "therefore no ownership relationships were created" in lowered:
        return "chart:ownership_context_missing"
    if normalized.startswith("Skipped weak endpoint materialization"):
        return "relationship:endpoint_materialization_skipped"
    if normalized == "target unresolved":
        return "target_entity:unresolved"
    return normalized


def _condense_legal_form_text(value: str) -> str:
    """Normalize Unicode and punctuation noise before legal-form heuristics."""

    decomposed = unicodedata.normalize("NFKD", value)
    ascii_only = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", "", ascii_only.lower())


def _count_legal_form_signatures(value: str) -> int:
    """Count legal-form signatures robustly across OCR punctuation variants."""

    condensed = _condense_legal_form_text(value)
    if not condensed:
        return 0
    signatures = [
        "gmbhcokg",
        "privatstiftung",
        "stiftung",
        "scsp",
        "sarl",
        "gmbh",
        "ohg",
        "ag",
        "kg",
        "og",
    ]
    count = 0
    cursor = 0
    while cursor < len(condensed):
        matched = None
        for signature in signatures:
            if condensed.startswith(signature, cursor):
                matched = signature
                break
        if matched is None:
            cursor += 1
            continue
        count += 1
        cursor += len(matched)
    return count


def _has_low_signal_ocr_pattern(value: str) -> bool:
    """Detect snippets that are too corrupted to expose in public output."""

    normalized = normalize_whitespace(value)
    if not normalized:
        return True
    word_tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9%]+", normalized)
    if not word_tokens:
        return True
    alpha_tokens = [token for token in word_tokens if any(char.isalpha() for char in token)]
    lowered_tokens = [token.lower() for token in word_tokens]
    alpha_chars = sum(1 for char in normalized if char.isalpha())
    alnum_chars = sum(1 for char in normalized if char.isalnum())
    if alnum_chars and alpha_chars / alnum_chars < 0.22:
        return True
    if len(alpha_tokens) >= 6:
        single_char_alpha_tokens = sum(1 for token in alpha_tokens if len(token) == 1)
        if single_char_alpha_tokens / len(alpha_tokens) >= 0.35:
            return True
        diversity = len({token.lower() for token in alpha_tokens}) / len(alpha_tokens)
        if diversity < 0.35:
            return True
    percent_or_numeric_tokens = sum(
        1 for token in word_tokens if re.fullmatch(r"[+\-]?(?:\d+(?:[.,]\d+)*)%?", token)
    )
    lp_family_tokens = sum(1 for token in word_tokens if token.lower() in {"lp", "mlp", "gp"})
    register_tokens = sum(
        1
        for token in lowered_tokens
        if token in {"fn", "hrb", "hra", "rcs", "firmenbuch", "stnr", "uid", "projekt", "partner", "gf"}
    )
    if len(word_tokens) >= 4 and percent_or_numeric_tokens / len(word_tokens) >= 0.7:
        return True
    if len(word_tokens) >= 4 and (percent_or_numeric_tokens + lp_family_tokens) / len(word_tokens) >= 0.7:
        return True
    if len(word_tokens) >= 5 and lp_family_tokens / len(word_tokens) >= 0.35:
        return True
    if len(word_tokens) >= 6 and percent_or_numeric_tokens >= 2 and register_tokens >= 2:
        readable_context_tokens = sum(
            1
            for token in lowered_tokens
            if token
            not in {
                "fn",
                "hrb",
                "hra",
                "rcs",
                "firmenbuch",
                "stnr",
                "uid",
                "projekt",
                "partner",
                "gf",
                "lp",
                "mlp",
                "gp",
            }
            and any(char.isalpha() for char in token)
            and len(token) > 3
        )
        if readable_context_tokens < 3:
            return True
    legal_form_signatures = _count_legal_form_signatures(normalized)
    if (
        percent_or_numeric_tokens >= 1
        and legal_form_signatures >= 2
        and (normalized.endswith(",") or normalized.lstrip().startswith(("+", "-")))
    ):
        return True
    if (
        len(word_tokens) >= 8
        and percent_or_numeric_tokens >= 2
        and register_tokens >= 3
        and (percent_or_numeric_tokens + register_tokens) / len(word_tokens) >= 0.45
    ):
        return True
    if (
        len(word_tokens) >= 8
        and percent_or_numeric_tokens >= 2
        and lp_family_tokens >= 2
    ):
        readable_context_tokens = sum(
            1
            for token in lowered_tokens
            if token
            not in {
                "lp",
                "mlp",
                "gp",
                "fn",
                "hrb",
                "hra",
                "rcs",
                "firmenbuch",
                "stnr",
                "uid",
                "projekt",
                "partner",
                "gf",
            }
            and any(char.isalpha() for char in token)
            and len(token) > 3
        )
        if (percent_or_numeric_tokens + lp_family_tokens) / len(word_tokens) >= 0.5 or readable_context_tokens < 4:
            return True
    if (
        percent_or_numeric_tokens >= 2
        and lp_family_tokens >= 2
        and legal_form_signatures >= 1
        and re.search(r"\b(?:straße|strasse|verwaltung|verwaltungs)\b", normalized, re.I)
    ):
        return True
    if (
        len(word_tokens) >= 8
        and percent_or_numeric_tokens >= 2
        and register_tokens >= 1
        and re.search(r"\b(?:straße|strasse|verwaltung|verwaltungs)\b", normalized, re.I)
    ):
        return True
    if (
        len(word_tokens) >= 8
        and percent_or_numeric_tokens >= 3
        and re.search(r"\b(?:fn|hrb|hra|rcs|firmenbuch)\b", normalized, re.I)
        and normalized.count("|") >= 1
    ):
        return True
    if re.fullmatch(r"(?:[+\-]?(?:\d+(?:[.,]\d+)*)%?\s*){3,}", normalized):
        return True
    if re.fullmatch(
        r"(?:(?:[+\-]?(?:\d+(?:[.,]\d+)*)%?)|(?:lp|mlp|gp)\s*){4,}",
        normalized,
        re.I,
    ):
        return True
    if re.search(r"(?:\b[A-Za-z]\b\s*){8,}", normalized):
        return True
    return False


def _is_former_name_parenthetical_artifact(value: str) -> bool:
    """Detect standalone history labels that should not survive as entities."""

    normalized = normalize_whitespace(value)
    return bool(re.fullmatch(r"\((?:vormals|ehemals)\b.+\)", normalized, re.I))


def _normalize_registration_identifier(value: str | None) -> str:
    """Canonicalize register identifiers so OCR spacing does not create duplicates."""

    normalized = normalize_whitespace(value or "")
    if not normalized:
        return ""
    condensed = _condense_legal_form_text(normalized.upper())
    return condensed


def _coerce_obvious_chart_entity_type(entity: Entity) -> Entity:
    """Upgrade only unambiguous foundation names without guessing broadly."""

    if entity.entity_type != "company":
        return entity
    normalized = normalize_whitespace(entity.name)
    if re.search(r"\bprivatstiftung\b", normalized, re.I):
        return entity.model_copy(update={"entity_type": "foundation"})
    if re.search(r"\bstiftung\b", normalized, re.I) and not detect_legal_form(normalized):
        return entity.model_copy(update={"entity_type": "foundation"})
    return entity


def _build_ambiguity_details(messages: list[str]) -> list[dict[str, str]]:
    """Preserve operator-facing explanations without forcing clients to parse prose."""

    max_items = 12
    details: list[dict[str, str]] = []
    seen_pairs: list[tuple[str, str]] = []
    seen_lookup: set[tuple[str, str]] = set()
    for message in messages:
        code = _normalize_ambiguity_message(message)
        detail_message = _normalize_public_ambiguity_detail_message(message, code=code)
        pair = (code, detail_message)
        if not pair[1] or pair in seen_lookup:
            continue
        # Canonical code-driven messages collapse parser-prefixed duplicates,
        # while distinct chart snippets remain available for locality filtering.
        seen_lookup.add(pair)
        seen_pairs.append(pair)
    for code, message in seen_pairs[:max_items]:
        details.append({"code": code, "message": message})
    omitted_count = max(0, len(seen_pairs) - len(details))
    if omitted_count:
        details.append(
            {
                "code": "summary:omitted",
                "message": f"{omitted_count} additional ambiguity snippets omitted from public output.",
            }
        )
    return details


def _build_target_candidates(
    entities: list[Entity],
    relationships: list[Relationship],
    stable_entity_ids: dict[int, str],
) -> list[dict[str, Any]]:
    """Expose a few deterministic target candidates so the frontend never guesses."""

    # A canonical name is not an identity. Keep every entity so two legal
    # persons with the same display name but different register numbers remain
    # visible as separate candidates.
    company_like = [
        entity
        for entity in entities
        if entity.entity_type in {"company", "foundation", "trust"}
    ]
    incoming: defaultdict[str, int] = defaultdict(int)
    incident: defaultdict[str, int] = defaultdict(int)
    for relationship in relationships:
        from_key = canonicalize_name(relationship.from_entity_name)
        to_key = canonicalize_name(relationship.to_entity_name)
        incident[from_key] += 1
        incident[to_key] += 1
        if _is_structural_relationship(relationship.relationship_type):
            incoming[to_key] += 1
    ranked = sorted(
        company_like,
        key=lambda entity: (
            -incoming.get(canonicalize_name(entity.name), 0),
            -incident.get(canonicalize_name(entity.name), 0),
            -(1 if entity.registration_number else 0),
            -confidence_rank(entity.confidence),
            _normalize_registration_identifier(entity.registration_number),
            canonicalize_name(entity.name),
            entity.entity_id,
        ),
    )
    candidates = [
        {
            "entity_id": stable_entity_ids.get(id(entity)),
            "name": entity.name,
            "registration_number": entity.registration_number,
            "confidence": entity.confidence,
        }
        for entity in ranked[:5]
    ]
    return candidates


def _entity_identity_key(
    *,
    name: str | None,
    registration_number: str | None,
) -> tuple[str, str]:
    """Build a stable public entity identity that survives Pydantic copying.

    Some late post-processing steps can operate on copied entity instances. The
    public response, however, needs target candidates to map back onto the
    surviving entity payload deterministically. Registration number outranks
    OCR name noise; canonicalized name is the fallback when no register ID is
    available.
    """

    return (
        _normalize_registration_identifier(registration_number),
        canonicalize_name(name or ""),
    )


def _build_public_entity_id_lookup(
    entities_payload: list[dict[str, Any]],
) -> dict[tuple[str, str], str]:
    """Index surviving public entities by register-first identity.

    Candidate generation can happen before the final public entity payload is
    fully stabilized. To keep target candidate IDs resilient, we index several
    safe aliases per entity and only retain unambiguous keys.
    """

    bucketed: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for entity in entities_payload:
        entity_id = entity.get("id")
        if not entity_id:
            continue
        registration_number = entity.get("registration_number")
        normalized_registration = _normalize_registration_identifier(registration_number)
        candidate_names = {
            entity.get("name") or "",
            entity.get("display_name") or "",
            entity.get("canonical_name") or "",
        }
        normalized_names = {canonicalize_name(value) for value in candidate_names if value}
        for normalized_name in normalized_names or {""}:
            bucketed[(normalized_registration, normalized_name)].add(entity_id)
            if normalized_registration:
                bucketed[(normalized_registration, "")].add(entity_id)
            if normalized_name:
                bucketed[("", normalized_name)].add(entity_id)
    lookup: dict[tuple[str, str], str] = {}
    for key, entity_ids in bucketed.items():
        if len(entity_ids) == 1:
            lookup[key] = next(iter(entity_ids))
    return lookup


def _remap_target_candidates_to_public_entities(
    target_candidates: list[dict[str, Any]],
    entities_payload: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach public entity IDs even when candidate objects were copied earlier."""

    entity_lookup = _build_public_entity_id_lookup(entities_payload)
    remapped: list[dict[str, Any]] = []
    for candidate in target_candidates:
        identity_key = _entity_identity_key(
            name=candidate.get("name"),
            registration_number=candidate.get("registration_number"),
        )
        candidate_name_key = canonicalize_name(candidate.get("name") or "")
        candidate_registration_key = _normalize_registration_identifier(candidate.get("registration_number"))
        # Resolve against the final payload first. Object identity is not stable
        # across Pydantic validation/copying and previously produced null IDs.
        public_entity_id = (
            entity_lookup.get(identity_key)
            or entity_lookup.get((candidate_registration_key, ""))
            or entity_lookup.get(("", candidate_name_key))
            or candidate.get("entity_id")
        )
        remapped.append({**candidate, "entity_id": public_entity_id})
    return remapped


def _determine_global_graph_status(
    *,
    entities: list[Entity],
    relationships: list[Relationship],
    ambiguity_flags: list[str],
    normalized_unresolved_ambiguities: list[str],
    target_resolution_status: str,
    relationship_resolution_confidence: str,
) -> tuple[str, bool]:
    """State explicitly whether the public graph is full, condensed, or noisy."""

    all_flags = set([*ambiguity_flags, *normalized_unresolved_ambiguities])
    if not entities or not relationships:
        return "no_reliable_graph", False
    if "graph:partial_survivor_only" in all_flags:
        return "partial_noisy_chart", True
    if target_resolution_status in {"ambiguous", "unresolved"} and relationship_resolution_confidence == "low":
        return "partial_noisy_chart", False
    if "graph:connected_subgraph_only" in all_flags:
        return "connected_subgraph_only", True
    return "full_graph", False


def _survivor_context_tokens(
    entities_payload: list[dict[str, Any]],
    relationships_payload: list[dict[str, Any]],
) -> set[str]:
    """Collect short context tokens for survivor-local ambiguity prioritization."""

    stop_tokens = {
        "gmbh",
        "projekt",
        "holding",
        "beteiligungs",
        "beteiligung",
        "partner",
        "consulting",
        "development",
        "group",
        "unternehmen",
    }
    tokens: set[str] = set()
    for entity in entities_payload:
        name = normalize_whitespace(entity.get("name") or "")
        registration_number = normalize_whitespace(entity.get("registration_number") or "")
        if name:
            tokens.add(name.lower())
            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{4,}", name):
                lowered = token.lower()
                if lowered not in stop_tokens and len(lowered) >= 5:
                    tokens.add(lowered)
        if registration_number:
            tokens.add(registration_number.lower())
            tokens.add(_normalize_registration_identifier(registration_number))
    for relationship in relationships_payload:
        for endpoint_key in ("from", "to"):
            endpoint = normalize_whitespace(relationship.get(endpoint_key) or "")
            if not endpoint:
                continue
            tokens.add(endpoint.lower())
            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]{4,}", endpoint):
                lowered = token.lower()
                if lowered not in stop_tokens and len(lowered) >= 5:
                    tokens.add(lowered)
    return {token for token in tokens if token}


def _ambiguity_locality_score(value: str, context_tokens: set[str]) -> tuple[int, int]:
    """Prefer survivor-near ambiguity snippets over global poster noise."""

    normalized = normalize_whitespace(value).lower()
    if not normalized:
        return (0, 0)
    token_hits = sum(1 for token in context_tokens if token and token in normalized)
    exact_name_hits = sum(1 for token in context_tokens if len(token) > 10 and token in normalized)
    return (exact_name_hits, token_hits)


def _prioritize_survivor_local_ambiguities(
    values: list[str],
    *,
    context_tokens: set[str],
    max_items: int = 6,
) -> list[str]:
    """Keep public ambiguity payloads aligned with the surviving subgraph.

    Once the graph is condensed to a survivor-only public view, global poster
    noise becomes actively misleading. We therefore keep survivor-local snippets
    first and only retain a very small fallback sample when nothing local is
    available.
    """

    scored: list[tuple[tuple[int, int], str]] = []
    for value in values:
        score = _ambiguity_locality_score(value, context_tokens)
        scored.append((score, value))
    local = [value for score, value in scored if score[0] > 0 or score[1] >= 2]
    if local:
        return _cap_public_ambiguity_items(local, max_items=max_items)
    return _cap_public_ambiguity_items(values, max_items=min(3, max_items))


def _filter_ambiguity_details_for_survivor_context(
    details: list[dict[str, str]],
    *,
    context_tokens: set[str],
    max_items: int = 8,
) -> list[dict[str, str]]:
    """Trim generic ambiguity details to survivor-relevant examples when possible."""

    prioritized: list[tuple[tuple[int, int], dict[str, str]]] = []
    for detail in details:
        if detail.get("code") == "summary:omitted":
            continue
        prioritized.append((_ambiguity_locality_score(detail.get("message", ""), context_tokens), detail))
    local_details = [detail for score, detail in prioritized if score > (0, 0)]
    kept = local_details[:max_items] if local_details else [detail for _, detail in prioritized[: min(3, max_items)]]
    omitted_count = max(0, len(prioritized) - len(kept))
    if omitted_count:
        kept.append(
            {
                "code": "summary:omitted",
                "message": f"{omitted_count} additional ambiguity snippets omitted from public output.",
            }
        )
    return kept


def _normalize_public_ambiguity_detail_message(value: str, *, code: str | None = None) -> str:
    """Preserve stable ambiguity codes while dropping unreadable chart snippets."""

    normalized = normalize_whitespace(value)
    normalized_code = normalize_whitespace(code or _normalize_ambiguity_message(normalized))
    human_readable_codes = {
        "partnership:liability_not_ownership": (
            "The register states partner liability amounts, not economic ownership percentages; "
            "no ownership percentage was inferred."
        ),
        "ownership:direct_layer_incomplete": (
            "The available document does not establish a complete direct ownership layer."
        ),
        "ownership:ultimate_chain_incomplete": (
            "At least one ultimate ownership path is not established by the available documents."
        ),
        "ownership:upstream_corporate_chain_unresolved": (
            "One or more corporate shareholders require upstream ownership documents."
        ),
    }
    if normalized_code in human_readable_codes:
        return human_readable_codes[normalized_code]
    chart_prefixes = (
        "chart_ambiguous_entity:",
        "chart_ambiguous_edge:",
        "chart_unresolved_percentage:",
        "chart_unresolved_direction:",
        "chart_unsupported_region:",
        "chart_weak_evidence:",
    )
    if not normalized.startswith(chart_prefixes):
        return _normalize_public_ambiguity_snippet(normalized)
    prefix, suffix = normalized.split(":", 1)
    cleaned_suffix = _normalize_public_ambiguity_snippet(
        suffix,
        max_length=max(80, 240 - len(prefix) - 1),
    )
    if not cleaned_suffix:
        return ""
    return f"{prefix}:{cleaned_suffix}"


def _extract_chart_uncertainty_fields(messages: list[str]) -> dict[str, list[str]]:
    """Expose chart-specific uncertainty buckets without leaking whole documents.

    The chart builder emits short region snippets with a stable prefix. We keep
    the full snippets only in dedicated uncertainty buckets so clients do not
    need to parse `ambiguity_flags`, while the generic ambiguity layer can stay
    code-only and compact.
    """

    buckets = {
        "ambiguous_entities": [],
        "ambiguous_edges": [],
        "unresolved_percentages": [],
        "unresolved_directions": [],
        "unsupported_regions": [],
        "weak_evidence_flags": [],
    }
    prefix_map = {
        "chart_ambiguous_entity:": "ambiguous_entities",
        "chart_ambiguous_edge:": "ambiguous_edges",
        "chart_unresolved_percentage:": "unresolved_percentages",
        "chart_unresolved_direction:": "unresolved_directions",
        "chart_unsupported_region:": "unsupported_regions",
        "chart_weak_evidence:": "weak_evidence_flags",
    }
    for message in messages:
        normalized = normalize_whitespace(message)
        for prefix, bucket_name in prefix_map.items():
            if not normalized.startswith(prefix):
                continue
            snippet = _normalize_public_ambiguity_snippet(normalized.split(":", 1)[1])
            if snippet:
                buckets[bucket_name].append(snippet)
            break
    return {
        key: _cap_public_ambiguity_items(values)
        for key, values in buckets.items()
        if values
    }


def _normalize_public_ambiguity_snippet(value: str, *, max_length: int = 240) -> str:
    """Trim oversized OCR fragments so public payloads stay usable and bounded.

    Chart ambiguities often contain corrupted OCR strips that are informative in
    small doses but quickly dominate the response when kept verbatim. We keep a
    representative prefix only and normalize whitespace so clients still see the
    class of failure without receiving page-scale garbage.
    """

    normalized = normalize_whitespace(value)
    if _has_low_signal_ocr_pattern(normalized):
        return ""
    if len(normalized) <= max_length:
        return normalized
    truncated = f"{normalized[: max_length - 1].rstrip()}…"
    return "" if _has_low_signal_ocr_pattern(truncated) else truncated


def _cap_public_ambiguity_items(values: list[str], *, max_items: int = 12) -> list[str]:
    """Expose a bounded sample of ambiguity snippets instead of full OCR noise."""

    normalized_values: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize_public_ambiguity_snippet(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        normalized_values.append(normalized)
    capped = normalized_values[:max_items]
    omitted_count = max(0, len(normalized_values) - len(capped))
    if omitted_count:
        capped.append(f"{omitted_count} additional ambiguity snippets omitted from public output.")
    return capped


def build_fast_chart_partial_output(
    result: FinalUBOResult,
    ambiguities: list[str],
) -> FinalUBOResult:
    """Build a conservative chart-only partial result without full graph analysis.

    Dense organigrams can still overwhelm the full post-processing pipeline even
    after local chart extraction has already decided to stop escalating. This
    fast path preserves deterministic evidence, keeps the response contract
    stable, and skips expensive ownership/UBO reconstruction that is unlikely
    to add trustworthy signal under timeout pressure.
    """

    def _has_plausible_legal_form_tail(value: str) -> bool:
        """Keep only chart legal-entity labels that still end like a legal entity.

        OCR-merged strips often start with a plausible company name and then run
        on into locations, legends, or a second entity. Requiring a legal-form
        tail is a conservative way to keep clean labels while rejecting merged
        and truncated fragments that would otherwise survive deduplication.
        """

        return bool(
            re.search(
                r"(?:gmbh(?:\s*&\s*co\s*kg)?|ag|kg|og|ohg|scsp|privatstiftung|stiftung)(?:\s*\([^)]*\))?[,.]?$",
                normalize_whitespace(value),
                re.I,
            )
            or _condense_legal_form_text(value).endswith("sarl")
        )

    def _is_implausible_chart_blob(value: str) -> bool:
        normalized = normalize_whitespace(value)
        if not normalized:
            return True
        if len(normalized) > 120:
            return True
        if normalized.count("|") >= 2:
            return True
        if "%" in normalized:
            return True
        # Timeline labels and numbered legend entries frequently inherit a
        # legal-form token from nearby OCR, but they should never survive as
        # entities in the public partial graph.
        if re.search(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", normalized):
            return True
        if re.search(r"\b(?:ubo|projekte?\s+in|weitere\s+deu|weitere\s+lux)\b", normalized, re.I):
            return True
        # Role-prefixed and formatting-derived labels belong in chart context,
        # not in the final entity set exposed to clients.
        if re.match(r"^(?:komplement[äa]r:|kommanditist\b|zweitstifterin\b|projekt:)", normalized, re.I):
            return True
        if re.search(r"\bselbst\.?\b", normalized, re.I):
            return True
        if re.search(r"\bkomple\b$", normalized, re.I):
            return True
        # Short generic legal-form stubs are section labels or OCR damage, not
        # resolvable legal entities with ownership meaning.
        if re.fullmatch(r"privatstiftung", normalized, re.I):
            return True
        if re.fullmatch(r"gmbh\s+holding\s+ag", normalized, re.I):
            return True
        if re.fullmatch(r"gmbh\s+schaft\s+mbh", normalized, re.I):
            return True
        legal_form_matches = _count_legal_form_signatures(normalized)
        # Merged strips like "Foo GmbH Bar GmbH" are common chart OCR failures.
        # Rejecting them is safer than inventing a synthetic combined company.
        if legal_form_matches >= 2:
            return True
        # Some merged strips hide a second entity behind a register/location
        # tail even when OCR only preserves one legal-form signature cleanly.
        if re.search(
            r"\b(?:gmbh|ag|kg|scsp|stiftung)\b[\s,;:]+[A-Z0-9][^|]{12,}$",
            normalized,
            re.I,
        ) and not _has_plausible_legal_form_tail(normalized):
            return True
        if re.search(
            r"\b(?:fn|firmenbuch|hrb|hra|uid|stnr|rcs|projekt|partner|weitere|gr[üu]ndung|"
            r"rathausstr|straße|str\.|platz|gebäude)\b",
            normalized,
            re.I,
        ):
            return True
        return False

    def _keep_fast_chart_entity(entity: Entity) -> bool:
        if _is_former_name_parenthetical_artifact(entity.name):
            return False
        if entity.entity_type == "person":
            return not _is_implausible_chart_blob(entity.name)
        if entity.entity_type in {"company", "foundation", "trust"}:
            return not _is_implausible_chart_blob(entity.name) and _has_plausible_legal_form_tail(entity.name)
        return True

    def _resolve_registration_number_collisions(
        entities: list[Entity],
    ) -> tuple[list[Entity], dict[str, str]]:
        """Collapse duplicate register IDs to the most plausible canonical label.

        Register identifiers are usually more stable than chart OCR names. When
        two surviving entities carry the same normalized register number, we keep
        the strongest canonical label and remap weaker variants onto it so the
        public graph does not expose duplicate companies for one register ID.
        """

        groups: defaultdict[str, list[Entity]] = defaultdict(list)
        for entity in entities:
            register_key = _normalize_registration_identifier(entity.registration_number)
            if register_key:
                groups[register_key].append(entity)

        retained_entity_ids = {id(entity) for entity in entities}
        removed_alias_targets: defaultdict[str, set[str]] = defaultdict(set)

        def _collision_score(entity: Entity) -> tuple[int, int, int, int]:
            return (
                0 if _is_former_name_parenthetical_artifact(entity.name) else 1,
                1 if _has_plausible_legal_form_tail(entity.name) else 0,
                1 if entity.registration_number else 0,
                confidence_rank(entity.confidence),
            )

        for collided_entities in groups.values():
            if len(collided_entities) < 2:
                continue
            distinct_labels = {canonicalize_name(entity.name) for entity in collided_entities}
            if len(distinct_labels) < 2:
                continue
            canonical_entity = min(
                collided_entities,
                key=lambda entity: (
                    tuple(-value for value in _collision_score(entity)),
                    -len(normalize_whitespace(entity.name)),
                    canonicalize_name(entity.name),
                    entity.source_document_id or "",
                    entity.entity_id,
                ),
            )
            canonical_name = canonicalize_name(canonical_entity.name)
            for entity in collided_entities:
                entity_name = canonicalize_name(entity.name)
                if entity_name == canonical_name:
                    continue
                retained_entity_ids.discard(id(entity))
                removed_alias_targets[entity_name].add(canonical_entity.name)

        filtered_entities = [
            entity
            for entity in entities
            if id(entity) in retained_entity_ids
        ]
        retained_names = {canonicalize_name(entity.name) for entity in filtered_entities}
        remap_by_name = {
            alias: next(iter(target_names))
            for alias, target_names in removed_alias_targets.items()
            # If an independent legal person still owns the same display name,
            # the relationship endpoint is ambiguous and must not be rewritten
            # to the renamed register collision winner.
            if alias not in retained_names and len(target_names) == 1
        }
        return filtered_entities, remap_by_name

    def _is_materially_noisy_chart_partial(
        unresolved_messages: list[str],
        chart_uncertainty: dict[str, list[str]],
        entities: list[Entity],
        relationships: list[Relationship],
    ) -> bool:
        """Block false certainty when a partial chart is still visibly noisy.

        A heavily pruned chart can collapse to one surviving structural edge
        even though the original graph was unresolved. In that scenario, sparse
        graph shape is not independent evidence and must not upgrade the target
        to resolved.
        """

        weak_evidence_count = len(chart_uncertainty.get("weak_evidence_flags", []))
        unresolved_percentage_count = len(chart_uncertainty.get("unresolved_percentages", []))
        ambiguous_edge_count = len(chart_uncertainty.get("ambiguous_edges", []))
        unresolved_direction_count = len(chart_uncertainty.get("unresolved_directions", []))
        unresolved_code_count = len({_normalize_ambiguity_message(message) for message in unresolved_messages if message})
        graph_sparse = len(relationships) <= 1 or len(entities) <= 2
        timeout_avoidance = "chart_builder:local_partial_timeout_avoidance" in unresolved_messages
        return bool(
            (timeout_avoidance and graph_sparse and unresolved_code_count >= 2)
            or (graph_sparse and unresolved_code_count >= 3)
            or weak_evidence_count >= 3
            or unresolved_percentage_count >= 3
            or ambiguous_edge_count >= 2
            or unresolved_direction_count >= 2
        )

    def _limit_to_surviving_structural_component(
        entities: list[Entity],
        relationships: list[Relationship],
    ) -> tuple[list[Entity], list[Relationship]]:
        """Expose only the connected survivor component in noisy partial charts.

        When a dense chart collapses to one surviving ownership edge, returning
        every disconnected leftover entity from other pages makes the public
        graph look broader and more trustworthy than the evidence supports. In
        that situation we keep only the entities directly connected to the
        surviving structural component and drop unrelated residual branches.
        """

        structural_relationships = [
            relationship
            for relationship in relationships
            if _is_structural_relationship(relationship.relationship_type)
        ]
        if not structural_relationships:
            return entities, relationships

        connected_keys: set[str] = set()
        for relationship in structural_relationships:
            connected_keys.add(canonicalize_name(relationship.from_entity_name))
            connected_keys.add(canonicalize_name(relationship.to_entity_name))

        filtered_entities = [
            entity for entity in entities if canonicalize_name(entity.name) in connected_keys
        ]
        filtered_relationships = [
            relationship
            for relationship in relationships
            if canonicalize_name(relationship.from_entity_name) in connected_keys
            and canonicalize_name(relationship.to_entity_name) in connected_keys
        ]
        return filtered_entities, filtered_relationships

    normalized_entities = [
        _coerce_obvious_chart_entity_type(normalize_person_entity(normalize_entity(entity)))
        for entity in result.entities
        if _keep_fast_chart_entity(entity)
    ]
    normalized_relationships = [normalize_relationship(relationship) for relationship in result.relationships]
    deduped_entities = deduplicate_entities(normalized_entities)
    deduped_relationships = deduplicate_relationships(normalized_relationships)
    merged_entities = merge_entities(deduped_entities) if deduped_entities else []
    merged_entities, remapped_entity_names = _resolve_registration_number_collisions(merged_entities)
    entity_type_by_name = {canonicalize_name(entity.name): entity.entity_type for entity in merged_entities}
    merged_alias_index = build_entity_alias_index(merged_entities)
    filtered_relationships = []
    for relationship in deduped_relationships:
        remapped_from_name = remapped_entity_names.get(
            canonicalize_name(relationship.from_entity_name),
            relationship.from_entity_name,
        )
        remapped_to_name = remapped_entity_names.get(
            canonicalize_name(relationship.to_entity_name),
            relationship.to_entity_name,
        )
        if remapped_from_name != relationship.from_entity_name or remapped_to_name != relationship.to_entity_name:
            relationship = relationship.model_copy(
                update={
                    "from_entity_name": remapped_from_name,
                    "to_entity_name": remapped_to_name,
                }
            )
        # Exact-register rename dedupe can collapse two source labels before
        # the legacy collision pass sees them. Resolve retained source aliases
        # through the multimap and remap only when the endpoint is unique.
        from_alias = resolve_entity_reference(
            relationship.from_entity_name,
            alias_index=merged_alias_index,
        )
        to_alias = resolve_entity_reference(
            relationship.to_entity_name,
            alias_index=merged_alias_index,
        )
        alias_updates: dict[str, str] = {}
        if from_alias is not None:
            alias_updates["from_entity_name"] = from_alias.name
        if to_alias is not None:
            alias_updates["to_entity_name"] = to_alias.name
        if alias_updates:
            relationship = relationship.model_copy(update=alias_updates)
        from_key = canonicalize_name(relationship.from_entity_name)
        to_key = canonicalize_name(relationship.to_entity_name)
        from_type = entity_type_by_name.get(from_key)
        to_type = entity_type_by_name.get(to_key)
        if from_type is None or to_type is None:
            continue
        if relationship.relationship_type == "managing_director_of":
            if from_type != "person" or to_type not in {"company", "foundation", "trust"}:
                continue
        filtered_relationships.append(relationship)
    merged_relationships = merge_relationships(filtered_relationships) if filtered_relationships else []
    target_resolution = None
    structural_targets = [
        canonicalize_name(relationship.to_entity_name)
        for relationship in merged_relationships
        if relationship.relationship_type in STRUCTURAL_RELATIONSHIP_TYPES
    ]
    unresolved_ambiguities = sorted(set(ambiguities))
    chart_uncertainty_fields = _extract_chart_uncertainty_fields(unresolved_ambiguities)
    materially_noisy_partial = _is_materially_noisy_chart_partial(
        unresolved_ambiguities,
        chart_uncertainty_fields,
        merged_entities,
        merged_relationships,
    )
    if materially_noisy_partial:
        merged_entities, merged_relationships = _limit_to_surviving_structural_component(
            merged_entities,
            merged_relationships,
        )
        if merged_relationships and "graph:partial_survivor_only" not in unresolved_ambiguities:
            unresolved_ambiguities.append("graph:partial_survivor_only")
    unique_structural_targets = {target for target in structural_targets if target}
    if len(unique_structural_targets) == 1 and not materially_noisy_partial and len(merged_relationships) > 1:
        target_resolution = resolve_entity_reference(
            next(iter(unique_structural_targets)),
            alias_index=merged_alias_index,
            preferred_types=("company", "foundation", "trust"),
        )
    if target_resolution is None and not materially_noisy_partial:
        target_resolution = resolve_target_entity(merged_entities, merged_relationships)
    ubo_analysis = {
        "target_entity": target_resolution.name if target_resolution is not None else None,
        "methodology_version": "python-ubo-engine-v2",
        "ubo_list": [],
        "ownership_ubos": [],
        "foundation_ubos": [],
        "control_ubos": [],
        "fallback_ubos": [],
        "chains": [],
        "notes": ["Fast chart partial finalization used to avoid worker timeout."],
        "unresolved_ambiguities": unresolved_ambiguities,
        **chart_uncertainty_fields,
    }
    return FinalUBOResult(
        entities=merged_entities,
        relationships=merged_relationships,
        ubo_analysis=UBOAnalysis.model_validate(ubo_analysis),
    )


def build_identity_response_payload(
    entities: list[Entity],
    notes: list[str],
    *,
    supporting_texts: list[str] | None = None,
    public_id_key: bytes | None = None,
) -> dict[str, Any]:
    """Build a privacy-minimized identity-only payload.

    Identity documents need a narrower public shape than ownership graphs. We
    therefore expose only holder/document records and keep provenance fields out
    of the default response entirely, regardless of generic response flags.
    """

    stable_entity_ids = build_stable_entity_ids(
        entities,
        public_id_key=public_id_key,
    )
    shared_identity_evidence = "\n".join(
        normalize_whitespace(text)
        for text in (supporting_texts or [])
        if normalize_whitespace(text)
    )
    identity_ambiguity_flags: list[str] = []

    def _has_suspected_identity_name_noise(value: str) -> bool:
        tokens = [token for token in normalize_whitespace(value).split() if token]
        if len(tokens) < 3:
            return False
        for token in tokens[1:-1]:
            upper = token.upper()
            if len(upper) < 8:
                continue
            if any(char.isdigit() for char in upper):
                return True
            unique_chars = {char for char in upper if char.isalpha()}
            if len(unique_chars) <= 5:
                return True
            if re.search(r"([A-Z]{2,4}).*\1.*\1", upper):
                return True
        return False

    holders = []
    documents = []
    for entity in entities:
        if entity.entity_type == "person":
            holder_evidence = "\n".join(
                snippet
                for snippet in [entity.evidence_text, shared_identity_evidence]
                if normalize_whitespace(snippet)
            )
            holder_name = refine_identity_person_name_from_evidence(entity.name, holder_evidence) or entity.name
            if _has_suspected_identity_name_noise(holder_name):
                identity_ambiguity_flags.append("identity_holder_name:ocr_suspected")
            birth_token = person_birth_token(entity)
            holders.append(
                {
                    "id": stable_entity_ids.get(id(entity), entity.entity_id),
                    "name": holder_name,
                    "canonical_name": canonicalize_name(holder_name),
                    "jurisdiction": entity.jurisdiction,
                    "birth_date": birth_token.replace("_", "-") if birth_token else None,
                    "page": entity.page,
                    "confidence_dimensions": {
                        "factual_confidence": entity.confidence,
                    },
                }
            )
        elif entity.entity_type == "document":
            document_number = entity.registration_number
            if not document_number:
                number_match = re.search(r"\b([A-Z]\d{6,8})\b", entity.name or "")
                document_number = number_match.group(1) if number_match else None
            documents.append(
                {
                    "id": stable_entity_ids.get(id(entity), entity.entity_id),
                    "name": entity.name,
                    "document_number": document_number,
                    "jurisdiction": entity.jurisdiction,
                    "issuing_authority": entity.address,
                    "page": entity.page,
                    "confidence_dimensions": {
                        "factual_confidence": entity.confidence,
                    },
                }
            )
    holders.sort(key=lambda holder: (canonicalize_name(holder["name"]), holder["id"]))
    documents.sort(key=lambda document: (canonicalize_name(document["name"]), document["id"]))
    quality_payload = {
        "confidence": "low" if identity_ambiguity_flags else "high",
        "degraded_mode": False,
        "degraded_reasons": [],
        "evidence_strength": "weak" if identity_ambiguity_flags else "strong",
        "evidence_coverage": "partial" if identity_ambiguity_flags else "complete",
        "ambiguity_flags": sorted(set(identity_ambiguity_flags)),
        "confidence_dimensions": {
            "overall_confidence": "low" if identity_ambiguity_flags else "high",
            "entity_factual_confidence": _aggregate_factual_confidence(
                [entity.confidence for entity in entities]
            ),
            "relationship_factual_confidence": None,
            "ubo_factual_confidence": None,
            "target_resolution_confidence": "low",
            "relationship_endpoint_resolution_confidence": "high",
        },
    }
    graph_payload = _make_graph_payload(
        target_entity_id=None,
        target_resolution_status="unresolved",
        graph_type=None,
        entity_resolution_confidence="high" if holders or documents else "low",
        relationship_resolution_confidence="high",
        target_candidates=[],
        global_graph_status="no_reliable_graph",
        connected_subgraph_only=False,
    )
    return {
        "holders": holders,
        "documents": documents,
        "notes": sorted(set(note for note in notes if note)),
        "graph": graph_payload,
        "quality": quality_payload,
        "confidence": quality_payload["confidence"],
        "degraded_mode": quality_payload["degraded_mode"],
        "evidence_strength": quality_payload["evidence_strength"],
        "evidence_coverage": quality_payload["evidence_coverage"],
        "ambiguity_flags": quality_payload["ambiguity_flags"],
    }


def stable_entity_id_base(entity: Entity) -> str:
    """Return a non-identifying type prefix for the scoped public ID."""

    entity_type = re.sub(r"[^a-z0-9]+", "_", entity.entity_type.lower()).strip("_")
    return f"entity_{entity_type or 'unknown'}"


def stable_entity_signature(entity: Entity) -> str:
    return "|".join(
        [
            entity.entity_type or "",
            canonicalize_name(entity.canonical_name or entity.name),
            canonicalize_name(entity.registration_number or ""),
            person_birth_token(entity) if entity.entity_type == "person" else "",
            canonicalize_name(entity.jurisdiction or ""),
            canonicalize_name(entity.address or ""),
            canonicalize_name(entity.registered_seat or ""),
            canonicalize_name(entity.registered_address or ""),
            entity.source_document_id or "",
            str(entity.page or ""),
            canonicalize_name(entity.evidence_text or ""),
        ]
    )


def build_stable_entity_ids(
    entities: list[Entity],
    *,
    public_id_key: bytes | None = None,
) -> dict[int, str]:
    """Assign opaque IDs that are deterministic only inside one dossier scope.

    Entity signatures necessarily contain identity attributes so relationships
    can resolve the same node regardless of extraction order.  A fresh secret
    key per dossier prevents those attributes from being exposed or checked by
    an offline dictionary attack against the public identifier.
    """

    scope_key = public_id_key or secrets.token_bytes(32)
    by_base: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        by_base[stable_entity_id_base(entity)].append(entity)

    resolved: dict[int, str] = {}
    for base, bucket in by_base.items():
        collision_counts: defaultdict[str, int] = defaultdict(int)
        for entity in sorted(
            bucket,
            key=lambda candidate: (
                stable_entity_signature(candidate),
                canonicalize_name(candidate.entity_id),
            ),
        ):
            signature = stable_entity_signature(entity)
            suffix = hmac.new(
                scope_key,
                signature.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:24]
            collision_counts[suffix] += 1
            occurrence = collision_counts[suffix]
            candidate_id = f"{base}_{suffix}"
            resolved[id(entity)] = candidate_id if occurrence == 1 else f"{candidate_id}_{occurrence}"
    return resolved


def relationship_endpoint_type_preferences(
    relationship_type: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Expose the graph-layer endpoint contract to response assembly callers."""

    return graph_relationship_endpoint_type_preferences(relationship_type)


def stable_relationship_id(
    relationship: Relationship,
    from_entity_id: str | None,
    to_entity_id: str | None,
    *,
    public_id_key: bytes,
) -> str:
    """Return an opaque dossier-scoped ID even for unresolved endpoints."""

    normalized_percent = normalize_ownership_percent(relationship.ownership_percent)
    signature_fields = [
        relationship.relationship_type,
        from_entity_id or canonicalize_name(relationship.from_entity_name),
        to_entity_id or canonicalize_name(relationship.to_entity_name),
        "" if normalized_percent is None else str(normalized_percent),
    ]
    economic_fields = (
        relationship.amount,
        relationship.paid_amount,
        relationship.currency,
        relationship.amount_kind,
    )
    if any(value not in (None, "") for value in economic_fields):
        # Amount-bearing parallel facts need their economics in the signature
        # so reversing input order cannot swap assertions.
        signature_fields.extend("" if value is None else str(value) for value in economic_fields)
    signature = "|".join(signature_fields)
    digest = hmac.new(
        public_id_key,
        signature.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]
    return f"relationship_{relationship.relationship_type}_{digest}"


def maybe_public_field(key: str, value: Any) -> Any:
    """Hide privacy-sensitive response fields unless explicitly enabled."""

    if key == "evidence_text" and not RESPONSE_INCLUDE_EVIDENCE_TEXT:
        return PUBLIC_PROVENANCE_EVIDENCE_TEXT_WITHHELD if value else None
    if key == "legacy_id" and not RESPONSE_INCLUDE_LEGACY_IDS:
        return None
    if key == "source_file" and not RESPONSE_INCLUDE_SOURCE_FILE:
        return PUBLIC_PROVENANCE_SOURCE_FILE_WITHHELD if value else None
    return value


def _materialize_missing_relationship_entities(
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Entity], list[str]]:
    """Add minimal endpoint entities only after graph validation has stabilized.

    Some real register/partnership excerpts yield trustworthy role edges before
    the upstream path emits the matching entity nodes. Materializing those
    endpoints late keeps the graph internally consistent without widening
    earlier noisy extraction stages or persisting any extra source content.
    """

    expanded = list(entities)
    alias_index = build_entity_alias_index(expanded)
    synthetic_counter = 0
    notes: list[str] = []

    def safe_materialization_candidate(name: str, relationship: Relationship) -> bool:
        compact = normalize_whitespace(name)
        if not compact or len(compact) > 100:
            return False
        if relationship.confidence == "low":
            return False
        if re.search(r"\b(?:wird mit|vertritt|eingetragen|geschäftsfall|geschaeftsfall|seite)\b", compact, re.I):
            return False
        if compact.count(" ") > 10:
            return False
        if relationship.relationship_type in ADDRESS_RELATIONSHIP_TYPES - {"registered_seat"}:
            return bool(re.search(r"\d", compact))
        return bool(re.search(r"[A-Za-zÄÖÜäöü]", compact))

    def inherited_evidence_references(relationship: Relationship) -> list[dict[str, Any]]:
        """Carry relationship provenance onto an endpoint derived from that fact."""

        references = [reference.model_dump(mode="json") for reference in relationship.evidence_references]
        if references:
            return references
        return [
            {
                "source_document_id": relationship.source_document_id,
                "source_file": relationship.source_file,
                "page": relationship.page,
                "evidence_text": relationship.evidence_text or None,
                "extraction_method": relationship.extraction_method,
                "provenance_type": "relationship_endpoint_materialization",
            }
        ]

    def append_entity(candidate_name: str, *, preferred_types: tuple[str, ...], relationship: Relationship) -> None:
        nonlocal synthetic_counter, alias_index, expanded
        preferred_alias_index = {
            alias: [entity for entity in candidates if entity.entity_type in preferred_types]
            for alias, candidates in alias_index.items()
        }
        if resolve_entity_reference(
            candidate_name,
            alias_index=preferred_alias_index,
            preferred_types=preferred_types,
        ):
            return
        existing_entity = resolve_entity_reference(candidate_name, alias_index=alias_index)
        if existing_entity is not None:
            # Never manufacture a second entity with another type merely to make
            # an invalid role edge resolve. The graph validator owns that choice.
            notes.append(
                f"Skipped {relationship.relationship_type} endpoint materialization because an entity of type "
                f"{existing_entity.entity_type} already resolves to that endpoint."
            )
            return
        if not safe_materialization_candidate(candidate_name, relationship):
            notes.append(f"Skipped weak endpoint materialization for '{normalize_whitespace(candidate_name)}'")
            return

        if preferred_types == ("address",):
            entity_type = "address"
        else:
            inferred_type = infer_entity_type_from_name(candidate_name)
            if relationship.relationship_type in STRICT_ENDPOINT_RELATIONSHIP_TYPES and inferred_type not in preferred_types:
                notes.append(
                    f"Skipped {relationship.relationship_type} endpoint materialization because its inferred type "
                    f"{inferred_type} violates the endpoint contract."
                )
                return
            entity_type = inferred_type if inferred_type in preferred_types else preferred_types[0]

        synthetic_counter += 1
        evidence_text = relationship.evidence_text or ""
        evidence_references = inherited_evidence_references(relationship)
        if entity_type == "address":
            payload = {
                "entity_id": f"synthetic-address-{synthetic_counter}",
                "entity_type": "address",
                "name": normalize_whitespace(candidate_name),
                "canonical_name": canonicalize_name(candidate_name),
                "jurisdiction": None,
                "registration_number": None,
                "address": normalize_whitespace(candidate_name),
                "source_file": relationship.source_file,
                "source_document_id": relationship.source_document_id,
                "page": relationship.page,
                "evidence_text": evidence_text,
                "extraction_method": relationship.extraction_method,
                "evidence_references": evidence_references,
                "confidence": relationship.confidence,
            }
            expanded.append(Entity.model_validate(payload))
        else:
            materialized = build_parser_entity(
                name=candidate_name,
                evidence_text=evidence_text,
                source_file=relationship.source_file,
                page=relationship.page,
                entity_type=entity_type,
                confidence=relationship.confidence,
                source_document_id=relationship.source_document_id,
                extraction_method=relationship.extraction_method,
            )
            materialized_payload = materialized.model_dump()
            materialized_payload["evidence_references"] = evidence_references
            expanded.append(Entity.model_validate(materialized_payload))
        alias_index = build_entity_alias_index(expanded)

    for relationship in relationships:
        source_types, target_types = relationship_endpoint_type_preferences(relationship.relationship_type)
        append_entity(relationship.from_entity_name, preferred_types=source_types, relationship=relationship)
        append_entity(relationship.to_entity_name, preferred_types=target_types, relationship=relationship)

    return expanded, sorted(set(notes))


def _is_organigram_like_document(segments: list[Any], relationships: list[Relationship]) -> bool:
    """Detect chart-style outputs conservatively before graph condensation.

    The chart PDFs that regress most often flatten many box labels and arrow
    captions into free text. That noise later explodes into role edges unless we
    treat the result as a focused ownership diagram rather than a generic
    register extract.
    """

    text = normalize_whitespace(" ".join(segment.text for segment in segments if getattr(segment, "text", "")))
    lowered = text.lower()
    if any(
        marker in lowered
        for marker in (
            "organigram",
            "ownership structure",
            "group structure",
            "struktur",
            "owners / partners",
            "unterbeteiligungen",
        )
    ):
        return True

    # Dense register tables contain both ownership and role edges by design.
    # Preserve them when the Austrian table identifies its two capital columns.
    if re.search(r"\bgesellschafter(?:/in)?\s+stammeinlage\s+hierauf\s+geleistet\b", lowered):
        return False

    relationship_types = {relationship.relationship_type for relationship in relationships}
    ownership_edge_count = sum(1 for relationship in relationships if relationship.relationship_type == "owns")
    managerial_edge_count = sum(
        1
        for relationship in relationships
        if relationship.relationship_type in {"managing_director_of", "director_of", "foundation_board_member_of"}
    )
    return ownership_edge_count >= 3 and managerial_edge_count >= 3 and "owns" in relationship_types


def _organigram_filename_tokens(segments: list[Any]) -> set[str]:
    """Extract meaningful filename tokens for chart target bias.

    Chart PDFs often carry the group name in the filename even when the diagram
    text is noisy or the extracted ownership edges are incomplete.
    """

    tokens: set[str] = set()
    stopwords = {
        "organigram",
        "organigramm",
        "structure",
        "chart",
        "ownership",
        "owners",
        "partners",
        "struktur",
        "holding",
        "overview",
        "diagram",
        "pdf",
    }
    for segment in segments:
        source_file = getattr(segment, "source_file", "") or ""
        stem = Path(source_file).stem.lower()
        for token in re.findall(r"[a-z0-9]{4,}", stem):
            if token not in stopwords:
                tokens.add(token)
    return tokens


def _resolve_organigram_focus_target(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list[Any],
) -> Entity | None:
    """Prefer the terminal operating company inside a chart ownership chain.

    Generic target resolution is intentionally broad, but organigrams need a
    narrower bias toward the economically relevant sink in the ownership graph.
    Without this step, a side branch or governance-heavy vehicle can dominate
    the score even when the chart clearly centers a downstream operating group.
    """

    company_entities = {
        canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type == "company"
    }
    if not company_entities:
        return None

    incoming: defaultdict[str, list[Relationship]] = defaultdict(list)
    outgoing: defaultdict[str, list[Relationship]] = defaultdict(list)
    incident_relationships: defaultdict[str, int] = defaultdict(int)
    for relationship in relationships:
        if relationship.relationship_type != "owns":
            source_key = canonicalize_name(relationship.from_entity_name)
            target_key = canonicalize_name(relationship.to_entity_name)
            if source_key in company_entities:
                incident_relationships[source_key] += 1
            if target_key in company_entities:
                incident_relationships[target_key] += 1
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        if source_key in company_entities:
            outgoing[source_key].append(relationship)
            incident_relationships[source_key] += 1
        if target_key in company_entities:
            incoming[target_key].append(relationship)
            incident_relationships[target_key] += 1

    depth_cache: dict[str, int] = {}

    def longest_upstream_depth(candidate_key: str, seen: set[str]) -> int:
        if candidate_key in depth_cache:
            return depth_cache[candidate_key]
        if candidate_key in seen:
            return 0
        parents = [canonicalize_name(relationship.from_entity_name) for relationship in incoming.get(candidate_key, [])]
        if not parents:
            depth_cache[candidate_key] = 0
            return 0
        company_parents = [parent for parent in parents if parent in company_entities]
        if not company_parents:
            depth_cache[candidate_key] = 0
            return 0
        depth = 1 + max(longest_upstream_depth(parent, {candidate_key, *seen}) for parent in company_parents)
        depth_cache[candidate_key] = depth
        return depth

    filename_tokens = _organigram_filename_tokens(segments)
    candidates = [key for key in company_entities if incoming.get(key) or incident_relationships.get(key)]
    if not candidates:
        return None

    ranked_candidates = sorted(
        candidates,
        key=lambda key: (
            sum(1 for token in filename_tokens if token in (company_entities[key].name or "").lower()),
            longest_upstream_depth(key, set()),
            not outgoing.get(key),
            sum(
                normalize_ownership_percent(relationship.ownership_percent) or 0.0
                for relationship in incoming.get(key, [])
            ),
            incident_relationships.get(key, 0),
            len(incoming.get(key, [])),
            company_entities[key].registration_number is not None,
            len(company_entities[key].evidence_text or ""),
        ),
        reverse=True,
    )
    return company_entities[ranked_candidates[0]]


def _condense_organigram_graph(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list[Any],
) -> tuple[list[Entity], list[Relationship], str | None]:
    """Keep the primary ownership component for chart-like documents.

    Organigrams often contain several side branches and many management labels.
    The frontend becomes unreadable if we return every disconnected branch. For
    chart documents we therefore keep the ownership component around the chosen
    focus target and only retain role/address edges that directly support that
    component.
    """

    focus_target = _resolve_organigram_focus_target(entities, relationships, segments) or resolve_target_entity(entities, relationships)
    if focus_target is None:
        return entities, relationships, None

    entity_lookup = {
        canonicalize_name(entity.name): entity
        for entity in entities
    }
    focus_core_keys: set[str] = {canonicalize_name(focus_target.name)}
    queue = [canonicalize_name(focus_target.name)]
    ownership_types = {"owns", "controls", "shareholder_of"}
    role_types = {
        "managing_director_of",
        "director_of",
        "foundation_board_member_of",
        "founder_of_foundation",
        "beneficiary_of_foundation",
        "supervisory_board_member_of",
        "general_partner_of",
        "limited_partner_of",
        "registered_at",
    }

    while queue:
        current_key = queue.pop()
        for relationship in relationships:
            if relationship.relationship_type not in ownership_types:
                continue
            source_key = canonicalize_name(relationship.from_entity_name)
            target_key = canonicalize_name(relationship.to_entity_name)
            if current_key not in {source_key, target_key}:
                continue
            for neighbor_key in (source_key, target_key):
                neighbor = entity_lookup.get(neighbor_key)
                if neighbor is None or neighbor.entity_type not in {"company", "foundation", "trust"}:
                    continue
                if neighbor_key not in focus_core_keys:
                    focus_core_keys.add(neighbor_key)
                    queue.append(neighbor_key)

    all_ownership_core_keys: set[str] = set()
    for relationship in relationships:
        if relationship.relationship_type not in ownership_types:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        if source_key in entity_lookup and entity_lookup[source_key].entity_type in {"company", "foundation", "trust"}:
            all_ownership_core_keys.add(source_key)
        if target_key in entity_lookup and entity_lookup[target_key].entity_type in {"company", "foundation", "trust"}:
            all_ownership_core_keys.add(target_key)

    focused_ownership_count = sum(
        1
        for relationship in relationships
        if relationship.relationship_type in ownership_types
        and canonicalize_name(relationship.from_entity_name) in focus_core_keys
        and canonicalize_name(relationship.to_entity_name) in focus_core_keys
    )
    use_focus_component = focused_ownership_count >= 2 and len(focus_core_keys) >= 4
    core_keys = focus_core_keys if use_focus_component else (all_ownership_core_keys or focus_core_keys)
    ownership_target_keys = {
        canonicalize_name(relationship.to_entity_name)
        for relationship in relationships
        if relationship.relationship_type in ownership_types
        and canonicalize_name(relationship.to_entity_name) in core_keys
    }

    retained_relationships: list[Relationship] = []
    retained_keys: set[str] = set(core_keys)
    focus_key = canonicalize_name(focus_target.name)
    for relationship in relationships:
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        if relationship.relationship_type in ownership_types:
            if source_key in core_keys and target_key in core_keys:
                retained_relationships.append(relationship)
                retained_keys.update([source_key, target_key])
            continue
        if relationship.relationship_type in {
            "foundation_board_member_of",
            "founder_of_foundation",
            "beneficiary_of_foundation",
            "supervisory_board_member_of",
        } and target_key in core_keys:
            retained_relationships.append(relationship)
            retained_keys.update([source_key, target_key])
            continue
        if relationship.relationship_type in {"managing_director_of", "director_of", "general_partner_of", "limited_partner_of"} and target_key in ownership_target_keys:
            retained_relationships.append(relationship)
            retained_keys.update([source_key, target_key])
            continue
        if relationship.relationship_type in {"managing_director_of", "director_of", "registered_at"} and (
            source_key == focus_key or target_key == focus_key
        ):
            retained_relationships.append(relationship)
            retained_keys.update([source_key, target_key])
            continue
        if relationship.relationship_type == "registered_at" and source_key in ownership_target_keys:
            retained_relationships.append(relationship)
            retained_keys.update([source_key, target_key])

    trimmed_relationships: list[Relationship] = []
    role_limits = {
        "managing_director_of": 2,
        "director_of": 2,
        "foundation_board_member_of": 3,
        "registered_at": 1,
    }
    seen_role_slots: defaultdict[tuple[str, str], int] = defaultdict(int)
    for relationship in retained_relationships:
        limit = role_limits.get(relationship.relationship_type)
        if limit is None:
            trimmed_relationships.append(relationship)
            continue
        slot_key = (
            relationship.relationship_type,
            canonicalize_name(relationship.to_entity_name),
        )
        if seen_role_slots[slot_key] >= limit:
            continue
        seen_role_slots[slot_key] += 1
        trimmed_relationships.append(relationship)
    retained_relationships = trimmed_relationships

    retained_keys = {
        canonicalize_name(name)
        for relationship in retained_relationships
        for name in (relationship.from_entity_name, relationship.to_entity_name)
    }
    retained_entities = [
        entity
        for entity in entities
        if canonicalize_name(entity.name) in retained_keys
    ]
    retained_company_keys = {
        canonicalize_name(entity.name)
        for entity in retained_entities
        if entity.entity_type in {"company", "foundation", "trust"}
    }
    if retained_relationships:
        # Keep a limited set of standalone legal entities visible for chart-like
        # documents. This preserves recognition breadth without inventing weak
        # edges or forcing the frontend to infer structural connectivity.
        supplemental_company_entities = [
            entity
            for entity in entities
            if entity.entity_type in {"company", "foundation", "trust"}
            and canonicalize_name(entity.name) not in retained_company_keys
            and confidence_rank(entity.confidence) >= confidence_rank("medium")
        ]
        supplemental_company_entities.sort(
            key=lambda entity: (
                -confidence_rank(entity.confidence),
                0 if entity.registration_number else 1,
                0 if entity.address else 1,
                entity.page if entity.page is not None else 10_000,
                canonicalize_name(entity.name),
            )
        )
        supplemental_slots = max(0, 12 - len(retained_company_keys))
        if supplemental_slots:
            retained_entities.extend(supplemental_company_entities[:supplemental_slots])
    filename_hinted_target = any(token in (focus_target.name or "").lower() for token in _organigram_filename_tokens(segments))
    if not retained_relationships:
        return entities, relationships, focus_target.name
    return retained_entities, retained_relationships, focus_target.name if (use_focus_component or filename_hinted_target) else None


def _assess_organigram_graph_quality(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list[Any],
    *,
    focus_target_name: str | None,
) -> list[str]:
    """Flag chart reconstructions that remain too thin to look complete.

    Large ownership charts are the easiest place for the backend to return a
    visually clean but weakly supported graph. We therefore add explicit
    ambiguity markers when the retained chart component lacks a meaningful
    ownership chain or when the selected focus target is only weakly anchored.
    """

    if not _is_organigram_like_document(segments, relationships):
        return []

    ownership_relationships = [
        relationship for relationship in relationships if relationship.relationship_type == "owns"
    ]
    structural_relationships = [
        relationship for relationship in relationships if _is_structural_relationship(relationship.relationship_type)
    ]
    company_entities = [entity for entity in entities if entity.entity_type in {"company", "foundation", "trust"}]
    chart_notes: list[str] = []

    if len(structural_relationships) < 2 or len(company_entities) < 2:
        chart_notes.append("chart:graph_sparse")
    if len(ownership_relationships) < 2:
        chart_notes.append("chart:ownership_chain_partial")
    if focus_target_name:
        focus_key = canonicalize_name(focus_target_name)
        if not any(canonicalize_name(relationship.to_entity_name) == focus_key for relationship in structural_relationships):
            chart_notes.append("chart:focus_target_weakly_supported")
    elif ownership_relationships:
        chart_notes.append("chart:focus_target_unresolved")
    return sorted(set(chart_notes))


def build_response_payload(
    result: FinalUBOResult,
    *,
    include_provenance: bool = False,
    public_id_key: bytes | None = None,
) -> dict[str, Any]:
    """Translate internal schema objects to the stable frontend response shape."""

    scope_key = public_id_key or secrets.token_bytes(32)
    stable_entity_ids = build_stable_entity_ids(
        result.entities,
        public_id_key=scope_key,
    )
    alias_index = build_entity_alias_index(result.entities)
    target_resolution = resolve_target_entity_detailed(result.entities, result.relationships)
    target_entity = target_resolution.entity
    normalized_unresolved_ambiguities = sorted(
        set(_normalize_ambiguity_message(message) for message in result.ubo_analysis.unresolved_ambiguities if message)
    )
    public_chart_target_blocked = (
        "Fast chart partial finalization used to avoid worker timeout." in result.ubo_analysis.notes
        and (
            (
                "chart_builder:local_partial_timeout_avoidance" in result.ubo_analysis.unresolved_ambiguities
                and (len(result.relationships) <= 1 or len(result.entities) <= 2)
                and len(normalized_unresolved_ambiguities) >= 2
            )
            or (
                (len(result.relationships) <= 1 or len(result.entities) <= 2)
                and len(normalized_unresolved_ambiguities) >= 3
            )
            or len(result.ubo_analysis.weak_evidence_flags) >= 2
            or len(result.ubo_analysis.unresolved_percentages) >= 2
            or len(result.ubo_analysis.ambiguous_edges) >= 1
            or len(result.ubo_analysis.unresolved_directions) >= 1
        )
    )
    if public_chart_target_blocked:
        target_resolution = TargetResolutionResult(
            entity=None,
            status="ambiguous",
            candidates=[],
            reason="noisy_chart_partial",
        )
        target_entity = None
    noisy_chart_survivor_edge = (
        "Fast chart partial finalization used to avoid worker timeout." in result.ubo_analysis.notes
        and target_resolution.status != "resolved"
        and sum(1 for relationship in result.relationships if _is_structural_relationship(relationship.relationship_type)) == 1
        and (
            bool(result.ubo_analysis.weak_evidence_flags)
            or bool(result.ubo_analysis.unresolved_percentages)
            or bool(result.ubo_analysis.ambiguous_edges)
            or bool(result.ubo_analysis.unresolved_directions)
        )
    )
    if result.ubo_analysis.target_entity:
        explicit_target = resolve_entity_reference_detailed(
            result.ubo_analysis.target_entity,
            alias_index=alias_index,
            preferred_types=("company", "foundation", "trust"),
        )
        if not public_chart_target_blocked:
            target_entity = explicit_target.entity or target_entity
    ambiguity_flags: list[str] = []
    if target_resolution.status != "resolved":
        ambiguity_flags.append(f"target_entity:{target_resolution.status}")

    def entity_provenance(entity: Entity) -> str:
        if str(entity.entity_id).startswith("synthetic-"):
            return "repaired"
        return "source"

    entities_payload = [
        {
            "id": stable_entity_ids.get(id(entity), entity.entity_id),
            "type": entity.entity_type,
            "name": entity.name,
            "display_name": entity.name,
            "canonical_name": entity.canonical_name,
            "jurisdiction": entity.jurisdiction,
            "registration_number": entity.registration_number,
            "address": entity.address,
            "registered_seat": entity.registered_seat,
            "registered_address": entity.registered_address,
            "status": entity.status,
            "status_details": _public_status_details(
                entity.status_details,
                parent_fact=entity,
                include_provenance=include_provenance,
            ),
            "source_document_id": entity.source_document_id,
            "source_file": maybe_public_field(
                "source_file",
                Path(entity.source_file).name if entity.source_file else None,
            ),
            "page": entity.page,
            "evidence_text": maybe_public_field(
                "evidence_text",
                _bounded_public_evidence(entity.evidence_text),
            ),
            "extraction_method": entity.extraction_method,
            "evidence_references": _public_evidence_references(entity, include_provenance=include_provenance),
            "confidence": entity.confidence,
            "confidence_dimensions": {
                "factual_confidence": entity.confidence,
            },
            "provenance": entity_provenance(entity),
            "ambiguity_flags": [],
            "legacy_id": maybe_public_field("legacy_id", entity.entity_id),
        }
        for entity in result.entities
    ]

    relationships_payload = []
    relationship_resolution_statuses: list[str] = []
    for relationship in result.relationships:
        source_types, target_types = relationship_endpoint_type_preferences(relationship.relationship_type)
        from_resolution = resolve_entity_reference_detailed(
            relationship.from_entity_name,
            alias_index=alias_index,
            preferred_types=source_types,
        )
        to_resolution = resolve_entity_reference_detailed(
            relationship.to_entity_name,
            alias_index=alias_index,
            preferred_types=target_types,
        )
        from_entity = from_resolution.entity
        to_entity = to_resolution.entity
        from_entity_id = stable_entity_ids.get(id(from_entity)) if from_entity else None
        to_entity_id = stable_entity_ids.get(id(to_entity)) if to_entity else None
        relationship_ambiguities: list[str] = []
        if from_resolution.status != "resolved":
            relationship_ambiguities.append(f"from:{from_resolution.status}")
        if to_resolution.status != "resolved":
            relationship_ambiguities.append(f"to:{to_resolution.status}")
        resolution_status = _relationship_resolution_status(from_resolution.status, to_resolution.status)
        resolution_confidence = _resolution_confidence_from_statuses(
            [from_resolution.status, to_resolution.status],
        )
        if relationship_ambiguities:
            ambiguity_flags.append(
                f"relationship:{relationship.relationship_type}:{normalize_relationship_endpoint_name(relationship.from_entity_name)}->{normalize_relationship_endpoint_name(relationship.to_entity_name)}"
            )
        provenance = "source"
        if relationship.ownership_percent is not None and "%" not in (relationship.evidence_text or ""):
            provenance = "inferred"
        elif from_entity is None or to_entity is None:
            provenance = "repaired"
        if noisy_chart_survivor_edge and _is_structural_relationship(relationship.relationship_type):
            relationship_ambiguities.append("chart:noisy_partial_survivor")
            resolution_status = "ambiguous"
            resolution_confidence = "low"
            provenance = "partial_noisy_chart_survivor"
        relationship_resolution_statuses.append(resolution_status)
        relationships_payload.append(
            {
                "id": stable_relationship_id(
                    relationship,
                    from_entity_id,
                    to_entity_id,
                    public_id_key=scope_key,
                ),
                "from": from_entity.name if from_entity else relationship.from_entity_name,
                "to": to_entity.name if to_entity else relationship.to_entity_name,
                "from_entity_id": from_entity_id,
                "to_entity_id": to_entity_id,
                "type": relationship.relationship_type,
                "ownership_percent": relationship.ownership_percent,
                "ownership_basis": relationship.ownership_basis,
                "amount": relationship.amount,
                "paid_amount": relationship.paid_amount,
                "currency": relationship.currency,
                "amount_kind": relationship.amount_kind,
                "source_document_id": relationship.source_document_id,
                "source_file": maybe_public_field(
                    "source_file",
                    Path(relationship.source_file).name if relationship.source_file else None,
                ),
                "page": relationship.page,
                "evidence_text": maybe_public_field(
                    "evidence_text",
                    _bounded_public_evidence(relationship.evidence_text),
                ),
                "extraction_method": relationship.extraction_method,
                "evidence_references": _public_evidence_references(
                    relationship,
                    include_provenance=include_provenance,
                ),
                "confidence": relationship.confidence,
                "resolution_status": resolution_status,
                "resolution_confidence": resolution_confidence,
                "confidence_dimensions": {
                    "factual_confidence": relationship.confidence,
                    "endpoint_resolution_confidence": resolution_confidence,
                },
                "is_structural": _is_structural_relationship(relationship.relationship_type),
                "category": _relationship_category(relationship.relationship_type),
                "provenance": provenance,
                "ambiguity_flags": relationship_ambiguities,
                "legacy_id": maybe_public_field("legacy_id", relationship.relationship_id),
            }
        )

    ubo_analysis_payload = result.ubo_analysis.model_dump(mode="json")
    for list_key in (
        "ambiguous_entities",
        "ambiguous_edges",
        "unresolved_percentages",
        "unresolved_directions",
        "unsupported_regions",
        "weak_evidence_flags",
    ):
        ubo_analysis_payload[list_key] = _cap_public_ambiguity_items(ubo_analysis_payload.get(list_key, []))
    resolved_target_entity_id = stable_entity_ids.get(id(target_entity)) if target_entity is not None else None
    ubo_analysis_payload["target_entity_id"] = resolved_target_entity_id

    def _attach_ubo_entity_id(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enriched_items: list[dict[str, Any]] = []
        for item in items:
            person_name = item.get("person_name") or ""
            resolution = resolve_entity_reference_detailed(
                person_name,
                alias_index=alias_index,
                preferred_types=("person",),
            )
            resolved_entity = resolution.entity
            enriched_items.append(
                {
                    **item,
                    "ubo_entity_id": stable_entity_ids.get(id(resolved_entity)) if resolved_entity is not None else None,
                    "confidence_dimensions": {
                        "factual_confidence": item.get("confidence"),
                        "person_endpoint_resolution_confidence": _resolution_confidence_from_statuses(
                            [resolution.status],
                        ),
                    },
                }
            )
        return enriched_items

    for list_key in (
        "ubo_list",
        "ownership_ubos",
        "foundation_ubos",
        "control_ubos",
        "fallback_ubos",
        "fallback_candidates",
    ):
        ubo_analysis_payload[list_key] = _attach_ubo_entity_id(ubo_analysis_payload.get(list_key, []))

    ambiguity_details = _build_ambiguity_details(result.ubo_analysis.unresolved_ambiguities)
    high_conf_entities = sum(1 for entity in result.entities if entity.confidence == "high")
    high_conf_relationships = sum(1 for relationship in result.relationships if relationship.confidence == "high")
    ubo_resolution_status = result.ubo_analysis.ubo_resolution_status
    legacy_fallback_only = bool(result.ubo_analysis.fallback_ubos) and not (
        result.ubo_analysis.ownership_ubos
        or result.ubo_analysis.foundation_ubos
        or result.ubo_analysis.control_ubos
    )
    if legacy_fallback_only:
        # Older stored results may still contain finalized manager fallbacks.
        # Preserve their conservative warning semantics without producing this
        # representation for any new extraction.
        ambiguity_flags.append("ubo:fallback_only")
    if ubo_resolution_status == "fallback_candidate":
        ambiguity_flags.append("ubo:fallback_candidate")
    confidence = "high"
    evidence_strength = "strong"
    evidence_coverage = "complete"
    informational_ambiguity_codes = {
        "partnership:liability_not_ownership",
        "ownership:direct_layer_incomplete",
        "ownership:ultimate_chain_incomplete",
        "ownership:upstream_corporate_chain_unresolved",
        "ubo:fallback_candidate",
    }
    material_ambiguity_flags = {
        *ambiguity_flags,
        *normalized_unresolved_ambiguities,
    } - informational_ambiguity_codes
    if legacy_fallback_only:
        confidence = "low"
        evidence_strength = "weak"
        evidence_coverage = "partial"
    elif ubo_resolution_status in {
        "partial",
        "unresolved",
        "fallback_candidate",
        "historical_only",
    }:
        confidence = "medium" if not material_ambiguity_flags else "low"
        evidence_strength = "moderate" if not material_ambiguity_flags else "weak"
        evidence_coverage = "partial"
    elif material_ambiguity_flags:
        confidence = "low"
        evidence_strength = "weak"
        evidence_coverage = "partial" if (result.entities or result.relationships) else "minimal"
    elif not result.relationships or not high_conf_relationships:
        confidence = "medium"
        evidence_strength = "moderate"
        evidence_coverage = "partial"
    elif high_conf_entities < max(1, len(result.entities) // 2):
        confidence = "medium"
        evidence_strength = "moderate"

    quality_payload = {
        "confidence": confidence,
        "degraded_mode": False,
        "degraded_reasons": [],
        "evidence_strength": evidence_strength,
        "evidence_coverage": evidence_coverage,
        "ambiguity_flags": sorted(set([*ambiguity_flags, *normalized_unresolved_ambiguities])),
    }
    ubo_analysis_payload["unresolved_ambiguities"] = normalized_unresolved_ambiguities
    if ambiguity_details:
        ubo_analysis_payload["ambiguity_details"] = ambiguity_details
    entity_resolution_confidence = _resolution_confidence_from_statuses(
        [target_resolution.status],
    )
    relationship_resolution_confidence = _resolution_confidence_from_statuses(
        relationship_resolution_statuses,
    )
    entity_factual_confidence = _aggregate_factual_confidence(
        [entity.confidence for entity in result.entities]
    )
    relationship_factual_confidence = _aggregate_factual_confidence(
        [relationship.confidence for relationship in result.relationships]
    )
    structural_relationship_factual_confidence = _aggregate_factual_confidence(
        [
            relationship.confidence
            for relationship in result.relationships
            if _is_structural_relationship(relationship.relationship_type)
        ]
    )
    ubo_factual_confidence = _aggregate_factual_confidence(
        [ubo.confidence for ubo in result.ubo_analysis.ubo_list]
    )
    quality_payload["confidence_dimensions"] = {
        "overall_confidence": confidence,
        "entity_factual_confidence": entity_factual_confidence,
        "relationship_factual_confidence": relationship_factual_confidence,
        "ubo_factual_confidence": ubo_factual_confidence,
        "target_resolution_confidence": entity_resolution_confidence,
        "relationship_endpoint_resolution_confidence": relationship_resolution_confidence,
    }
    target_candidates = _remap_target_candidates_to_public_entities(
        _build_target_candidates(result.entities, result.relationships, stable_entity_ids),
        entities_payload,
    )
    global_graph_status, connected_subgraph_only = _determine_global_graph_status(
        entities=result.entities,
        relationships=result.relationships,
        ambiguity_flags=ambiguity_flags,
        normalized_unresolved_ambiguities=normalized_unresolved_ambiguities,
        target_resolution_status=target_resolution.status,
        relationship_resolution_confidence=relationship_resolution_confidence,
    )
    if global_graph_status == "partial_noisy_chart" and connected_subgraph_only:
        survivor_context = _survivor_context_tokens(entities_payload, relationships_payload)
        for list_key in (
            "ambiguous_entities",
            "ambiguous_edges",
            "unresolved_percentages",
            "unresolved_directions",
            "unsupported_regions",
            "weak_evidence_flags",
        ):
            if ubo_analysis_payload.get(list_key):
                ubo_analysis_payload[list_key] = _prioritize_survivor_local_ambiguities(
                    ubo_analysis_payload[list_key],
                    context_tokens=survivor_context,
                )
        ambiguity_details = _filter_ambiguity_details_for_survivor_context(
            ambiguity_details,
            context_tokens=survivor_context,
        )
    if ambiguity_details:
        ubo_analysis_payload["ambiguity_details"] = ambiguity_details
    graph_payload = _make_graph_payload(
        target_entity_id=resolved_target_entity_id,
        target_resolution_status=target_resolution.status,
        graph_type=_infer_graph_type(result.entities, result.relationships, target_entity),
        entity_resolution_confidence=entity_resolution_confidence,
        relationship_resolution_confidence=relationship_resolution_confidence,
        target_candidates=target_candidates,
        global_graph_status=global_graph_status,
        connected_subgraph_only=connected_subgraph_only,
    )
    graph_payload["confidence_dimensions"].update(
        {
            "target_entity_factual_confidence": target_entity.confidence if target_entity is not None else None,
            "structural_relationship_factual_confidence": structural_relationship_factual_confidence,
        }
    )
    return {
        "entities": entities_payload,
        "relationships": relationships_payload,
        "ubo_analysis": ubo_analysis_payload,
        "graph": graph_payload,
        "quality": quality_payload,
        "confidence": quality_payload["confidence"],
        "degraded_mode": quality_payload["degraded_mode"],
        "evidence_strength": quality_payload["evidence_strength"],
        "evidence_coverage": quality_payload["evidence_coverage"],
        "ambiguity_flags": quality_payload["ambiguity_flags"],
    }


def post_process_final_output(
    result: FinalUBOResult,
    segments: list[Any],
    ambiguities: list[str],
    *,
    historical: bool | None = None,
    historical_source_document_ids: set[str] | None = None,
) -> FinalUBOResult:
    """Finalize raw extraction output into the stable API response model."""

    normalized_entities = ensure_address_entities(
        [normalize_person_entity(normalize_entity(entity)) for entity in result.entities]
    )
    structure_kind = target_structure_kind(normalized_entities, result.relationships, segments)
    partnership_relationships, partnership_notes = extract_partnership_role_relationships(
        segments,
        normalized_entities,
        result.relationships,
    )
    li_table_ambiguities: list[str] = []
    parse_liechtenstein_ownerships(segments, ambiguities=li_table_ambiguities)
    if li_table_ambiguities:
        ambiguities = sorted(set([*ambiguities, *li_table_ambiguities]))
    li_table_fail_closed = bool(li_table_ambiguities)
    capital_result = share_capital_parser.extract_share_capital_details(segments)
    contribution_entries = share_capital_parser.extract_shareholder_contributions_details(segments)
    if li_table_fail_closed:
        # Do not reinterpret an explicitly ambiguous LI grid through generic
        # positional or extracted-evidence fallbacks.
        capital_result = share_capital_parser.ShareCapitalExtraction(
            amount=None,
            evidence_text=None,
            source_kind=None,
            decision_trace=(),
        )
        contribution_entries = []
    if structure_kind == "partnership":
        if contribution_entries or capital_result.amount is not None:
            log_event(
                logging.INFO,
                "Suppressed ownership percentage derivation for partnership-style register excerpt",
                step="share_capital_parse",
                status="suppressed",
            )
        capital_result = share_capital_parser.ShareCapitalExtraction(
            amount=None,
            evidence_text=None,
            source_kind=None,
            decision_trace=(),
        )
        contribution_entries = []
    if (
        not li_table_fail_closed
        and structure_kind != "partnership"
        and (capital_result.amount is None or not contribution_entries)
    ):
        fallback_segments = build_parser_fallback_segments(result, ambiguities)
        if fallback_segments:
            if capital_result.amount is None:
                fallback_capital = share_capital_parser.extract_share_capital_details(fallback_segments)
                if fallback_capital.amount is not None:
                    capital_result = fallback_capital
                    log_event(
                        logging.INFO,
                        "Capital recovered from an extracted-evidence fallback.",
                        step="share_capital_parse",
                        status="fallback",
                    )
            if not contribution_entries:
                contribution_entries = share_capital_parser.extract_shareholder_contributions_details(fallback_segments)
                if contribution_entries:
                    log_event(
                        logging.INFO,
                        (
                            f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                            "from extracted evidence fallback"
                        ),
                        step="shareholder_parse",
                        status="fallback",
                    )
    if not li_table_fail_closed and structure_kind != "partnership" and not contribution_entries:
        contribution_entries = share_capital_parser.coerce_contribution_entries(
            recover_contributions_from_extracted_evidence(result, ambiguities)
        )
        if contribution_entries:
            log_event(
                logging.INFO,
                (
                    f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                    "from LLM evidence fallback"
                ),
                step="shareholder_parse",
                status="fallback",
            )
    share_percentage_decisions = share_capital_parser.compute_share_percentage_decisions(
        capital_result.amount,
        contribution_entries,
        capital_currency=capital_result.currency,
    )
    share_capital = share_capital_parser.decimal_to_float(capital_result.amount)
    capital_evidence = capital_result.evidence_text
    contributions = [share_capital_parser.contribution_to_public_dict(entry) for entry in contribution_entries]
    if share_capital is None and contributions:
        derived_capital, derived_evidence = derive_share_capital_from_contributions(contributions)
        if derived_capital is not None:
            share_capital = derived_capital
            capital_evidence = derived_evidence
            share_percentage_decisions = share_capital_parser.compute_share_percentage_decisions(
                share_capital,
                contribution_entries,
                capital_currency=(contribution_entries[0].currency if contribution_entries else None),
            )
            log_event(
                logging.INFO,
                "Capital derived from reconciled explicit shareholder contributions.",
                step="share_capital_parse",
                status="fallback",
            )
    if capital_result.amount is not None:
        capital_msg = (
            "Capital recognized via sum-line fallback"
            if capital_result.source_kind == "fallback_sum_line"
            else "Capital recognized via labeled document line"
        )
        log_event(
            logging.INFO,
            f"{capital_msg}.",
            step="share_capital_parse",
            status="ok",
        )
    elif any(
        share_capital_parser.is_total_line(normalize_whitespace(line))
        for segment in segments
        for line in segment.text.splitlines()
    ):
        log_event(
            logging.INFO,
            "Capital fallback candidates found but no plausible amount selected",
            step="share_capital_parse",
            status="fallback",
        )
    if contribution_entries:
        log_event(
            logging.INFO,
            f"Structured shareholder extraction produced {len(contribution_entries)} contribution candidates",
            step="shareholder_parse",
            status="ok",
        )
    if share_percentage_decisions:
        document_count = sum(
            1 for decision in share_percentage_decisions.values() if decision.source_kind == "document_explicit"
        )
        computed_count = sum(
            1 for decision in share_percentage_decisions.values() if decision.source_kind == "computed"
        )
        log_event(
            logging.INFO,
            f"Ownership percentage decisions resolved {document_count} document values and {computed_count} computed values",
            step="ownership_percent",
            status="ok",
        )
    if partnership_notes:
        ambiguities = [*ambiguities, *partnership_notes]
    filtered_relationships = filter_irrelevant_relationships(
        [*result.relationships, *partnership_relationships],
        normalized_entities,
    )
    scoped_segments: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for segment in segments:
        scope = contribution_source_scope(
            {
                "source_document_id": getattr(segment, "source_document_id", None),
                "source_file": getattr(segment, "source_file", None),
            }
        )
        if scope is not None:
            scoped_segments[scope].append(segment)
    share_capital_by_scope: dict[tuple[str, str], tuple[float, str | None]] = {}
    capital_reference_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    if len(scoped_segments) > 1:
        # Exact-registration grouping may combine several dated excerpts of
        # the same company. Re-derive each denominator inside its own document
        # boundary so one filing's capital cannot alter another filing's edge.
        for scope, source_segments in scoped_segments.items():
            scoped_capital = share_capital_parser.extract_share_capital_details(source_segments)
            scoped_amount = share_capital_parser.decimal_to_float(scoped_capital.amount)
            if scoped_amount is not None:
                share_capital_by_scope[scope] = (scoped_amount, scoped_capital.currency)
                capital_reference_by_scope[scope] = {
                    "source_document_id": scoped_capital.source_document_id,
                    "source_file": scoped_capital.source_file,
                    "page": scoped_capital.page,
                    "evidence_text": scoped_capital.evidence_text,
                    "extraction_method": scoped_capital.extraction_method,
                    "provenance_type": "share_capital_denominator",
                }
    capital_reference = (
        {
            "source_document_id": capital_result.source_document_id,
            "source_file": capital_result.source_file,
            "page": capital_result.page,
            "evidence_text": capital_result.evidence_text,
            "extraction_method": capital_result.extraction_method,
            "provenance_type": "share_capital_denominator",
        }
        if capital_result.amount is not None and capital_result.evidence_text
        else None
    )
    capital_relationships = apply_share_capital_relationship_updates(
        filtered_relationships,
        normalized_entities,
        share_capital,
        contributions,
        structure_kind=structure_kind,
        capital_currency=(
            capital_result.currency
            or (contribution_entries[0].currency if contribution_entries else None)
        ),
        share_capital_by_scope=share_capital_by_scope or None,
        capital_reference=capital_reference,
        capital_reference_by_scope=capital_reference_by_scope or None,
        require_capital_provenance=any(
            getattr(segment, "source_document_id", None) for segment in segments
        ),
    )

    # A grouped target can contain a formation deed and a current register.
    # Build the public graph from every assertion, but derive the current UBO
    # graph independently before document-level facts can be semantically
    # merged. Evidence-reference union proves corroboration of the relation,
    # not that a historical percentage is current.
    historical_source_ids = historical_source_document_ids or set()
    if historical_source_ids:
        current_segments = [
            segment
            for segment in segments
            if getattr(segment, "source_document_id", None)
            and getattr(segment, "source_document_id", None) not in historical_source_ids
        ]
        current_capital_result = share_capital_parser.extract_share_capital_details(
            current_segments
        )
        current_contribution_entries = (
            share_capital_parser.extract_shareholder_contributions_details(
                current_segments
            )
        )
        current_contributions = [
            share_capital_parser.contribution_to_public_dict(entry)
            for entry in current_contribution_entries
        ]
        current_share_capital = share_capital_parser.decimal_to_float(
            current_capital_result.amount
        )
        current_capital_evidence = current_capital_result.evidence_text
        if current_share_capital is None and current_contributions:
            current_share_capital, current_capital_evidence = (
                derive_share_capital_from_contributions(current_contributions)
            )
        current_filtered_relationships = [
            relationship
            for relationship in filtered_relationships
            if _relationship_has_current_material_source(
                relationship,
                historical_source_ids,
            )
        ]
        current_scope_capital = {
            scope: value
            for scope, value in share_capital_by_scope.items()
            if scope[0] != "document" or scope[1] not in historical_source_ids
        }
        current_scope_references = {
            scope: value
            for scope, value in capital_reference_by_scope.items()
            if scope[0] != "document" or scope[1] not in historical_source_ids
        }
        current_capital_reference = (
            {
                "source_document_id": current_capital_result.source_document_id,
                "source_file": current_capital_result.source_file,
                "page": current_capital_result.page,
                "evidence_text": current_capital_result.evidence_text,
                "extraction_method": current_capital_result.extraction_method,
                "provenance_type": "share_capital_denominator",
            }
            if current_capital_result.amount is not None
            and current_capital_result.evidence_text
            else None
        )
        current_capital_relationships = apply_share_capital_relationship_updates(
            current_filtered_relationships,
            normalized_entities,
            current_share_capital,
            current_contributions,
            structure_kind=structure_kind,
            capital_currency=(
                current_capital_result.currency
                or (
                    current_contribution_entries[0].currency
                    if current_contribution_entries
                    else None
                )
            ),
            share_capital_by_scope=current_scope_capital or None,
            capital_reference=current_capital_reference,
            capital_reference_by_scope=current_scope_references or None,
            require_capital_provenance=True,
        )
    else:
        current_capital_relationships = capital_relationships
        current_contributions = contributions
        current_share_capital = share_capital
        current_capital_evidence = capital_evidence

    repaired_relationships, repaired_relationship_keys = repair_relationship_targets(
        normalized_entities,
        capital_relationships,
        share_capital=share_capital,
        contributions=contributions,
    )
    normalized_relationships, normalization_notes = normalize_ownership_graph(
        normalized_entities,
        repaired_relationships,
        share_capital=share_capital,
        contributions=contributions,
        repaired_relationship_keys=repaired_relationship_keys,
    )
    validated_relationships, validation_notes = validate_relationship_graph(
        normalized_entities,
        normalized_relationships,
    )
    if historical_source_ids:
        current_repaired_relationships, current_repaired_keys = repair_relationship_targets(
            normalized_entities,
            current_capital_relationships,
            share_capital=current_share_capital,
            contributions=current_contributions,
        )
        current_normalized_relationships, current_normalization_notes = (
            normalize_ownership_graph(
                normalized_entities,
                current_repaired_relationships,
                share_capital=current_share_capital,
                contributions=current_contributions,
                repaired_relationship_keys=current_repaired_keys,
            )
        )
        current_validated_relationships, current_validation_notes = (
            validate_relationship_graph(
                normalized_entities,
                current_normalized_relationships,
            )
        )
        current_ubo_relationships = merge_relationships(
            deduplicate_relationships(current_validated_relationships)
        )
    else:
        current_normalization_notes = normalization_notes
        current_validation_notes = validation_notes
        current_ubo_relationships = []
    deduped_entities, dedupe_notes = deduplicate_entities_with_notes(normalized_entities)
    deduped_relationships = deduplicate_relationships(validated_relationships)
    merged_entities = merge_entities(deduped_entities)
    merged_relationships = merge_relationships(deduped_relationships)
    merged_entities, materialization_notes = _materialize_missing_relationship_entities(merged_entities, merged_relationships)
    merged_entities.sort(
        key=lambda entity: (
            entity.entity_type,
            canonicalize_name(entity.name),
            entity.registration_number or "",
            entity.address or "",
        )
    )
    merged_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            normalize_relationship_endpoint_name(relationship.to_entity_name),
            normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
            relationship.amount if relationship.amount is not None else -1.0,
            relationship.paid_amount if relationship.paid_amount is not None else -1.0,
            relationship.currency or "",
            relationship.amount_kind or "",
            relationship.source_document_id or "",
        )
    )
    chart_target_name: str | None = None
    if _is_organigram_like_document(segments, merged_relationships):
        original_entity_count = len(merged_entities)
        original_relationship_count = len(merged_relationships)
        merged_entities, merged_relationships, chart_target_name = _condense_organigram_graph(
            merged_entities,
            merged_relationships,
            segments,
        )
        if len(merged_entities) < original_entity_count or len(merged_relationships) < original_relationship_count:
            ambiguities = [*ambiguities, "graph:connected_subgraph_only"]
    ubo_ambiguities = [
        *ambiguities,
        *current_normalization_notes,
        *current_validation_notes,
        *dedupe_notes,
        *materialization_notes,
    ]
    historical_semantics = (
        historical
        if historical is not None
        else is_formation_document(segments, classification=True)
    )
    if not historical_source_ids:
        current_ubo_relationships = merged_relationships
    ubo_analysis = build_ubo_analysis(
        merged_entities,
        current_ubo_relationships,
        current_share_capital,
        current_capital_evidence,
        ubo_ambiguities,
        # Prefer the routing decision because grouped dossiers can contain a
        # formation deed alongside a current register excerpt for the same
        # target.  Direct callers retain a conservative title-context fallback
        # that does not mistake a later filing-history mention for the document
        # currently being analysed.
        historical=historical_semantics,
        not_applicable=False,
    )
    if _partnership_liability_only_not_applicable(
        structure_kind,
        current_ubo_relationships,
        ubo_analysis,
    ):
        ubo_analysis = build_ubo_analysis(
            merged_entities,
            current_ubo_relationships,
            current_share_capital,
            current_capital_evidence,
            ubo_ambiguities,
            historical=historical_semantics,
            not_applicable=True,
        )
    chart_quality_notes = _assess_organigram_graph_quality(
        merged_entities,
        merged_relationships,
        segments,
        focus_target_name=chart_target_name,
    )
    ubo_notes = list(ubo_analysis.notes)
    ubo_notes.extend(current_normalization_notes)
    ubo_notes.extend(current_validation_notes)
    ubo_notes.extend(
        build_ownership_consistency_notes(
            merged_entities,
            current_ubo_relationships,
            share_capital=current_share_capital,
            contributions=current_contributions,
        )
    )
    if sorted(set(ubo_notes)) != list(ubo_analysis.notes):
        ubo_analysis = ubo_analysis.model_copy(
            update={"notes": sorted(set(note for note in ubo_notes if note))}
        )
    if chart_quality_notes:
        unresolved_ambiguities = sorted(set([*ubo_analysis.unresolved_ambiguities, *chart_quality_notes]))
        ubo_analysis = ubo_analysis.model_copy(update={"unresolved_ambiguities": unresolved_ambiguities})
    chart_uncertainty_fields = _extract_chart_uncertainty_fields(ubo_analysis.unresolved_ambiguities)
    if chart_uncertainty_fields:
        ubo_analysis = ubo_analysis.model_copy(update=chart_uncertainty_fields)
    if chart_target_name and ubo_analysis.target_entity != chart_target_name:
        ubo_analysis = ubo_analysis.model_copy(update={"target_entity": chart_target_name})
    return FinalUBOResult(
        entities=merged_entities,
        relationships=merged_relationships,
        ubo_analysis=ubo_analysis,
    )
