"""Final post-processing and response assembly helpers.

The backend keeps extraction, normalization, and API serialization separate so
privacy decisions and graph truth maintenance stay deterministic and auditable.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

from schemas import Entity, FinalUBOResult, Relationship


def _core():
    from services import backend_service as core

    return core


def stable_entity_id_base(entity: Entity) -> str:
    """Build a deterministic, human-readable base identifier for response payloads."""

    core = _core()

    entity_type = entity.entity_type
    if entity_type == "person":
        person_name = core.strip_person_birth_details(core.strip_person_titles(entity.name))
        person_slug = core.slugify_identifier(person_name or entity.canonical_name or entity.name)
        birth_token = (
            core.extract_embedded_date(entity.name)
            or core.extract_embedded_date(entity.canonical_name)
            or core.extract_embedded_date(entity.evidence_text)
        )
        return f"person_{person_slug}_{birth_token}" if birth_token else f"person_{person_slug}"
    if entity_type == "company":
        return f"company_{core.slugify_identifier(entity.canonical_name or entity.name)}"
    if entity_type == "address":
        return f"address_{core.slugify_identifier(entity.canonical_name or entity.name or entity.address)}"
    if entity_type == "government_body":
        return f"government_body_{core.slugify_identifier(entity.canonical_name or entity.name)}"
    if entity_type == "document":
        return f"document_{core.slugify_identifier(entity.canonical_name or entity.name)}"
    return f"{entity_type}_{core.slugify_identifier(entity.canonical_name or entity.name)}"


def stable_entity_signature(entity: Entity) -> str:
    core = _core()

    return "|".join(
        [
            entity.entity_type or "",
            core.canonicalize_name(entity.canonical_name or entity.name),
            core.canonicalize_name(entity.registration_number or ""),
            core.extract_embedded_date(entity.name) or core.extract_embedded_date(entity.canonical_name) or "",
            core.canonicalize_name(entity.address or ""),
            core.canonicalize_name(entity.evidence_text or ""),
        ]
    )


def build_stable_entity_ids(entities: list[Entity]) -> dict[int, str]:
    """Assign deterministic response IDs without relying on extraction order."""

    by_base: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        by_base[stable_entity_id_base(entity)].append(entity)

    resolved: dict[int, str] = {}
    for base, bucket in by_base.items():
        if len(bucket) == 1:
            resolved[id(bucket[0])] = base
            continue
        for entity in sorted(bucket, key=stable_entity_signature):
            signature = stable_entity_signature(entity)
            suffix = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:8]
            resolved[id(entity)] = f"{base}_{suffix}"
    return resolved


def entity_resolution_aliases(entity: Entity) -> set[str]:
    core = _core()

    aliases = {
        core.canonicalize_name(entity.name),
        core.canonicalize_name(entity.canonical_name),
        core.normalize_relationship_endpoint_name(entity.name),
    }
    if entity.entity_type == "person":
        stripped_name = core.strip_person_birth_details(core.strip_person_titles(entity.name))
        stripped_canonical = core.strip_person_birth_details(core.strip_person_titles(entity.canonical_name))
        aliases.add(core.canonicalize_name(stripped_name))
        aliases.add(core.canonicalize_name(stripped_canonical))
    if entity.entity_type == "company":
        aliases.add(core.normalize_company_suffixes(core.canonicalize_name(entity.name)))
        aliases.add(core.normalize_company_suffixes(core.canonicalize_name(entity.canonical_name)))
        if entity.registration_number:
            aliases.add(core.canonicalize_name(entity.registration_number))
    if entity.address:
        aliases.add(core.canonicalize_name(entity.address))
    return {alias for alias in aliases if alias}


def build_entity_alias_index(entities: list[Entity]) -> dict[str, list[Entity]]:
    alias_index: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        for alias in entity_resolution_aliases(entity):
            alias_index[alias].append(entity)
    return dict(alias_index)


def resolve_entity_reference(
    name: str,
    *,
    alias_index: dict[str, list[Entity]],
    preferred_types: tuple[str, ...] = (),
) -> Entity | None:
    core = _core()

    candidates: list[Entity] = []
    seen_keys: set[int] = set()
    normalized_name = core.canonicalize_name(name)
    stripped_name = core.canonicalize_name(core.strip_person_birth_details(core.strip_person_titles(name)))
    normalized_company_name = core.normalize_company_suffixes(normalized_name)
    reference_registration = core.extract_registration_number(name or "")
    lookup_keys = [
        normalized_name,
        core.normalize_relationship_endpoint_name(name),
        stripped_name,
        normalized_company_name,
        core.canonicalize_name(reference_registration or ""),
    ]
    for key in lookup_keys:
        if not key:
            continue
        for entity in alias_index.get(key, []):
            dedupe_key = id(entity)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            candidates.append(entity)
    if not candidates:
        return None

    preferred_rank = {entity_type: index for index, entity_type in enumerate(preferred_types)}
    candidates.sort(
        key=lambda entity: (
            preferred_rank.get(entity.entity_type, len(preferred_types)),
            reference_registration is None
            or core.canonicalize_name(entity.registration_number or "") != core.canonicalize_name(reference_registration),
            core.canonicalize_name(entity.name) != normalized_name,
            core.canonicalize_name(core.strip_person_birth_details(core.strip_person_titles(entity.name))) != stripped_name,
            core.normalize_company_suffixes(core.canonicalize_name(entity.name)) != normalized_company_name,
            -len(entity.evidence_text or ""),
            -core.confidence_rank(entity.confidence),
            entity.registration_number is None,
        )
    )
    return candidates[0]


def relationship_endpoint_type_preferences(
    relationship_type: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if relationship_type == "registered_at":
        return ("company", "foundation", "trust", "person"), ("address",)
    if relationship_type in {
        "owns",
        "shareholder_of",
        "managing_director_of",
        "director_of",
        "general_partner_of",
        "limited_partner_of",
        "controls",
    }:
        return ("person", "company", "foundation", "trust"), ("company", "foundation", "trust")
    return (
        ("person", "company", "foundation", "trust", "government_body", "document", "address"),
        ("company", "foundation", "trust", "person", "government_body", "document", "address"),
    )


def stable_relationship_id(
    relationship: Relationship,
    from_entity_id: str | None,
    to_entity_id: str | None,
) -> str:
    core = _core()

    signature = "|".join(
        [
            relationship.relationship_type,
            from_entity_id or core.canonicalize_name(relationship.from_entity_name),
            to_entity_id or core.canonicalize_name(relationship.to_entity_name),
            f"{core.normalize_ownership_percent(relationship.ownership_percent) or ''}",
        ]
    )
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:10]
    return f"relationship_{relationship.relationship_type}_{digest}"


def maybe_public_field(key: str, value: Any) -> Any:
    """Hide privacy-sensitive response fields unless explicitly enabled."""

    core = _core()

    if key == "evidence_text" and not core.RESPONSE_INCLUDE_EVIDENCE_TEXT:
        return None
    if key == "legacy_id" and not core.RESPONSE_INCLUDE_LEGACY_IDS:
        return None
    if key == "source_file" and not core.RESPONSE_INCLUDE_SOURCE_FILE:
        return None
    return value


def build_response_payload(result: FinalUBOResult) -> dict[str, Any]:
    """Translate internal schema objects to the stable frontend response shape."""

    core = _core()

    stable_entity_ids = build_stable_entity_ids(result.entities)
    alias_index = build_entity_alias_index(result.entities)
    target_entity = core.resolve_target_entity(result.entities, result.relationships)
    if result.ubo_analysis.target_entity:
        target_entity = (
            resolve_entity_reference(
                result.ubo_analysis.target_entity,
                alias_index=alias_index,
                preferred_types=("company", "foundation", "trust"),
            )
            or target_entity
        )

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
            "source_file": maybe_public_field("source_file", entity.source_file),
            "page": entity.page,
            "evidence_text": maybe_public_field("evidence_text", entity.evidence_text),
            "confidence": entity.confidence,
            "legacy_id": maybe_public_field("legacy_id", entity.entity_id),
        }
        for entity in result.entities
    ]

    relationships_payload = []
    for relationship in result.relationships:
        source_types, target_types = relationship_endpoint_type_preferences(relationship.relationship_type)
        from_entity = resolve_entity_reference(
            relationship.from_entity_name,
            alias_index=alias_index,
            preferred_types=source_types,
        )
        to_entity = resolve_entity_reference(
            relationship.to_entity_name,
            alias_index=alias_index,
            preferred_types=target_types,
        )
        from_entity_id = stable_entity_ids.get(id(from_entity)) if from_entity else None
        to_entity_id = stable_entity_ids.get(id(to_entity)) if to_entity else None
        relationships_payload.append(
            {
                "id": stable_relationship_id(relationship, from_entity_id, to_entity_id),
                "from": relationship.from_entity_name,
                "to": relationship.to_entity_name,
                "from_entity_id": from_entity_id,
                "to_entity_id": to_entity_id,
                "type": relationship.relationship_type,
                "ownership_percent": relationship.ownership_percent,
                "ownership_basis": relationship.ownership_basis,
                "source_file": maybe_public_field("source_file", relationship.source_file),
                "page": relationship.page,
                "evidence_text": maybe_public_field("evidence_text", relationship.evidence_text),
                "confidence": relationship.confidence,
                "legacy_id": maybe_public_field("legacy_id", relationship.relationship_id),
            }
        )

    ubo_analysis_payload = result.ubo_analysis.model_dump(mode="json")
    ubo_analysis_payload["target_entity_id"] = (
        stable_entity_ids.get(id(target_entity)) if target_entity is not None else None
    )

    return {
        "entities": entities_payload,
        "relationships": relationships_payload,
        "ubo_analysis": ubo_analysis_payload,
        "graph": {
            "target_entity_id": stable_entity_ids.get(id(target_entity)) if target_entity is not None else None,
        },
    }


def post_process_final_output(
    result: FinalUBOResult,
    segments: list[Any],
    ambiguities: list[str],
) -> FinalUBOResult:
    """Finalize raw extraction output into the stable API response model."""

    core = _core()

    normalized_entities = core.ensure_address_entities(
        [core.normalize_person_entity(core.normalize_entity(entity)) for entity in result.entities]
    )
    structure_kind = core.target_structure_kind(normalized_entities, result.relationships, segments)
    partnership_relationships, partnership_notes = core.extract_partnership_role_relationships(
        segments,
        normalized_entities,
        result.relationships,
    )
    capital_result = core.share_capital_parser.extract_share_capital_details(segments)
    contribution_entries = core.share_capital_parser.extract_shareholder_contributions_details(segments)
    if structure_kind == "partnership":
        if contribution_entries or capital_result.amount is not None:
            core.log_event(
                core.logging.INFO,
                "Suppressed ownership percentage derivation for partnership-style register excerpt",
                step="share_capital_parse",
                status="suppressed",
            )
        capital_result = core.share_capital_parser.ShareCapitalExtraction(
            amount=None,
            evidence_text=None,
            source_kind=None,
            decision_trace=(),
        )
        contribution_entries = []
    if structure_kind != "partnership" and (capital_result.amount is None or not contribution_entries):
        fallback_segments = core.build_parser_fallback_segments(result, ambiguities)
        if fallback_segments:
            if capital_result.amount is None:
                fallback_capital = core.share_capital_parser.extract_share_capital_details(fallback_segments)
                if fallback_capital.amount is not None:
                    capital_result = fallback_capital
                    core.log_event(
                        core.logging.INFO,
                        f"Capital recovered from extracted evidence fallback: {fallback_capital.evidence_text}",
                        step="share_capital_parse",
                        status="fallback",
                    )
            if not contribution_entries:
                contribution_entries = core.share_capital_parser.extract_shareholder_contributions_details(
                    fallback_segments
                )
                if contribution_entries:
                    core.log_event(
                        core.logging.INFO,
                        (
                            f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                            "from extracted evidence fallback"
                        ),
                        step="shareholder_parse",
                        status="fallback",
                    )
    if structure_kind != "partnership" and not contribution_entries:
        contribution_entries = core.share_capital_parser.coerce_contribution_entries(
            core.recover_contributions_from_extracted_evidence(result, ambiguities)
        )
        if contribution_entries:
            core.log_event(
                core.logging.INFO,
                (
                    f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                    "from LLM evidence fallback"
                ),
                step="shareholder_parse",
                status="fallback",
            )
    share_percentage_decisions = core.share_capital_parser.compute_share_percentage_decisions(
        capital_result.amount, contribution_entries
    )
    share_capital = core.share_capital_parser.decimal_to_float(capital_result.amount)
    capital_evidence = capital_result.evidence_text
    contributions = [
        core.share_capital_parser.contribution_to_public_dict(entry) for entry in contribution_entries
    ]
    if share_capital is None and contributions:
        derived_capital, derived_evidence = core.derive_share_capital_from_contributions(contributions)
        if derived_capital is not None:
            share_capital = derived_capital
            capital_evidence = derived_evidence
            share_percentage_decisions = core.share_capital_parser.compute_share_percentage_decisions(
                share_capital, contribution_entries
            )
            core.log_event(
                core.logging.INFO,
                f"Capital derived from explicit shareholder contribution sum: {derived_evidence}",
                step="share_capital_parse",
                status="fallback",
            )
    if capital_result.amount is not None:
        capital_msg = (
            "Capital recognized via sum-line fallback"
            if capital_result.source_kind == "fallback_sum_line"
            else "Capital recognized via labeled document line"
        )
        core.log_event(
            core.logging.INFO,
            f"{capital_msg}: {capital_result.evidence_text}",
            step="share_capital_parse",
            status="ok",
        )
    elif any(
        core.share_capital_parser.is_total_line(core.normalize_whitespace(line))
        for segment in segments
        for line in segment.text.splitlines()
    ):
        core.log_event(
            core.logging.INFO,
            "Capital fallback candidates found but no plausible amount selected",
            step="share_capital_parse",
            status="fallback",
        )
    if contribution_entries:
        core.log_event(
            core.logging.INFO,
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
        core.log_event(
            core.logging.INFO,
            f"Ownership percentage decisions resolved {document_count} document values and {computed_count} computed values",
            step="ownership_percent",
            status="ok",
        )
    if partnership_notes:
        ambiguities = [*ambiguities, *partnership_notes]
    filtered_relationships = core.filter_irrelevant_relationships(
        [*result.relationships, *partnership_relationships],
        normalized_entities,
    )
    capital_relationships = core.apply_share_capital_relationship_updates(
        filtered_relationships,
        normalized_entities,
        share_capital,
        contributions,
        structure_kind=structure_kind,
    )
    repaired_relationships, repaired_relationship_keys = core.repair_relationship_targets(
        normalized_entities,
        capital_relationships,
        share_capital=share_capital,
        contributions=contributions,
    )
    normalized_relationships, normalization_notes = core.normalize_ownership_graph(
        normalized_entities,
        repaired_relationships,
        share_capital=share_capital,
        contributions=contributions,
        repaired_relationship_keys=repaired_relationship_keys,
    )
    validated_relationships, validation_notes = core.validate_relationship_graph(
        normalized_entities,
        normalized_relationships,
    )
    deduped_entities = core.deduplicate_entities(normalized_entities)
    deduped_relationships = core.deduplicate_relationships(validated_relationships)
    merged_entities = core.merge_entities(deduped_entities)
    merged_relationships = core.merge_relationships(deduped_relationships)
    merged_entities.sort(
        key=lambda entity: (
            entity.entity_type,
            core.canonicalize_name(entity.name),
            entity.registration_number or "",
            entity.address or "",
        )
    )
    merged_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            core.normalize_relationship_endpoint_name(relationship.to_entity_name),
            core.normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
        )
    )
    ubo_analysis = core.build_ubo_analysis(
        merged_entities,
        merged_relationships,
        share_capital,
        capital_evidence,
        [*ambiguities, *normalization_notes, *validation_notes],
    )
    ubo_notes = list(ubo_analysis.notes)
    ubo_notes.extend(normalization_notes)
    ubo_notes.extend(validation_notes)
    ubo_notes.extend(
        core.build_ownership_consistency_notes(
            merged_entities,
            merged_relationships,
            share_capital=share_capital,
            contributions=contributions,
        )
    )
    if sorted(set(ubo_notes)) != list(ubo_analysis.notes):
        ubo_analysis = ubo_analysis.model_copy(
            update={"notes": sorted(set(note for note in ubo_notes if note))}
        )
    return FinalUBOResult(
        entities=merged_entities,
        relationships=merged_relationships,
        ubo_analysis=ubo_analysis,
    )
