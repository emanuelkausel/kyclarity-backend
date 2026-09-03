"""Read-only Firmenakte integration for the explicit Austrian registry check."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib

from config.runtime import AT_REGISTRY_MAX_SOURCE_AGE_SECONDS
from domain.source_provenance import (
    AvailabilityStatus,
    ComparisonType,
    Contradiction,
    EscalationCategory,
    Materiality,
    ResolutionStatus,
    SourceAuthority,
    SourceCategory,
    SourceEnvironment,
    SourceIdentity,
    SourceAuthorityReference,
    SourceObservation,
    SourceSnapshot,
    TemporalRelationship,
    compare_snapshots,
)
from services.registry.firmenakte_client import (
    FirmenakteClient,
    FirmenakteConfigurationError,
    FirmenakteInputError,
    normalize_firmenakte_lookup_fnr,
)
from services.registry.firmenakte_mapper import firmenakte_source_identity
from services.registry.matching import (
    firmenakte_legal_form_equivalent,
    normalize_company_name,
    normalize_firmenakte_legal_form,
    normalize_legal_form,
    normalize_location,
    normalize_registration_number,
)
from services.registry.schemas import ExtractedCompanyData, FieldComparison, RegistryCheckResult, RegistryCompanyData


_FIELD_TO_ATTRIBUTE = {
    "company.registration_number": "registration_number",
    "company.name": "company_name",
    "company.legal_form": "legal_form",
    "company.status": "status",
    "company.registered_address": "address",
}


def _stable_id(*parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:20]
    return f"registry-check:{digest}"


def _normalize_submitted_registration_number(value: str) -> str:
    """Canonicalize valid evidence while retaining comparable malformed OCR text."""

    try:
        return normalize_firmenakte_lookup_fnr(value)
    except FirmenakteInputError:
        # A non-empty malformed display value must remain an observation. The
        # sentinel is impossible for a canonical provider FNR and therefore
        # yields a deterministic mismatch without treating OCR noise as truth.
        return normalize_registration_number(value) or "invalid_registration_number"


def unavailable_firmenakte_snapshot(
    failure_classification: str,
    *,
    retrieved_at: datetime | None = None,
) -> SourceSnapshot:
    """Build a safe failure result without fabricating provider observations."""

    timestamp = retrieved_at or datetime.now(timezone.utc)
    return SourceSnapshot(
        snapshot_id=_stable_id("firmenakte", timestamp.isoformat(), failure_classification),
        source=firmenakte_source_identity(),
        subject_entity_reference="firmenakte-registry-check",
        retrieved_at=timestamp,
        availability=AvailabilityStatus.UNAVAILABLE,
        failure_classification=failure_classification,
    )


def _submitted_snapshot(extracted: ExtractedCompanyData, *, retrieved_at: datetime) -> SourceSnapshot:
    """Represent submitted facts as immutable observations solely for comparison."""

    source = SourceIdentity(
        source_id="registry-check-submitted-facts",
        category=SourceCategory.DETERMINISTIC_PARSER,
        provider_name="KYClarity submitted facts",
        authority=SourceAuthority.DERIVED,
        retrieval_method="request_payload",
        environment=SourceEnvironment.PRODUCTION,
    )
    candidates = (
        # Document evidence can be OCR-malformed. Preserve its display value;
        # the evidence normalizer falls back safely without weakening strict
        # provider-path validation of the separate lookup input.
        ("company.registration_number", extracted.registration_number, _normalize_submitted_registration_number),
        ("company.name", extracted.company_name, normalize_company_name),
        ("company.legal_form", extracted.legal_form, normalize_legal_form),
        ("company.status", extracted.status, lambda value: " ".join(value.lower().split())),
        ("company.registered_address", extracted.address or extracted.seat, normalize_location),
    )
    observations: list[SourceObservation] = []
    for field, display_value, normalizer in candidates:
        if not display_value or not display_value.strip():
            continue
        normalized_value = normalizer(display_value)
        if not normalized_value:
            continue
        observations.append(
            SourceObservation(
                observation_id=_stable_id("submitted", field, normalized_value),
                normalized_field=field,
                normalized_value=normalized_value,
                display_value=display_value.strip(),
                source=source,
                retrieved_at=retrieved_at,
                extraction_method="deterministic_request_mapping",
                entity_match_confidence=1.0,
            )
        )
    return SourceSnapshot(
        snapshot_id=_stable_id("submitted", retrieved_at.isoformat(), *(item.observation_id for item in observations)),
        source=source,
        subject_entity_reference="registry-check-request",
        retrieved_at=retrieved_at,
        observations=tuple(observations),
    )


def _registry_company(snapshot: SourceSnapshot) -> RegistryCompanyData | None:
    values = {item.normalized_field: item.display_value for item in snapshot.observations}
    company_name = values.get("company.name")
    if not company_name:
        return None
    return RegistryCompanyData(
        company_name=company_name,
        registration_number=values.get("company.registration_number"),
        legal_form=values.get("company.legal_form"),
        address=values.get("company.registered_address"),
        status=values.get("company.status"),
    )


def _legacy_comparisons(
    extracted: ExtractedCompanyData,
    snapshot: SourceSnapshot,
    contradictions: tuple[Contradiction, ...],
) -> list[FieldComparison]:
    """Retain the old comparison shape without suggesting a winning value."""

    provider_values = {item.normalized_field: item.display_value for item in snapshot.observations}
    submitted_values = {
        "company.registration_number": extracted.registration_number,
        "company.name": extracted.company_name,
        "company.legal_form": extracted.legal_form,
        "company.status": extracted.status,
        "company.registered_address": extracted.address or extracted.seat,
    }
    results: list[FieldComparison] = []
    for contradiction in contradictions:
        field = contradiction.normalized_field
        if field not in _FIELD_TO_ATTRIBUTE:
            continue
        left = submitted_values[field]
        right = provider_values.get(field)
        if contradiction.comparison_type == "agreement":
            status = "confirmed"
        elif contradiction.comparison_type == "missing_from_one_source":
            status = "missing_in_extraction" if not left else "missing_in_registry"
        else:
            status = "mismatch"
        results.append(
            FieldComparison(
                field_name=_FIELD_TO_ATTRIBUTE[field],
                extracted_value=left,
                registry_value=right,
                status=status,
            )
        )
    return results


def _stale_contradictions(snapshot: SourceSnapshot) -> tuple[Contradiction, ...]:
    """Classify an old provider crawl time using an explicit bounded policy."""

    if snapshot.effective_at is None or AT_REGISTRY_MAX_SOURCE_AGE_SECONDS <= 0:
        return ()
    age_seconds = (snapshot.retrieved_at - snapshot.effective_at).total_seconds()
    if age_seconds <= AT_REGISTRY_MAX_SOURCE_AGE_SECONDS:
        return ()
    return tuple(
        Contradiction(
            normalized_field=item.normalized_field,
            observation_references=(item.observation_id,),
            source_authorities=(
                SourceAuthorityReference(source_id=item.source.source_id, authority=item.source.authority),
            ),
            comparison_type=ComparisonType.STALE_OBSERVATION,
            materiality=Materiality.REVIEW,
            temporal_relationship=TemporalRelationship.UNKNOWN,
            resolution_status=ResolutionStatus.UNRESOLVED,
            reason_code="provider_crawl_exceeds_configured_age",
            recommended_escalation=EscalationCategory.MANUAL_REVIEW,
        )
        for item in snapshot.observations
    )


def reconcile_firmenakte_snapshot(
    extracted: ExtractedCompanyData,
    snapshot: SourceSnapshot,
    *,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
) -> RegistryCheckResult:
    """Compare sources deterministically and never choose a winning value."""

    if snapshot.availability == AvailabilityStatus.UNAVAILABLE:
        return RegistryCheckResult(
            overall_status="insufficient_data",
            confidence_score=0.0,
            registry_check_available=False,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
            notes=["Firmenakte registry source was unavailable."],
            source_snapshot=snapshot.model_dump(mode="json"),
        )
    submitted = _submitted_snapshot(extracted, retrieved_at=snapshot.retrieved_at)
    comparison_snapshot = snapshot
    if extracted.legal_form:
        # The provider's normalized code and display text are alternatives.
        # Canonicalize only the comparison copy when either agrees, retaining
        # the original immutable provider snapshot and public display value.
        observations = tuple(
            item.model_copy(
                update={"normalized_value": normalize_firmenakte_legal_form(extracted.legal_form)}
            )
            if item.normalized_field == "company.legal_form"
            and firmenakte_legal_form_equivalent(
                extracted.legal_form, item.normalized_value, item.display_value
            )
            else item
            for item in snapshot.observations
        )
        comparison_snapshot = snapshot.model_copy(update={"observations": observations})
    comparison_contradictions = compare_snapshots((submitted, comparison_snapshot))
    contradictions = comparison_contradictions + _stale_contradictions(snapshot)
    comparisons = _legacy_comparisons(extracted, snapshot, comparison_contradictions)
    types = {item.comparison_type for item in contradictions}
    if "value_mismatch" in types or "identity_ambiguity" in types or "incomparable_values" in types:
        overall_status = "mismatch_found"
    elif contradictions and types == {"agreement"}:
        overall_status = "verified"
    elif "agreement" in types:
        overall_status = "partially_verified"
    else:
        overall_status = "insufficient_data"
    return RegistryCheckResult(
        overall_status=overall_status,
        confidence_score=1.0,
        registry_check_available=True,
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
        matched_record=_registry_company(snapshot),
        field_comparisons=comparisons,
        # Deliberately empty: a commercial provider never wins automatically.
        suggested_enrichments={},
        notes=["Firmenakte observations are a read-only commercial-source cross-check."],
        source_snapshot=snapshot.model_dump(mode="json"),
        contradictions=tuple(item.model_dump(mode="json") for item in contradictions),
    )


async def run_firmenakte_registry_check(
    extracted: ExtractedCompanyData,
    client: FirmenakteClient | None,
    *,
    lookup_registration_number: str | None = None,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
) -> RegistryCheckResult:
    """Run one exact-FNR lookup with controlled configuration and input failures."""

    if client is None:
        return reconcile_firmenakte_snapshot(
            extracted,
            unavailable_firmenakte_snapshot("not_configured"),
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
    lookup_value = (
        lookup_registration_number
        if lookup_registration_number is not None
        else extracted.registration_number
    )
    try:
        registration_number = normalize_firmenakte_lookup_fnr(lookup_value or "")
    except FirmenakteInputError:
        return reconcile_firmenakte_snapshot(
            extracted,
            unavailable_firmenakte_snapshot("invalid_response"),
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
    try:
        lookup = await client.lookup_company(registration_number)
    except FirmenakteConfigurationError:
        return reconcile_firmenakte_snapshot(
            extracted,
            unavailable_firmenakte_snapshot("not_configured"),
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
    return reconcile_firmenakte_snapshot(
        extracted,
        lookup.snapshot,
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
    )
