"""Deterministic, non-destructive Firmenakte verification for one target company."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

from domain.source_provenance import (
    ComparisonType,
    EscalationCategory,
    Materiality,
    ResolutionStatus,
    SourceSnapshot,
)
from domain.logging_utils import log_event
from services.registry.firmenakte_client import (
    FirmenakteClient,
    FirmenakteInputError,
    normalize_firmenakte_lookup_fnr,
)
from services.registry.firmenakte_integration import (
    reconcile_firmenakte_snapshot,
    unavailable_firmenakte_snapshot,
)
from services.registry.firmenakte_mapper import FIRMENAKTE_SOURCE_ID, map_firmenakte_response
from services.registry.matching import (
    firmenakte_legal_form_equivalent,
    normalize_company_name,
    normalize_location,
)
from services.registry.schemas import ExtractedCompanyData, RegistryCheckResult


AUTOMATIC_RESOLUTION_POLICY_ID = "firmenakte_unique_exact_identity_v1"
MAX_REQUESTS_PER_TARGET = 2
_CLOSED_RESOLUTION_STATUSES = {
    ResolutionStatus.NO_ACTION_REQUIRED.value,
    ResolutionStatus.RESOLVED_BY_POLICY.value,
}


def _facts(extracted: ExtractedCompanyData) -> dict[str, str | None]:
    return {
        "company_name": extracted.company_name,
        "registration_number": extracted.registration_number,
        "legal_form": extracted.legal_form,
        "status": extracted.status,
        "address_or_seat": extracted.address or extracted.seat,
    }


def _candidate_address(candidate: Mapping[str, Any]) -> str | None:
    addresses = candidate.get("addresses")
    if not isinstance(addresses, list) or not addresses or not isinstance(addresses[0], Mapping):
        return None
    address = addresses[0]
    parts = [address.get(key) for key in ("street", "houseNumber", "zipCode", "city", "country")]
    rendered = " ".join(str(value).strip() for value in parts if isinstance(value, str) and value.strip())
    return rendered or None


def _candidate_conflicts(extracted: ExtractedCompanyData, candidate: Mapping[str, Any]) -> bool:
    legal_form = candidate.get("legalForm")
    if isinstance(legal_form, Mapping):
        provider_forms = (legal_form.get("code"), legal_form.get("text"))
        provider_form_present = any(isinstance(value, str) and value.strip() for value in provider_forms)
        if (
            extracted.legal_form
            and provider_form_present
            and not firmenakte_legal_form_equivalent(extracted.legal_form, *provider_forms)
        ):
            return True
    extracted_location = extracted.seat or extracted.address
    candidate_location = _candidate_address(candidate)
    if extracted_location and candidate_location:
        left = normalize_location(extracted_location)
        right = normalize_location(candidate_location)
        # A seat/city can legitimately be a strict subset of the full address.
        if left != right and left not in right and right not in left:
            return True
    return False


def _unique_exact_candidate(
    extracted: ExtractedCompanyData, candidates: tuple[dict[str, Any], ...]
) -> dict[str, Any] | None:
    expected_name = normalize_company_name(extracted.company_name or "")
    exact = [
        candidate
        for candidate in candidates
        if normalize_company_name(str(candidate.get("name") or "")) == expected_name
        and not _candidate_conflicts(extracted, candidate)
    ]
    return exact[0] if len(exact) == 1 else None


def _source_ids(contradiction: Mapping[str, Any]) -> set[str]:
    """Return only validated provenance source ids; malformed entries fail closed."""

    authorities = contradiction.get("source_authorities")
    if not isinstance(authorities, (list, tuple)) or not authorities:
        return set()
    source_ids: set[str] = set()
    for authority in authorities:
        source_id = (
            authority.get("source_id")
            if isinstance(authority, Mapping)
            else getattr(authority, "source_id", None)
        )
        if not isinstance(source_id, str) or not source_id:
            return set()
        source_ids.add(source_id)
    return source_ids


def _apply_resolution_policies(
    contradictions: tuple[Any, ...], *, identity_resolved: bool
) -> tuple[dict[str, Any], ...]:
    """Apply narrow field and provenance-direction policies to automatic results."""

    updated: list[dict[str, Any]] = []
    for original in contradictions:
        item = (
            original.model_dump(mode="python")
            if hasattr(original, "model_dump")
            else dict(original)
        )
        if identity_resolved and (
            item.get("normalized_field") == "company.registration_number"
            and item.get("comparison_type") == ComparisonType.VALUE_MISMATCH.value
        ):
            item["resolution_status"] = ResolutionStatus.RESOLVED_BY_POLICY.value
            item["reason_code"] = AUTOMATIC_RESOLUTION_POLICY_ID
            item["recommended_escalation"] = EscalationCategory.NONE.value
        elif identity_resolved and (
            item.get("comparison_type") == ComparisonType.MISSING_FROM_ONE_SOURCE.value
            and _source_ids(item) == {FIRMENAKTE_SOURCE_ID}
        ):
            # The document makes no competing assertion. Retain the one-source
            # comparison while marking the provider-only observation as
            # informational rather than verified or automatically corrected.
            item["resolution_status"] = ResolutionStatus.NO_ACTION_REQUIRED.value
            item["materiality"] = Materiality.INFORMATIONAL.value
            item["reason_code"] = "provider_only_observation"
            item["recommended_escalation"] = EscalationCategory.NONE.value
        updated.append(item)
    return tuple(updated)


def _has_open_contradiction(contradictions: tuple[dict[str, Any], ...]) -> bool:
    return any(
        item.get("resolution_status") not in _CLOSED_RESOLUTION_STATUSES
        for item in contradictions
    )


def _decorate(
    result: RegistryCheckResult,
    extracted: ExtractedCompanyData,
    *,
    request_count: int,
    resolved: bool,
    reason: str,
    scope_binding_status: Literal["not_requested", "unverified", "server_bound"] | None = None,
) -> RegistryCheckResult:
    observations: dict[str, str | None] = {}
    if result.matched_record is not None:
        observations = {
            "company_name": result.matched_record.company_name,
            "registration_number": result.matched_record.registration_number,
            "legal_form": result.matched_record.legal_form,
            "status": result.matched_record.status,
            "address_or_seat": result.matched_record.address or result.matched_record.seat,
        }
    contradictions = _apply_resolution_policies(
        result.contradictions, identity_resolved=resolved
    )
    resolved_facts = dict(_facts(extracted))
    if resolved:
        resolved_facts.update({key: value for key, value in observations.items() if value is not None})
    decorated = {
        **result.model_dump(mode="python"),
        "automatic_verification_attempted": request_count > 0,
        "unique_company_resolved": resolved,
        "extracted_facts": _facts(extracted),
        "registry_observations": observations,
        "resolved_verified_facts": resolved_facts,
        "resolution_policy_id": AUTOMATIC_RESOLUTION_POLICY_ID if resolved else None,
        "resolution_reason": reason,
        "manual_review_required": not resolved or _has_open_contradiction(contradictions),
        "provider_request_count": request_count,
        "contradictions": contradictions,
        "suggested_enrichments": {},
    }
    if scope_binding_status is not None:
        decorated["scope_binding_status"] = scope_binding_status
    return RegistryCheckResult.model_validate(decorated)


def rebind_automatic_firmenakte_result(
    result: RegistryCheckResult,
    extracted: ExtractedCompanyData,
    *,
    target_entity_id: str,
    source_document_id: str | None,
) -> RegistryCheckResult:
    """Reconcile a reused provider snapshot against one server-bound target.

    Request-local deduplication may share one provider observation between two
    exact company identities.  The submitted facts and correlation scope must
    still be rebuilt independently so no first-target comparison leaks into a
    second target result.
    """

    if result.source_snapshot is None:
        snapshot = unavailable_firmenakte_snapshot("unknown")
        resolved = False
        reason = "prior_attempt_outcome_unknown"
    else:
        snapshot = SourceSnapshot.model_validate(
            result.source_snapshot.model_dump(mode="python")
        )
        resolved = result.unique_company_resolved
        reason = result.resolution_reason or "prior_attempt_outcome_unknown"
    rebound = reconcile_firmenakte_snapshot(
        extracted,
        snapshot,
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
    )
    return _decorate(
        rebound,
        extracted,
        request_count=result.provider_request_count,
        resolved=resolved,
        reason=reason,
        scope_binding_status="server_bound",
    )


def _safe_provider_failure(
    extracted: ExtractedCompanyData,
    *,
    request_count: int,
    reason: Literal["direct_lookup_unavailable", "search_unavailable"],
    target_entity_id: str | None,
    source_document_id: str | None,
    scope_binding_status: Literal["not_requested", "unverified", "server_bound"],
) -> RegistryCheckResult:
    """Return a minimized failure while preserving attempts and server scope."""

    result = reconcile_firmenakte_snapshot(
        extracted,
        unavailable_firmenakte_snapshot("provider_error"),
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
    )
    return _decorate(
        result,
        extracted,
        request_count=request_count,
        resolved=False,
        reason=reason,
        scope_binding_status=scope_binding_status,
    )


def _log_provider_failure(exc: Exception) -> None:
    """Log only the exception class; provider messages can contain raw data."""

    log_event(
        logging.WARNING,
        "Unexpected automatic Firmenakte provider failure was downgraded.",
        step="registry_check",
        status="degraded",
        upstream_service="firmenakte",
        error_type=exc.__class__.__name__,
    )


async def run_automatic_firmenakte_verification(
    extracted: ExtractedCompanyData,
    client: FirmenakteClient | None,
    *,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
    scope_binding_status: Literal["not_requested", "unverified", "server_bound"] = "not_requested",
) -> RegistryCheckResult:
    """Use at most two calls and resolve only a unique exact company identity."""

    if client is None:
        result = reconcile_firmenakte_snapshot(
            extracted,
            unavailable_firmenakte_snapshot("not_configured"),
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
        return _decorate(
            result,
            extracted,
            request_count=0,
            resolved=False,
            reason="provider_not_configured",
            scope_binding_status=scope_binding_status,
        )

    requests = 0
    try:
        fnr = normalize_firmenakte_lookup_fnr(extracted.registration_number or "")
    except FirmenakteInputError:
        fnr = None

    failure_reason: Literal["direct_lookup_unavailable", "search_unavailable"] = (
        "search_unavailable"
    )
    try:
        if fnr is not None:
            # Count the provider-method invocation before awaiting it. This
            # retains an actually begun request when transport, mapping, or a
            # test adapter raises before producing a result.
            requests += 1
            failure_reason = "direct_lookup_unavailable"
            lookup = await client.lookup_company(fnr)
            detail = reconcile_firmenakte_snapshot(
                extracted,
                lookup.snapshot,
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            identity_conflict = any(
                item.status == "mismatch"
                for item in detail.field_comparisons
                if item.field_name in {"company_name", "legal_form", "address_or_seat"}
            )
            if lookup.snapshot.availability.value != "unavailable" and not identity_conflict:
                return _decorate(
                    detail,
                    extracted,
                    request_count=requests,
                    resolved=True,
                    reason="valid_fnr_identity_consistent",
                    scope_binding_status=scope_binding_status,
                )
            if (
                lookup.snapshot.availability.value == "unavailable"
                and lookup.snapshot.failure_classification != "not_found"
            ):
                return _decorate(
                    detail,
                    extracted,
                    request_count=requests,
                    resolved=False,
                    reason="direct_lookup_unavailable",
                    scope_binding_status=scope_binding_status,
                )
            if not extracted.company_name or requests >= MAX_REQUESTS_PER_TARGET:
                return _decorate(
                    detail,
                    extracted,
                    request_count=requests,
                    resolved=False,
                    reason="direct_lookup_identity_conflict",
                    scope_binding_status=scope_binding_status,
                )

        if not extracted.company_name:
            result = reconcile_firmenakte_snapshot(
                extracted,
                unavailable_firmenakte_snapshot("incomplete_identity"),
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            return _decorate(
                result,
                extracted,
                request_count=requests,
                resolved=False,
                reason="company_name_missing",
                scope_binding_status=scope_binding_status,
            )

        requests += 1
        failure_reason = "search_unavailable"
        search = await client.search_companies(extracted.company_name)
        if search.failure_snapshot is not None:
            result = reconcile_firmenakte_snapshot(
                extracted,
                search.failure_snapshot,
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            return _decorate(
                result,
                extracted,
                request_count=requests,
                resolved=False,
                reason="search_unavailable",
                scope_binding_status=scope_binding_status,
            )
        if not search.result_set_complete:
            result = reconcile_firmenakte_snapshot(
                extracted,
                unavailable_firmenakte_snapshot("incomplete_identity"),
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            return _decorate(
                result,
                extracted,
                request_count=requests,
                resolved=False,
                reason=f"search_{search.completeness_reason}",
                scope_binding_status=scope_binding_status,
            )
        candidate = _unique_exact_candidate(extracted, search.candidates)
        if candidate is None:
            result = reconcile_firmenakte_snapshot(
                extracted,
                unavailable_firmenakte_snapshot("incomplete_identity"),
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            return _decorate(
                result,
                extracted,
                request_count=requests,
                resolved=False,
                reason="identity_ambiguous_or_conflicting",
                scope_binding_status=scope_binding_status,
            )
        snapshot = map_firmenakte_response(
            candidate,
            http_status=200,
            retrieved_at=search.retrieved_at or datetime.now(timezone.utc),
            subject_entity_reference=f"firmenakte-search-match:{candidate['fnr']}",
        )
        result = reconcile_firmenakte_snapshot(
            extracted,
            snapshot,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
        return _decorate(
            result,
            extracted,
            request_count=requests,
            resolved=True,
            reason="unique_exact_name_no_identity_conflict",
            scope_binding_status=scope_binding_status,
        )
    except Exception as exc:
        _log_provider_failure(exc)
        return _safe_provider_failure(
            extracted,
            request_count=requests,
            reason=failure_reason,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
            scope_binding_status=scope_binding_status,
        )
