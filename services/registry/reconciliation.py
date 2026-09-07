"""Deterministic registry reconciliation and optional extraction integration."""

from __future__ import annotations

import logging
import time
import hashlib
from typing import Any, Callable

from config.jurisdictions import detect_legal_form
from config.runtime import (
    AT_REGISTRY_PROVIDER,
    ENABLE_AT_REGISTRY_AUTO_ENRICHMENT,
    ENABLE_AT_REGISTRY_CHECK,
    ENABLE_FIRMENAKTE_PROVIDER,
    JOB_RETENTION_COMPLETED_SECONDS,
    registry_job_id_ctx,
)
from domain.logging_utils import log_event
from services.registry.austrian_provider import build_austrian_registry_provider
from services.registry.matching import (
    choose_best_match,
    normalize_company_name,
    normalize_legal_form,
    normalize_location,
    normalize_person_name,
    normalize_registration_number,
)
from services.registry.provider_interface import (
    RegistryProvider,
    RegistryProviderConfigurationError,
    RegistryProviderError,
)
from services.registry.schemas import ExtractedCompanyData, FieldComparison, RegistryCheckResult, RegistryCompanyData
from services.registry.firmenakte_auto_verification import (
    rebind_automatic_firmenakte_result,
    run_automatic_firmenakte_verification,
)
from services.registry.firmenakte_client import (
    FirmenakteClient,
    FirmenakteConfigurationError,
    FirmenakteInputError,
    normalize_firmenakte_lookup_fnr,
)
from services.runtime_state_store import RuntimeStateUnavailableError, get_runtime_state_store


def _registry_result(
    note: str,
    *,
    registry_check_available: bool,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
) -> RegistryCheckResult:
    return RegistryCheckResult(
        overall_status="insufficient_data",
        confidence_score=0.0,
        registry_check_available=registry_check_available,
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
        notes=[note],
    )


def _build_search_query(extracted: ExtractedCompanyData) -> str:
    """Send only the minimum company-identifying search data to the provider."""

    parts = [extracted.company_name or ""]
    location = extracted.seat or extracted.address or ""
    if location:
        parts.append(location)
    return " | ".join(part.strip() for part in parts if part and part.strip())


def _string_status(
    field_name: str,
    extracted_value: str | None,
    registry_value: str | None,
    *,
    normalize: Callable[[str], str],
) -> FieldComparison:
    if not extracted_value and not registry_value:
        # When both values are absent, the sources do not disagree. Returning
        # confirmed avoids degrading optional fields into false mismatches.
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="confirmed")
    if not extracted_value:
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="missing_in_extraction")
    if not registry_value:
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="missing_in_registry")
    status = "confirmed" if normalize(extracted_value) == normalize(registry_value) else "mismatch"
    return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status=status)


def _list_status(field_name: str, extracted_value: list[str], registry_value: list[str]) -> FieldComparison:
    normalized_extracted = sorted({normalize_person_name(value) for value in extracted_value if normalize_person_name(value)})
    normalized_registry = sorted({normalize_person_name(value) for value in registry_value if normalize_person_name(value)})
    if not normalized_extracted and not normalized_registry:
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="confirmed")
    if not normalized_extracted:
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="missing_in_extraction")
    if not normalized_registry:
        return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status="missing_in_registry")
    status = "confirmed" if normalized_extracted == normalized_registry else "mismatch"
    return FieldComparison(field_name=field_name, extracted_value=extracted_value, registry_value=registry_value, status=status)


def reconcile_company_data(
    extracted: ExtractedCompanyData,
    registry_company: RegistryCompanyData,
    *,
    confidence_score: float,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
) -> RegistryCheckResult:
    """Compare extracted company facts against one matched registry record."""

    location_comparison = _string_status(
        "address_or_seat",
        extracted.seat or extracted.address,
        registry_company.seat or registry_company.address,
        normalize=normalize_location,
    )
    comparisons = [
        _string_status(
            "company_name",
            extracted.company_name,
            registry_company.company_name,
            normalize=normalize_company_name,
        ),
        _string_status(
            "registration_number",
            extracted.registration_number,
            registry_company.registration_number,
            normalize=normalize_registration_number,
        ),
        _string_status(
            "legal_form",
            extracted.legal_form,
            registry_company.legal_form,
            normalize=normalize_legal_form,
        ),
        location_comparison,
        _string_status(
            "status",
            extracted.status,
            registry_company.status,
            normalize=lambda value: " ".join(value.lower().split()),
        ),
        _list_status("managing_directors", extracted.managing_directors, registry_company.managing_directors),
    ]
    mismatch_count = sum(1 for comparison in comparisons if comparison.status == "mismatch")
    confirmed_count = sum(1 for comparison in comparisons if comparison.status == "confirmed")
    if mismatch_count:
        overall_status = "mismatch_found"
    elif confirmed_count == len(comparisons):
        overall_status = "verified"
    elif confirmed_count:
        overall_status = "partially_verified"
    else:
        overall_status = "insufficient_data"

    suggested_enrichments: dict[str, str | list[str]] = {}
    for comparison in comparisons:
        if comparison.status in {"missing_in_extraction", "mismatch"} and comparison.registry_value not in (None, [], ""):
            suggested_enrichments[comparison.field_name] = comparison.registry_value

    notes: list[str] = []
    if location_comparison.status == "confirmed":
        notes.append("Address and seat comparison used the first available value on each side.")
    if confidence_score < 1.0:
        notes.append("Registry match was chosen via deterministic candidate scoring, not exact registration-number lookup.")
    return RegistryCheckResult(
        overall_status=overall_status,
        confidence_score=confidence_score,
        registry_check_available=True,
        target_entity_id=target_entity_id,
        source_document_id=source_document_id,
        matched_record=registry_company,
        field_comparisons=comparisons,
        suggested_enrichments=suggested_enrichments,
        notes=notes,
    )


async def run_austrian_registry_check(
    extracted: ExtractedCompanyData,
    provider: RegistryProvider | None = None,
    *,
    target_entity_id: str | None = None,
    source_document_id: str | None = None,
) -> RegistryCheckResult:
    """Resolve the best registry record and reconcile field-by-field."""

    started = time.perf_counter()
    try:
        provider = provider or build_austrian_registry_provider()
        provider_details = provider.telemetry_details()
        if extracted.registration_number:
            by_reg_no = await provider.get_company_by_registration_number(extracted.registration_number)
            if by_reg_no is not None:
                result = reconcile_company_data(
                    extracted,
                    by_reg_no,
                    confidence_score=1.0,
                    target_entity_id=target_entity_id,
                    source_document_id=source_document_id,
                )
                log_event(
                    logging.INFO,
                    "Austrian registry check completed.",
                    step="registry_check",
                    status="ok",
                    upstream_service="austrian_registry",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    details={
                        **provider_details,
                        "request_success": True,
                        "registry_check_available": result.registry_check_available,
                        "match_confidence": result.confidence_score,
                    },
                )
                return result

        if not extracted.company_name:
            return _registry_result(
                "No company name or registration number available for registry lookup.",
                registry_check_available=False,
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )

        candidates = await provider.search_company(_build_search_query(extracted))
        best_match = choose_best_match(extracted, candidates)
        if best_match is None:
            result = _registry_result(
                "No sufficiently confident registry match was found.",
                registry_check_available=True,
                target_entity_id=target_entity_id,
                source_document_id=source_document_id,
            )
            log_event(
                logging.INFO,
                "Austrian registry check completed without a confident match.",
                step="registry_check",
                status="ok",
                upstream_service="austrian_registry",
                duration_ms=(time.perf_counter() - started) * 1000,
                details={
                    **provider_details,
                    "request_success": True,
                    "registry_check_available": result.registry_check_available,
                    "match_confidence": result.confidence_score,
                },
            )
            return result
        result = reconcile_company_data(
            extracted,
            best_match.registry_company,
            confidence_score=best_match.confidence_score,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
        log_event(
            logging.INFO,
            "Austrian registry check completed.",
            step="registry_check",
            status="ok",
            upstream_service="austrian_registry",
            duration_ms=(time.perf_counter() - started) * 1000,
            details={
                **provider_details,
                "request_success": True,
                "registry_check_available": result.registry_check_available,
                "match_confidence": result.confidence_score,
            },
        )
        return result
    except RegistryProviderConfigurationError:
        log_event(
            logging.WARNING,
            "Austrian registry provider is not configured.",
            step="registry_check",
            status="degraded",
            upstream_service="austrian_registry",
            duration_ms=(time.perf_counter() - started) * 1000,
            error_type="RegistryProviderConfigurationError",
            details={
                "provider_name": (AT_REGISTRY_PROVIDER or "unknown"),
                "request_success": False,
                "registry_check_available": False,
                "match_confidence": 0.0,
            },
        )
        return _registry_result(
            "Austrian registry provider is not configured.",
            registry_check_available=False,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )
    except RegistryProviderError as exc:
        provider_name = getattr(provider, "provider_name", "unknown")
        log_event(
            logging.WARNING,
            "Austrian registry provider failed during reconciliation.",
            step="registry_check",
            status="degraded",
            upstream_service="austrian_registry",
            duration_ms=(time.perf_counter() - started) * 1000,
            error_type=exc.__class__.__name__,
            details={
                "provider_name": provider_name,
                "request_success": False,
                "registry_check_available": False,
                "match_confidence": 0.0,
            },
        )
        return _registry_result(
            "Registry provider failed; returning insufficient_data fallback.",
            registry_check_available=False,
            target_entity_id=target_entity_id,
            source_document_id=source_document_id,
        )


def extracted_company_from_corporate_payload(
    payload: dict[str, Any], *, require_resolved_target: bool = False
) -> ExtractedCompanyData | None:
    """Derive a minimal company lookup payload from the existing corporate response shape."""

    entities = payload.get("entities") or []
    graph = payload.get("graph") or {}
    target_entity_id = graph.get("target_entity_id")
    target_entity = next((entity for entity in entities if entity.get("id") == target_entity_id), None)
    company_entity = target_entity
    if company_entity is None and not require_resolved_target:
        company_entity = next((entity for entity in entities if entity.get("type") == "company"), None)
    if not company_entity:
        return None

    managing_directors: list[str] = []
    for relationship in payload.get("relationships") or []:
        if relationship.get("to_entity_id") != company_entity.get("id"):
            continue
        if relationship.get("type") not in {"director_of", "managing_director_of", "manages"}:
            continue
        actor_name = relationship.get("from")
        if isinstance(actor_name, str) and actor_name.strip():
            managing_directors.append(actor_name.strip())

    company_name = company_entity.get("name")
    company_legal_form = company_entity.get("legal_form") or detect_legal_form(company_name)
    return ExtractedCompanyData.model_validate(
        {
            "company_name": company_name,
            "registration_number": company_entity.get("registration_number"),
            "legal_form": company_legal_form,
            "address": company_entity.get("registered_address") or company_entity.get("address"),
            "seat": company_entity.get("registered_seat"),
            "status": company_entity.get("status"),
            "managing_directors": managing_directors,
        }
    )


def automatic_firmenakte_eligibility(
    payload: dict[str, Any],
) -> tuple[ExtractedCompanyData | None, str]:
    """Fail closed before credentials, transport, budget state, or lookup input."""

    graph = payload.get("graph")
    quality = payload.get("quality")
    if not isinstance(graph, dict) or graph.get("target_resolution_status") != "resolved":
        return None, "target_not_resolved"
    target_id = graph.get("target_entity_id")
    if not isinstance(target_id, str) or not target_id.strip():
        return None, "target_id_missing"
    entities = payload.get("entities")
    if not isinstance(entities, list):
        return None, "entities_missing"
    target_matches = [entity for entity in entities if isinstance(entity, dict) and entity.get("id") == target_id]
    if len(target_matches) != 1:
        return None, "target_identity_not_unique"
    target = target_matches[0]
    if target.get("type") != "company":
        return None, "target_not_company"
    if not isinstance(quality, dict):
        return None, "evidence_incomplete"
    if payload.get("partial") is True or payload.get("processing_errors"):
        return None, "extraction_incomplete"
    if payload.get("degraded_mode") is True or quality.get("degraded_mode") is True:
        return None, "extraction_degraded"

    ambiguity_values: list[object] = []
    ambiguity_values.extend(quality.get("ambiguity_flags") or [])
    ubo_analysis = payload.get("ubo_analysis")
    if isinstance(ubo_analysis, dict):
        ambiguity_values.extend(ubo_analysis.get("unresolved_ambiguities") or [])
    informational_ownership_codes = {
        "ownership:direct_layer_incomplete",
        "ownership:ultimate_chain_incomplete",
        "ownership:upstream_corporate_chain_unresolved",
    }
    partial_ownership_only = False
    if quality.get("evidence_coverage") != "complete":
        # Missing upstream ownership documents reduce UBO coverage, but do not
        # make an otherwise unique Austrian target unsafe to verify.  Every
        # other partial/degraded reason remains fail-closed before credentials
        # or transport are constructed.
        if (
            quality.get("evidence_coverage") != "partial"
            or not ambiguity_values
            or any(
                not isinstance(value, str) or value not in informational_ownership_codes
                for value in ambiguity_values
            )
        ):
            return None, "evidence_incomplete"
        partial_ownership_only = True
    if any(
        isinstance(value, str)
        and "target" in value.casefold()
        and ("ambigu" in value.casefold() or value.casefold().startswith("target_entity:"))
        for value in ambiguity_values
    ):
        return None, "target_identity_ambiguous"

    jurisdiction = str(target.get("jurisdiction") or "").strip().casefold()
    has_austrian_fnr = False
    registration_number = target.get("registration_number")
    if isinstance(registration_number, str) and registration_number.strip():
        try:
            # This is syntax-only jurisdiction evidence. It creates no URL and
            # runs before credential or transport construction.
            from services.registry.firmenakte_client import normalize_firmenakte_lookup_fnr

            normalize_firmenakte_lookup_fnr(registration_number)
            has_austrian_fnr = True
        except ValueError:
            pass
    if jurisdiction not in {"at", "aut", "austria", "österreich", "osterreich"} and not has_austrian_fnr:
        return None, "target_not_austrian"

    if partial_ownership_only and not has_austrian_fnr:
        graph_dimensions = graph.get("confidence_dimensions")
        quality_dimensions = quality.get("confidence_dimensions")
        target_factual_confidence = None
        if isinstance(graph_dimensions, dict):
            target_factual_confidence = graph_dimensions.get(
                "target_entity_factual_confidence"
            )
        if target_factual_confidence is None and isinstance(quality_dimensions, dict):
            target_factual_confidence = quality_dimensions.get(
                "target_entity_factual_confidence"
            )
        if target_factual_confidence != "high":
            return None, "target_identity_weak"

    company_name = target.get("name")
    if not (isinstance(company_name, str) and company_name.strip()) and not (
        isinstance(registration_number, str) and registration_number.strip()
    ):
        return None, "company_identity_missing"
    extracted = extracted_company_from_corporate_payload(payload, require_resolved_target=True)
    if extracted is None:
        return None, "company_identity_invalid"
    return extracted, "eligible"


def _server_bound_automatic_scope(
    payload: dict[str, Any], *, target_entity_id: str
) -> dict[str, str | None]:
    """Resolve automatic-check correlation solely from server-built dossier state."""

    source_document_id: str | None = None
    target_scope_found = False
    targets = payload.get("targets")
    if isinstance(targets, list):
        matching_targets = [
            target
            for target in targets
            if isinstance(target, dict)
            and target.get("target_entity_id") == target_entity_id
        ]
        if len(matching_targets) == 1:
            target_scope_found = True
            raw_source_ids = matching_targets[0].get("source_document_ids")
            if isinstance(raw_source_ids, list):
                source_ids = {
                    value.strip()
                    for value in raw_source_ids
                    if isinstance(value, str) and value.strip()
                }
                # The public registry contract has one source_document_id. For
                # a multi-document target, retain the bound target without
                # fabricating an arbitrary primary document.
                if len(source_ids) == 1:
                    source_document_id = next(iter(source_ids))

    if source_document_id is None and not target_scope_found:
        target_entities = [
            entity
            for entity in payload.get("entities") or []
            if isinstance(entity, dict) and entity.get("id") == target_entity_id
        ]
        if len(target_entities) == 1:
            entity_document_id = target_entities[0].get("source_document_id")
            if isinstance(entity_document_id, str) and entity_document_id.strip():
                source_document_id = entity_document_id.strip()

    document_ids = {
        document_id.strip()
        for document in payload.get("documents") or []
        if isinstance(document, dict)
        and isinstance((document_id := document.get("source_document_id")), str)
        and document_id.strip()
    }
    if document_ids and source_document_id not in document_ids:
        # Inconsistent internal scope must fail closed instead of publishing a
        # source identifier that the dossier cannot dereference.
        source_document_id = None

    return {
        "target_entity_id": target_entity_id,
        "source_document_id": source_document_id,
        "scope_binding_status": "server_bound",
    }


async def _maybe_attach_single_registry_check(
    payload: dict[str, Any],
    provider: RegistryProvider | None = None,
    *,
    firmenakte_client: FirmenakteClient | None = None,
    automatic_scope_override: dict[str, str | None] | None = None,
    resolve_environment_client: bool = True,
) -> dict[str, Any]:
    """Preserve the legacy single-target automatic verification implementation."""

    # Automatic enrichment is a strictly narrower capability than the manual
    # registry endpoint.  Both switches must be enabled before any credential,
    # idempotency-state, or transport path is touched.
    if not (ENABLE_AT_REGISTRY_AUTO_ENRICHMENT and ENABLE_AT_REGISTRY_CHECK):
        return payload
    # The legacy generic provider path has no server-bound target scope,
    # transport request accounting, or durable idempotency marker.  Keep it
    # available for explicit manual checks, but never invoke it automatically.
    if AT_REGISTRY_PROVIDER != "firmenakte":
        return payload
    if AT_REGISTRY_PROVIDER == "firmenakte":
        if not ENABLE_FIRMENAKTE_PROVIDER:
            return payload
        extracted_company, _eligibility_reason = automatic_firmenakte_eligibility(payload)
        if extracted_company is None:
            return payload
        target_id = (payload.get("graph") or {}).get("target_entity_id")
        target = next(entity for entity in payload["entities"] if entity.get("id") == target_id)
        automatic_scope = automatic_scope_override or _server_bound_automatic_scope(
            payload,
            target_entity_id=target_id,
        )
        job_id = registry_job_id_ctx.get()
        marker_key = None
        if job_id != "-":
            identity = "\x1f".join(
                [
                    str(target.get("id") or ""),
                    str(automatic_scope["source_document_id"] or ""),
                    extracted_company.company_name or "",
                    extracted_company.registration_number or "",
                ]
            )
            identity_digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
            marker_key = f"firmenakte_auto:{job_id}:{identity_digest}"
            try:
                existing = get_runtime_state_store().get(marker_key)
                if isinstance(existing, dict) and isinstance(existing.get("result"), dict):
                    try:
                        cached_result = RegistryCheckResult.model_validate(
                            existing["result"]
                        )
                        rebound = rebind_automatic_firmenakte_result(
                            cached_result,
                            extracted_company,
                            target_entity_id=str(automatic_scope["target_entity_id"]),
                            source_document_id=automatic_scope["source_document_id"],
                        )
                    except Exception:
                        # A durable marker proves the quota-bearing section ran,
                        # but an invalid legacy payload cannot be published or
                        # retried safely. Return a bounded unknown result instead.
                        rebound = await run_automatic_firmenakte_verification(
                            extracted_company,
                            None,
                            **automatic_scope,
                        )
                        rebound = rebound.model_copy(
                            update={
                                "automatic_verification_attempted": True,
                                "provider_request_count": 1,
                                "resolution_reason": "prior_attempt_outcome_unknown",
                            }
                        )
                    payload["registry_check"] = rebound.model_dump(mode="json")
                    return payload
                if isinstance(existing, dict) and existing.get("state") == "started":
                    # A claimed worker may be restarted after spending quota.
                    # Never repeat an uncertain call; the manual endpoint remains available.
                    # A durable ``started`` marker cannot prove whether the
                    # transport completed, but it does prove that the automatic
                    # attempt entered the quota-bearing section. Conservatively
                    # retain one attempt so a failed completed-marker write
                    # cannot later publish a false zero-call result.
                    result = await run_automatic_firmenakte_verification(
                        extracted_company,
                        None,
                        **automatic_scope,
                    )
                    result = result.model_copy(
                        update={
                            "automatic_verification_attempted": True,
                            "provider_request_count": 1,
                            "resolution_reason": "prior_attempt_outcome_unknown",
                        }
                    )
                    payload["registry_check"] = result.model_dump(mode="json")
                    return payload
                get_runtime_state_store().set_with_ttl(
                    marker_key,
                    {"state": "started"},
                    max(JOB_RETENTION_COMPLETED_SECONDS, 1.0),
                )
            except RuntimeStateUnavailableError:
                result = await run_automatic_firmenakte_verification(
                    extracted_company,
                    None,
                    **automatic_scope,
                )
                result = result.model_copy(update={"resolution_reason": "idempotency_state_unavailable"})
                payload["registry_check"] = result.model_dump(mode="json")
                return payload
        client = firmenakte_client
        owns_client = False
        if client is None and resolve_environment_client:
            try:
                client = FirmenakteClient.from_environment()
                owns_client = True
            except FirmenakteConfigurationError:
                pass
        try:
            result = await run_automatic_firmenakte_verification(
                extracted_company,
                client,
                **automatic_scope,
            )
        except Exception as exc:
            log_event(
                logging.WARNING,
                "Unexpected automatic Firmenakte verification failure was downgraded.",
                step="registry_check",
                status="degraded",
                upstream_service="firmenakte",
                error_type=exc.__class__.__name__,
            )
            result = await run_automatic_firmenakte_verification(
                extracted_company,
                None,
                **automatic_scope,
            )
        finally:
            if client is not None and owns_client:
                await client.aclose()
        payload["registry_check"] = result.model_dump(mode="json")
        if marker_key is not None:
            try:
                get_runtime_state_store().set_with_ttl(
                    marker_key,
                    {"state": "completed", "result": payload["registry_check"]},
                    max(JOB_RETENTION_COMPLETED_SECONDS, 1.0),
                )
            except RuntimeStateUnavailableError:
                pass
        return payload
    # The Firmenakte branch always returns above. This defensive return keeps
    # future providers fail-closed unless they implement the same guarantees.
    return payload


def _automatic_registry_configuration_reason() -> str | None:
    """Return a public, non-sensitive reason when automatic lookup is disabled."""

    if not (ENABLE_AT_REGISTRY_AUTO_ENRICHMENT and ENABLE_AT_REGISTRY_CHECK):
        return "automatic_check_disabled"
    if AT_REGISTRY_PROVIDER != "firmenakte":
        return "automatic_provider_not_selected"
    if not ENABLE_FIRMENAKTE_PROVIDER:
        return "provider_disabled"
    return None


def _target_local_registry_payload(
    corporate_payload: dict[str, Any],
    target: dict[str, Any],
) -> dict[str, Any]:
    """Build eligibility input from one target without traversing upstream entities."""

    source_document_ids = {
        value.strip()
        for value in target.get("source_document_ids") or []
        if isinstance(value, str) and value.strip()
    }
    documents = [
        document
        for document in corporate_payload.get("documents") or []
        if isinstance(document, dict)
        and document.get("source_document_id") in source_document_ids
    ]
    processing_errors = [
        error
        for document in documents
        for error in document.get("processing_errors") or []
        if isinstance(error, dict)
    ]
    quality = target.get("quality") if isinstance(target.get("quality"), dict) else {}
    return {
        "entities": target.get("entities") or [],
        "relationships": target.get("relationships") or [],
        "graph": target.get("graph") or {},
        "ubo_analysis": target.get("ubo_analysis") or {},
        "quality": quality,
        "degraded_mode": quality.get("degraded_mode") is True,
        "processing_errors": processing_errors,
        "documents": documents,
    }


def _target_automatic_scope(
    target: dict[str, Any],
) -> dict[str, str | None] | None:
    """Bind automatic output to the public target scope and no arbitrary document."""

    target_scope_id = target.get("target_scope_id")
    if not isinstance(target_scope_id, str) or not target_scope_id.strip():
        return None
    source_document_ids = {
        value.strip()
        for value in target.get("source_document_ids") or []
        if isinstance(value, str) and value.strip()
    }
    return {
        "target_entity_id": target_scope_id.strip(),
        # A multi-document target has no honest single source binding. The
        # target binding remains authoritative and documents stay enumerable
        # through CorporateTarget.source_document_ids.
        "source_document_id": (
            next(iter(source_document_ids)) if len(source_document_ids) == 1 else None
        ),
        "scope_binding_status": "server_bound",
    }


def _not_executed_registry_result(
    extracted: ExtractedCompanyData | None,
    *,
    reason: str,
    automatic_scope: dict[str, str | None],
) -> RegistryCheckResult:
    """Represent non-execution explicitly without inventing provider observations."""

    extracted_facts: dict[str, str | None] = {}
    if extracted is not None:
        extracted_facts = {
            "company_name": extracted.company_name,
            "registration_number": extracted.registration_number,
            "legal_form": extracted.legal_form,
            "status": extracted.status,
            "address_or_seat": extracted.address or extracted.seat,
        }
    return RegistryCheckResult.model_validate(
        {
            "overall_status": "insufficient_data",
            "confidence_score": 0.0,
            "registry_check_available": False,
            **automatic_scope,
            "notes": ["Automatic Firmenakte cross-check was not executed."],
            "automatic_verification_attempted": False,
            "unique_company_resolved": False,
            "extracted_facts": extracted_facts,
            "registry_observations": {},
            "resolved_verified_facts": {},
            "resolution_reason": reason,
            "manual_review_required": reason != "target_not_austrian",
            "provider_request_count": 0,
        }
    )


def _deduplication_identity(extracted: ExtractedCompanyData) -> str | None:
    """Return only strong exact identity keys suitable for request-local reuse."""

    try:
        registration_number = normalize_firmenakte_lookup_fnr(
            extracted.registration_number or ""
        )
    except FirmenakteInputError:
        registration_number = None
    if registration_number is not None:
        return f"fnr:{registration_number}"

    name = normalize_company_name(extracted.company_name or "")
    legal_form = normalize_legal_form(extracted.legal_form or "")
    location = normalize_location(extracted.seat or extracted.address or "")
    # Name-only reuse could accidentally join homonymous companies. Require
    # every fallback identity dimension and exact normalized equality.
    if name and legal_form and location:
        return f"exact:{name}\x1f{legal_form}\x1f{location}"
    return None


async def _attach_target_registry_checks(
    payload: dict[str, Any],
    *,
    firmenakte_client: FirmenakteClient | None,
) -> dict[str, Any]:
    """Attach one scope-bound automatic status to every resolved dossier target."""

    targets = payload.get("targets")
    if not isinstance(targets, list) or not targets:
        return payload

    # A dossier-wide result would imply that unrelated targets shared one
    # identity. It is restored below only for the unambiguous single-target
    # compatibility projection.
    payload.pop("registry_check", None)
    configuration_reason = _automatic_registry_configuration_reason()
    eligible: list[
        tuple[dict[str, Any], dict[str, Any], ExtractedCompanyData, dict[str, str | None]]
    ] = []

    for target in targets:
        if not isinstance(target, dict):
            continue
        automatic_scope = _target_automatic_scope(target)
        if automatic_scope is None:
            # Producer-built dossier targets always have a scope ID. Do not
            # manufacture one if malformed internal input reaches this helper.
            continue
        target_payload = _target_local_registry_payload(payload, target)
        extracted, eligibility_reason = automatic_firmenakte_eligibility(target_payload)
        extracted_for_status = extracted or extracted_company_from_corporate_payload(
            target_payload,
            require_resolved_target=True,
        )
        if configuration_reason is not None:
            target["registry_check"] = _not_executed_registry_result(
                extracted_for_status,
                reason=configuration_reason,
                automatic_scope=automatic_scope,
            ).model_dump(mode="json")
            continue
        if extracted is None:
            target["registry_check"] = _not_executed_registry_result(
                extracted_for_status,
                reason=eligibility_reason,
                automatic_scope=automatic_scope,
            ).model_dump(mode="json")
            continue
        eligible.append((target, target_payload, extracted, automatic_scope))

    reused_results: dict[str, RegistryCheckResult] = {}
    for target, target_payload, extracted, automatic_scope in eligible:
        identity = _deduplication_identity(extracted)
        if identity is not None and identity in reused_results:
            result = rebind_automatic_firmenakte_result(
                reused_results[identity],
                extracted,
                target_entity_id=str(automatic_scope["target_entity_id"]),
                source_document_id=automatic_scope["source_document_id"],
            )
        else:
            checked_payload = await _maybe_attach_single_registry_check(
                target_payload,
                firmenakte_client=firmenakte_client,
                automatic_scope_override=automatic_scope,
                # Preserve the existing order: a durable completed marker is
                # checked before credentials or transport are constructed.
                resolve_environment_client=firmenakte_client is None,
            )
            serialized_result = checked_payload.get("registry_check")
            if not isinstance(serialized_result, dict):
                result = _not_executed_registry_result(
                    extracted,
                    reason="provider_not_configured",
                    automatic_scope=automatic_scope,
                )
            else:
                result = RegistryCheckResult.model_validate(serialized_result)
            if identity is not None:
                reused_results[identity] = result
        target["registry_check"] = result.model_dump(mode="json")

    dossier = payload.get("dossier")
    unresolved_source_document_ids = (
        dossier.get("unresolved_source_document_ids")
        if isinstance(dossier, dict)
        else None
    )
    if (
        len(targets) == 1
        and not unresolved_source_document_ids
        and isinstance(targets[0], dict)
        and isinstance(targets[0].get("registry_check"), dict)
    ):
        payload["registry_check"] = targets[0]["registry_check"]
    return payload


async def maybe_attach_registry_check(
    payload: dict[str, Any],
    provider: RegistryProvider | None = None,
    *,
    firmenakte_client: FirmenakteClient | None = None,
) -> dict[str, Any]:
    """Attach target-local checks while retaining legacy flat-payload behavior."""

    targets = payload.get("targets")
    has_complete_target_scopes = (
        isinstance(targets, list)
        and bool(targets)
        and all(
            isinstance(target, dict)
            and isinstance(target.get("entities"), list)
            and isinstance(target.get("graph"), dict)
            for target in targets
        )
    )
    if has_complete_target_scopes:
        return await _attach_target_registry_checks(
            payload,
            firmenakte_client=firmenakte_client,
        )
    return await _maybe_attach_single_registry_check(
        payload,
        provider,
        firmenakte_client=firmenakte_client,
    )
