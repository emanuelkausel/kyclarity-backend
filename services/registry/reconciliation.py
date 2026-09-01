"""Deterministic registry reconciliation and optional extraction integration."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from config.jurisdictions import detect_legal_form
from config.runtime import AT_REGISTRY_PROVIDER, ENABLE_AT_REGISTRY_AUTO_ENRICHMENT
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


def _registry_result(note: str, *, registry_check_available: bool) -> RegistryCheckResult:
    return RegistryCheckResult(
        overall_status="insufficient_data",
        confidence_score=0.0,
        registry_check_available=registry_check_available,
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
        matched_record=registry_company,
        field_comparisons=comparisons,
        suggested_enrichments=suggested_enrichments,
        notes=notes,
    )


async def run_austrian_registry_check(
    extracted: ExtractedCompanyData,
    provider: RegistryProvider | None = None,
) -> RegistryCheckResult:
    """Resolve the best registry record and reconcile field-by-field."""

    started = time.perf_counter()
    try:
        provider = provider or build_austrian_registry_provider()
        provider_details = provider.telemetry_details()
        if extracted.registration_number:
            by_reg_no = await provider.get_company_by_registration_number(extracted.registration_number)
            if by_reg_no is not None:
                result = reconcile_company_data(extracted, by_reg_no, confidence_score=1.0)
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
            return _registry_result("No company name or registration number available for registry lookup.", registry_check_available=False)

        candidates = await provider.search_company(_build_search_query(extracted))
        best_match = choose_best_match(extracted, candidates)
        if best_match is None:
            result = _registry_result("No sufficiently confident registry match was found.", registry_check_available=True)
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
        return _registry_result("Austrian registry provider is not configured.", registry_check_available=False)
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
        return _registry_result("Registry provider failed; returning insufficient_data fallback.", registry_check_available=False)


def extracted_company_from_corporate_payload(payload: dict[str, Any]) -> ExtractedCompanyData | None:
    """Derive a minimal company lookup payload from the existing corporate response shape."""

    entities = payload.get("entities") or []
    graph = payload.get("graph") or {}
    target_entity_id = graph.get("target_entity_id")
    target_entity = next((entity for entity in entities if entity.get("id") == target_entity_id), None)
    company_entity = target_entity or next((entity for entity in entities if entity.get("type") == "company"), None)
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
            "address": company_entity.get("address"),
            "seat": None,
            "status": None,
            "managing_directors": managing_directors,
        }
    )


async def maybe_attach_registry_check(payload: dict[str, Any], provider: RegistryProvider | None = None) -> dict[str, Any]:
    """Attach a best-effort registry check to existing corporate payloads behind a feature flag."""

    if not ENABLE_AT_REGISTRY_AUTO_ENRICHMENT:
        return payload
    extracted_company = extracted_company_from_corporate_payload(payload)
    if extracted_company is None:
        payload["registry_check"] = RegistryCheckResult(
            overall_status="insufficient_data",
            confidence_score=0.0,
            registry_check_available=False,
            notes=["No company entity available for Austrian registry verification."],
        ).model_dump(mode="json")
        return payload
    try:
        result = await run_austrian_registry_check(extracted_company, provider=provider)
    except Exception as exc:
        log_event(
            logging.WARNING,
            "Unexpected Austrian registry-check failure was downgraded.",
            step="registry_check",
            status="degraded",
            upstream_service="austrian_registry",
            error_type=exc.__class__.__name__,
            details={
                "provider_name": getattr(provider, "provider_name", "unknown"),
                "request_success": False,
                "registry_check_available": False,
                "match_confidence": 0.0,
            },
        )
        result = _registry_result("Unexpected registry-check failure was downgraded to insufficient_data.", registry_check_available=False)
    payload["registry_check"] = result.model_dump(mode="json")
    return payload
