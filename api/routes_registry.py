"""Austrian registry cross-check endpoints."""

from fastapi import APIRouter, Depends, Request

from api.dependencies import require_extract_access
from services.registry.schemas import RegistryCheckRequest
from services.registry.reconciliation import run_austrian_registry_check
from services.registry.firmenakte_client import FirmenakteClient
from services.registry.firmenakte_integration import run_firmenakte_registry_check
from services.registry.schemas import RegistryCheckResult
from config.runtime import AT_REGISTRY_PROVIDER, ENABLE_AT_REGISTRY_CHECK, ENABLE_FIRMENAKTE_PROVIDER

router = APIRouter()


def get_firmenakte_client(request: Request) -> FirmenakteClient | None:
    """Return the lifespan-owned client while remaining overrideable in tests."""

    return getattr(request.app.state, "firmenakte_client", None)


@router.post(
    "/registry/at/check",
    dependencies=[Depends(require_extract_access)],
    response_model=RegistryCheckResult,
)
async def check_austrian_registry_route(
    request: RegistryCheckRequest,
    firmenakte_client: FirmenakteClient | None = Depends(get_firmenakte_client),
):
    if not ENABLE_AT_REGISTRY_CHECK:
        return RegistryCheckResult(
            overall_status="insufficient_data",
            confidence_score=0.0,
            registry_check_available=False,
            target_entity_id=request.requested_target_entity_id,
            source_document_id=request.requested_source_document_id,
            notes=["Austrian registry checks are disabled."],
        ).model_dump(mode="json")
    if AT_REGISTRY_PROVIDER == "firmenakte":
        if not ENABLE_FIRMENAKTE_PROVIDER:
            return RegistryCheckResult(
                overall_status="insufficient_data",
                confidence_score=0.0,
                registry_check_available=False,
                target_entity_id=request.requested_target_entity_id,
                source_document_id=request.requested_source_document_id,
                notes=["The configured Austrian registry provider is disabled."],
            ).model_dump(mode="json")
        result = await run_firmenakte_registry_check(
            request.company,
            firmenakte_client,
            lookup_registration_number=request.lookup_registration_number,
            target_entity_id=request.requested_target_entity_id,
            source_document_id=request.requested_source_document_id,
        )
    else:
        result = await run_austrian_registry_check(
            request.company,
            target_entity_id=request.requested_target_entity_id,
            source_document_id=request.requested_source_document_id,
        )
    return result.model_dump(mode="json")
