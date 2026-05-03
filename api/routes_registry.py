"""Austrian registry cross-check endpoints."""

from fastapi import APIRouter, Depends

from api.dependencies import require_extract_access
from services.registry.schemas import RegistryCheckRequest
from services.registry.reconciliation import run_austrian_registry_check

router = APIRouter()


@router.post("/registry/at/check", dependencies=[Depends(require_extract_access)])
async def check_austrian_registry_route(request: RegistryCheckRequest):
    return (await run_austrian_registry_check(request.company)).model_dump(mode="json")
