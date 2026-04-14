"""Operational endpoints with privacy-safe defaults."""

from fastapi import APIRouter, Depends, File, UploadFile

from api.dependencies import require_api_key, require_debug_access
from services.backend_service import debug_pipeline, root, upstream_health

router = APIRouter()


@router.get("/health")
def health_route():
    return root()


@router.get("/health/upstreams", dependencies=[Depends(require_api_key)])
def upstream_health_route():
    return upstream_health()


@router.post("/debug/pipeline", dependencies=[Depends(require_api_key), Depends(require_debug_access)])
async def debug_pipeline_route(stage: str = "ingestion", files: list[UploadFile] = File(...)):
    return await debug_pipeline(stage, files)


@router.get("/")
def root_route():
    return root()
