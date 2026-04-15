"""Operational endpoints with privacy-safe defaults."""

from fastapi import APIRouter, Depends, File, UploadFile

from api.dependencies import (
    require_admin_ops_access,
    require_debug_scope_access,
    require_debug_token_if_enabled,
)
from services.operations_service import debug_pipeline, root, upstream_health

router = APIRouter()


@router.get("/health")
def health_route():
    return root()


@router.get("/health/upstreams", dependencies=[Depends(require_admin_ops_access)])
def upstream_health_route():
    return upstream_health()


@router.post(
    "/debug/pipeline",
    dependencies=[Depends(require_debug_scope_access), Depends(require_debug_token_if_enabled)],
)
async def debug_pipeline_route(stage: str = "ingestion", files: list[UploadFile] = File(...)):
    return await debug_pipeline(stage, files)


@router.api_route("/", methods=["GET", "HEAD"])
def root_route():
    return root()
