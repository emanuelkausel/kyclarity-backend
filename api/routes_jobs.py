"""Async job endpoints."""

from fastapi import APIRouter, Depends, File, Request, UploadFile

from api.dependencies import require_job_create_access, require_job_read_access
from services.job_handlers import create_job, get_job
from api.response_schemas import JobStatusResponse

router = APIRouter()


@router.post(
    "/jobs",
    dependencies=[Depends(require_job_create_access)],
    response_model=JobStatusResponse,
    status_code=202,
)
async def create_job_route(request: Request, files: list[UploadFile] = File(...)):
    return await create_job(request, files)


@router.get(
    "/jobs/{job_id}",
    dependencies=[Depends(require_job_read_access)],
    response_model=JobStatusResponse,
)
async def get_job_route(request: Request, job_id: str):
    return await get_job(request, job_id)
