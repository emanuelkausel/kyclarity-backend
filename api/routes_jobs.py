"""Async job endpoints."""

from fastapi import APIRouter, Depends, File, Request, UploadFile

from api.dependencies import require_job_create_access, require_job_read_access
from services.backend_service import create_job, get_job

router = APIRouter()


@router.post("/jobs", dependencies=[Depends(require_job_create_access)])
async def create_job_route(request: Request, files: list[UploadFile] = File(...)):
    return await create_job(request, files)


@router.get("/jobs/{job_id}", dependencies=[Depends(require_job_read_access)])
async def get_job_route(request: Request, job_id: str):
    return await get_job(request, job_id)
