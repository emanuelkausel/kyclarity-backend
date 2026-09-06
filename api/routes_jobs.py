"""Async job endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, Request, UploadFile

from api.dependencies import require_job_create_access, require_job_read_access
from api.response_schemas import (
    JobProtocolErrorResponse,
    JobResultExpiredResponse,
    JobStatusResponse,
    JobStatusV2Response,
)
from config.runtime import JOB_ID_HEADER, UPLOAD_INTENT_DIGEST_HEADER
from services.job_handlers import create_job, create_job_v2, get_job, get_job_v2

router = APIRouter()


@router.post(
    "/jobs",
    dependencies=[Depends(require_job_create_access)],
    response_model=JobStatusResponse,
    status_code=202,
)
async def create_job_route(request: Request, files: list[UploadFile] = File(...)):
    """Preserve the original server-assigned job API for existing clients."""

    return await create_job(request, files)


@router.get(
    "/jobs/{job_id}",
    dependencies=[Depends(require_job_read_access)],
    response_model=JobStatusResponse,
)
async def get_job_route(request: Request, job_id: str):
    return await get_job(request, job_id)


@router.post(
    "/v2/jobs",
    dependencies=[Depends(require_job_create_access)],
    response_model=JobStatusV2Response,
    status_code=202,
    responses={
        200: {"model": JobStatusV2Response},
        400: {"model": JobProtocolErrorResponse},
        409: {"model": JobProtocolErrorResponse},
        410: {"model": JobResultExpiredResponse},
        503: {"model": JobProtocolErrorResponse},
    },
)
async def create_job_v2_route(
    request: Request,
    files: list[UploadFile] = File(...),
    x_job_id: Annotated[
        str | None,
        Header(
            alias=JOB_ID_HEADER,
            description="Required canonical lowercase RFC 4122 UUIDv4; invalid values receive a sanitized HTTP 400.",
        ),
    ] = None,
    x_upload_intent_digest: Annotated[
        str | None,
        Header(
            alias=UPLOAD_INTENT_DIGEST_HEADER,
            description="Required lowercase 64-character SHA-256 upload-intent digest; invalid values receive a sanitized HTTP 400.",
        ),
    ] = None,
):
    return await create_job_v2(
        request,
        files,
        job_id=x_job_id,
        intent_digest=x_upload_intent_digest,
    )


@router.get(
    "/v2/jobs/{job_id}",
    dependencies=[Depends(require_job_read_access)],
    response_model=JobStatusV2Response,
    responses={
        410: {"model": JobResultExpiredResponse},
        503: {"model": JobProtocolErrorResponse},
    },
)
async def get_job_v2_route(request: Request, job_id: str):
    return await get_job_v2(request, job_id)
