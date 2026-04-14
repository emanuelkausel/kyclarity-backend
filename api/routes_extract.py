"""Extraction endpoints."""

from fastapi import APIRouter, Depends, File, UploadFile

from api.dependencies import require_api_key
from services.backend_service import extract

router = APIRouter()


@router.post("/extract", dependencies=[Depends(require_api_key)])
async def extract_route(files: list[UploadFile] = File(...)):
    return await extract(files)
