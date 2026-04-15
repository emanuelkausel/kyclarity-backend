"""Extraction endpoints."""

from fastapi import APIRouter, Depends, File, UploadFile

from api.dependencies import require_extract_access
from services.extraction_service import extract

router = APIRouter()


@router.post("/extract", dependencies=[Depends(require_extract_access)])
async def extract_route(files: list[UploadFile] = File(...)):
    return await extract(files)
