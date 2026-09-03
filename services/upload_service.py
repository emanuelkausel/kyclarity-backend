"""Upload validation and stream reading helpers.

These functions are isolated from the backend facade so extraction orchestration
can validate and consume uploads without depending on unrelated HTTP wiring.
"""

from __future__ import annotations

import logging
import os

from fastapi import HTTPException, UploadFile

from config.runtime import ALLOWED_CONTENT_TYPES, ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_BYTES
from domain.logging_utils import log_event


def validate_upload(file: UploadFile, raw: bytes) -> None:
    filename = file.filename or ""
    content_type = (file.content_type or "").lower()
    ext = os.path.splitext(filename.lower())[1]

    if not filename.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the maximum allowed size.")
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Uploaded file has an unsupported file type.")
    if content_type and content_type not in ALLOWED_CONTENT_TYPES and not content_type.startswith("text/"):
        raise HTTPException(status_code=415, detail="Uploaded file has an unsupported content type.")


async def read_upload_bytes(file: UploadFile) -> bytes:
    try:
        raw = await file.read()
    except Exception as exc:
        log_event(
            logging.ERROR,
            "Failed to read uploaded file",
            step="upload_read",
            status="failed",
            error_type=type(exc).__name__,
            exc_info=False,
        )
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.") from exc
    finally:
        try:
            await file.close()
        except Exception as exc:
            log_event(
                logging.WARNING,
                "Failed to close uploaded file stream",
                step="upload_close",
                status="failed",
                error_type=type(exc).__name__,
            )
    return raw
