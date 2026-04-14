"""KYClarity backend entrypoint and orchestration layer.

This module wires together upload validation, document ingestion, OpenAI
structured extraction, post-processing, and deterministic UBO analysis. The
domain-specific parsing lives in helper modules, while this file keeps the
request lifecycle and operational safeguards visible in one place.
"""

from __future__ import annotations

import asyncio
import base64
from collections import defaultdict
import difflib
import hashlib
import io
import json
import logging
import os
import random
import re
import secrets
import time
import unicodedata
import uuid
import zipfile
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from xml.etree import ElementTree as ET

import pdfplumber
import pytesseract
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError
from pdf2image import convert_from_bytes
from PIL import Image, ImageOps
from pydantic import BaseModel, ValidationError
from starlette.middleware.base import BaseHTTPMiddleware

# Shared domain heuristics live outside this file so the entrypoint can focus
# on orchestration instead of hard-coded legal-form tables.
from config.jurisdictions import (
    CAPITAL_LABEL_PATTERNS as CONFIG_CAPITAL_LABEL_PATTERNS,
    JURISDICTIONS_CONFIG,
    OWNERSHIP_TERMS,
    detect_legal_form,
    strip_person_titles,
)
from parsers import share_capital as share_capital_parser
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship

from config.runtime import *  # noqa: F401,F403 - compatibility facade re-exports runtime settings and dataclasses
from domain.logging_utils import *  # noqa: F401,F403 - compatibility facade for handlers and structured logging
from domain.normalization import *  # noqa: F401,F403 - compatibility facade for pure name and endpoint normalization helpers
from domain.privacy import *  # noqa: F401,F403 - compatibility facade for privacy boundaries
from domain.deduplication import *  # noqa: F401,F403 - compatibility facade for semantic dedupe helpers
from domain.relationship_resolution import *  # noqa: F401,F403 - compatibility facade for graph repair helpers
from domain.target_resolution import *  # noqa: F401,F403 - compatibility facade for target selection helpers
from services.cache_service import *  # noqa: F401,F403 - compatibility facade for short-lived extraction caching
from services.extraction_service import *  # noqa: F401,F403 - compatibility facade for extraction orchestration
from services.ingestion_service import *  # noqa: F401,F403 - compatibility facade for ingestion/routing helpers
from services.job_service import *  # noqa: F401,F403 - compatibility facade for async job state helpers
from services.openai_service import *  # noqa: F401,F403 - compatibility facade for upstream client helpers
from services.parser_service import *  # noqa: F401,F403 - compatibility facade for parser-first register extraction helpers
from services.postprocess_service import *  # noqa: F401,F403 - compatibility facade for final payload assembly
from services.routing_service import *  # noqa: F401,F403 - compatibility facade for extraction strategy helpers
from services.ubo_service import *  # noqa: F401,F403 - compatibility facade for deterministic UBO derivation


def build_job_error_payload(exc: Exception) -> dict[str, Any]:
    error_payload: dict[str, Any] = {
        "code": "processing_error",
        "message": "Document processing failed.",
        "request_id": request_id_ctx.get(),
    }
    if isinstance(exc, UpstreamServiceError):
        error_payload.update(
            {
                "code": "upstream_error",
                "message": str(exc.detail),
                "stage": "entity_extraction",
                "type": exc.error_kind,
                "upstream_service": exc.upstream_service,
            }
        )
        public_details = public_error_details(exc.details)
        error_payload["details"] = public_details or str(exc.detail)
    elif isinstance(exc, asyncio.TimeoutError):
        error_payload.update(
            {
                "message": "Document processing timed out.",
                "type": "timeout",
                "details": "Background processing exceeded the allowed execution window.",
            }
        )
    elif isinstance(exc, HTTPException):
        error_payload.update(
            {
                "message": str(exc.detail),
                "type": "upstream_timeout" if exc.status_code == 504 else "http_error",
                "details": str(exc.detail),
            }
        )
    else:
        error_payload.update({"type": exc.__class__.__name__, "details": str(exc)})
    return error_payload


def privacy_transform_text_for_upstream(text: str) -> str:
    """Apply optional minimization/pseudonymization before upstream model calls.

    The hook is intentionally conservative. By default it only strips
    unnecessary provenance fields such as filenames; stronger pseudonymization
    is opt-in because it can reduce extraction quality on registry documents.
    """

    transformed = text or ""
    # Filenames are rarely required for extraction quality, but they can be
    # customer-identifying metadata. Strip them before every upstream call.
    transformed = re.sub(r"(?im)^\s*-\s*source_files?:\s*.*$", "", transformed)
    transformed = re.sub(r"(?im)^\s*-\s*source_file:\s*.*$", "", transformed)
    transformed = re.sub(r"\[source_file=[^\]]+\s+", "[", transformed)
    if PRIVACY_ENABLE_PSEUDONYMIZATION:
        transformed = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[DATE]", transformed)
        transformed = re.sub(r"\bFN\s*\d+[A-Za-z]?\b", "[REGISTRATION]", transformed, flags=re.I)
        transformed = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", transformed)
    transformed = re.sub(r"\n{3,}", "\n\n", transformed)
    return transformed


PARTNERSHIP_LEGAL_FORM_PATTERN = re.compile(
    r"\b("
    r"gmbh\s*&\s*co\s*kg|"
    r"kommanditgesellschaft|"
    r"kommanditist(?:/in)?|"
    r"komplement(?:aer|[aä])r?(?:in)?|"
    r"unbeschr(?:aenkt|[aä]nkt)\s+haftende(?:/r)?\s+gesellschafter(?:/in)?|"
    r"offene\s+gesellschaft|"
    r"offene\s+handelsgesellschaft|"
    r"\bkg\b|"
    r"\bog\b|"
    r"\bohg\b|"
    r"limited\s+partnership|"
    r"general\s+partner|"
    r"limited\s+partner"
    r")\b",
    re.I,
)

PARTNERSHIP_LIMITED_PARTNER_PATTERN = re.compile(
    r"\b(kommanditist(?:/in)?|limited\s+partner|haftsumme)\b",
    re.I,
)

PARTNERSHIP_GENERAL_PARTNER_PATTERN = re.compile(
    r"\b(komplement(?:aer|[aä])r?(?:in)?|general\s+partner|unbeschr(?:aenkt|[aä]nkt)\s+haftende(?:/r)?\s+gesellschafter(?:/in)?)\b",
    re.I,
)


def person_birth_token(entity: Entity) -> str:
    return (
        extract_embedded_date(entity.name)
        or extract_embedded_date(entity.canonical_name)
        or extract_embedded_date(entity.evidence_text)
        or ""
    )


def is_likely_ocr_person_name_variant(a: Entity, b: Entity) -> bool:
    if a.entity_type != "person" or b.entity_type != "person":
        return False
    a_tokens = [token for token in person_name_tokens(a.name) if token not in PERSON_SUFFIX_TOKENS]
    b_tokens = [token for token in person_name_tokens(b.name) if token not in PERSON_SUFFIX_TOKENS]
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    if a_tokens[0] != b_tokens[0]:
        return False
    if person_birth_token(a) != person_birth_token(b) or not person_birth_token(a):
        return False
    a_last = a_tokens[-1]
    b_last = b_tokens[-1]
    if a_last == b_last:
        return True
    similarity = difflib.SequenceMatcher(None, a_last, b_last).ratio()
    return similarity >= 0.88 and abs(len(a_last) - len(b_last)) <= 1


def entity_merge_priority(entity: Entity) -> tuple[int, int, int, int, int]:
    return (
        confidence_rank(entity.confidence),
        1 if entity.registration_number else 0,
        1 if person_birth_token(entity) else 0,
        1 if entity.address else 0,
        len(normalize_whitespace(entity.evidence_text or entity.name or "")),
    )


def validate_runtime_configuration() -> None:
    api_key = get_api_key()
    if not api_key:
        msg = "Missing required environment variable: KYCLARITY_API_KEY"
        if is_production_environment():
            log_event(logging.CRITICAL, msg, step="startup", status="failed")
            raise RuntimeError(msg)
        log_event(logging.WARNING, msg, step="startup", status="degraded")
        return

    log_event(logging.INFO, "API key auth is active for /extract endpoint", step="startup", status="ready")
    log_event(
        logging.INFO,
        f"OpenAI request configuration active (model={OPENAI_MODEL}, service_tier={OPENAI_SERVICE_TIER})",
        step="startup",
        status="ready",
    )


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request-scoped metadata so logs and error responses stay correlated."""

    async def dispatch(self, request: Request, call_next):
        purge_expired_jobs()
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        request.state.request_id = request_id

        request_token = request_id_ctx.set(request_id)
        method_token = request_method_ctx.set(request.method)
        path_token = request_path_ctx.set(request.url.path)
        started = time.perf_counter()

        log_event(logging.INFO, "Request started", step="request", status="started")
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - started) * 1000
            response.headers[REQUEST_ID_HEADER] = request_id
            log_event(
                logging.INFO,
                f"Request completed with status {response.status_code}",
                step="request",
                status="completed",
                duration_ms=duration_ms,
            )
            return response
        finally:
            request_id_ctx.reset(request_token)
            request_method_ctx.reset(method_token)
            request_path_ctx.reset(path_token)


async def startup_event() -> None:
    validate_runtime_configuration()


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    request_id = get_request_id_from_state(request)
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    status_code = exc.status_code
    extra_error_fields = None
    if isinstance(exc, UpstreamServiceError):
        extra_error_fields = {
            "stage": exc.stage,
            "upstream_service": exc.upstream_service,
            "type": exc.error_kind,
            "details": exc.details,
            "upstream_status_code": exc.upstream_status_code,
            "model": exc.model,
            "retry_attempt": exc.retry_attempt,
        }
    log_event(
        logging.WARNING if status_code < 500 else logging.ERROR,
        detail,
        step="http_exception",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        upstream_service=getattr(exc, "upstream_service", None),
        response_status=status_code,
        details=getattr(exc, "details", None),
    )
    return build_error_response(
        status_code,
        error_code_for_status(status_code),
        detail,
        request_id,
        extra_error_fields=extra_error_fields,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = get_request_id_from_state(request)
    sanitized_errors = [{"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")} for err in exc.errors()]
    log_event(
        logging.WARNING,
        f"Validation failed: {sanitized_errors}",
        step="validation",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
    )
    return build_error_response(422, error_code_for_status(422), "Invalid request payload.", request_id)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = get_request_id_from_state(request)
    log_event(
        logging.ERROR,
        "Unhandled internal server error",
        step="unhandled_exception",
        status="failed",
        request=request,
        error_type=type(exc).__name__,
        exc_info=True,
    )
    return build_error_response(500, "internal_server_error", "Internal server error.", request_id)


def extract_text_with_pdfplumber(pdf_bytes: bytes) -> list[str]:
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        log_event(logging.INFO, f"pdfplumber extracted {len(pages)} pages", step="extract_pdf", status="ok")
        return pages
    except Exception:
        log_event(
            logging.ERROR,
            "pdfplumber extraction failed",
            step="extract_pdf",
            status="failed",
            error_type="PDFExtractionError",
            exc_info=True,
        )
        return []


def extract_text_with_ocr(pdf_bytes: bytes, lang: str = "deu+eng") -> list[str]:
    try:
        images = convert_from_bytes(pdf_bytes)
        texts = [pytesseract.image_to_string(img, lang=lang) for img in images]
        log_event(logging.INFO, f"OCR extracted {len(texts)} pages", step="extract_ocr", status="ok")
        return texts
    except Exception:
        log_event(
            logging.ERROR,
            "OCR extraction failed",
            step="extract_ocr",
            status="failed",
            error_type="OCRExtractionError",
            exc_info=True,
        )
        return []


def extract_text_from_generic_bytes(raw: bytes, filename: str, content_type: str) -> str:
    filename = (filename or "").lower()
    content_type = (content_type or "").lower()
    ext = os.path.splitext(filename)[1]

    if ext in {".txt", ".csv", ".json", ".md"} or content_type.startswith("text/"):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="ignore")

    if ext == ".docx" or content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        try:
            from docx import Document

            doc = Document(io.BytesIO(raw))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception:
            log_event(
                logging.WARNING,
                "DOCX library extraction failed; attempting XML fallback",
                step="extract_docx",
                status="fallback",
                error_type="DocumentExtractionError",
                exc_info=True,
            )
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    xml_bytes = archive.read("word/document.xml")
                root = ET.fromstring(xml_bytes)
                text_nodes = []
                for node in root.iter():
                    if not node.tag.endswith("}t") or not node.text:
                        continue
                    normalized = normalize_whitespace(node.text)
                    if normalized:
                        text_nodes.append(normalized)
                if text_nodes:
                    return "\n".join(text_nodes)
            except Exception:
                log_event(
                    logging.ERROR,
                    "DOCX XML fallback extraction failed",
                    step="extract_docx",
                    status="failed",
                    error_type="DocumentExtractionError",
                    exc_info=True,
                )

    if ext == ".pptx" or content_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        try:
            from pptx import Presentation

            prs = Presentation(io.BytesIO(raw))
            texts: list[str] = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        texts.append(shape.text)
            return "\n".join(texts)
        except Exception:
            log_event(
                logging.ERROR,
                "PPTX extraction failed",
                step="extract_pptx",
                status="failed",
                error_type="PresentationExtractionError",
                exc_info=True,
            )

    if content_type.startswith("image/") or ext in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
        try:
            with Image.open(io.BytesIO(raw)) as image:
                return pytesseract.image_to_string(image.convert("RGB"), lang="deu+eng")
        except Exception:
            log_event(
                logging.ERROR,
                "Image OCR failed",
                step="extract_image",
                status="failed",
                error_type="ImageExtractionError",
                exc_info=True,
            )

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="ignore")


def detect_input_kind(filename: str, content_type: str) -> str:
    """Map an upload to the coarse ingestion family used by the routing layer."""

    ext = os.path.splitext((filename or "").lower())[1]
    content_type = (content_type or "").lower()
    if ext == ".pdf" or content_type == "application/pdf":
        return "pdf"
    if content_type.startswith("image/") or ext in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}:
        return "image"
    return "text"


def extract_text_from_text_file(raw: bytes, filename: str, content_type: str) -> list[DocumentSegment]:
    """Wrap plain-text extraction in the same segment structure used for PDFs."""

    text = extract_text_from_generic_bytes(raw, filename, content_type).strip()
    if not text:
        return []
    return [DocumentSegment(source_file=filename or None, page=None, text=text)]


def _image_resampling_filter() -> int:
    resampling = getattr(Image, "Resampling", None)
    if resampling is not None:
        return resampling.LANCZOS
    return Image.LANCZOS


def _flatten_image_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def _resize_image_to_max_dimension(image: Image.Image, max_dimension: int) -> Image.Image:
    if max(image.size) <= max_dimension:
        return image
    scale = max_dimension / max(image.size)
    resized = (
        max(1, int(round(image.width * scale))),
        max(1, int(round(image.height * scale))),
    )
    return image.resize(resized, _image_resampling_filter())


def _encode_image_bytes(image: Image.Image, *, format_name: str, quality: int | None = None) -> bytes:
    buffer = io.BytesIO()
    save_kwargs: dict[str, Any] = {"format": format_name}
    if format_name == "JPEG":
        save_kwargs.update({"quality": quality or 85, "optimize": True, "progressive": True})
    image.save(buffer, **save_kwargs)
    return buffer.getvalue()


def image_to_multimodal_data_url(image: Image.Image) -> tuple[str, str]:
    """Serialize document images conservatively so multimodal requests stay under guardrails.

    Large scans and phone photos carry a lot of redundant bytes. Downscaling and
    controlled JPEG compression materially reduce latency/cost and avoid 413
    failures without changing the document semantics the model needs.
    """

    normalized = _resize_image_to_max_dimension(
        _flatten_image_to_rgb(ImageOps.exif_transpose(image)),
        MULTIMODAL_IMAGE_MAX_DIMENSION,
    )
    target_bytes = min(OPENAI_MAX_BASE64_BYTES, MULTIMODAL_IMAGE_TARGET_BYTES)

    png_bytes = _encode_image_bytes(normalized, format_name="PNG")
    if len(png_bytes) <= target_bytes:
        encoded = base64.b64encode(png_bytes).decode("ascii")
        return "image/png", f"data:image/png;base64,{encoded}"

    jpeg_candidate = normalized
    last_jpeg_bytes = b""
    quality_steps = (85, 75, 65, 55, MULTIMODAL_IMAGE_MIN_JPEG_QUALITY)
    while True:
        for quality in quality_steps:
            jpeg_bytes = _encode_image_bytes(jpeg_candidate, format_name="JPEG", quality=quality)
            last_jpeg_bytes = jpeg_bytes
            if len(jpeg_bytes) <= target_bytes:
                encoded = base64.b64encode(jpeg_bytes).decode("ascii")
                return "image/jpeg", f"data:image/jpeg;base64,{encoded}"
        if max(jpeg_candidate.size) <= MULTIMODAL_IMAGE_MIN_DIMENSION:
            break
        next_dimension = max(MULTIMODAL_IMAGE_MIN_DIMENSION, int(max(jpeg_candidate.size) * 0.82))
        if next_dimension >= max(jpeg_candidate.size):
            break
        jpeg_candidate = _resize_image_to_max_dimension(jpeg_candidate, next_dimension)

    encoded = base64.b64encode(last_jpeg_bytes or png_bytes).decode("ascii")
    mime_type = "image/jpeg" if last_jpeg_bytes else "image/png"
    return mime_type, f"data:{mime_type};base64,{encoded}"


def build_visual_page_from_image(raw: bytes, filename: str) -> VisualDocumentPage:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            mime_type, data_url = image_to_multimodal_data_url(image)
    except Exception as exc:
        log_event(
            logging.ERROR,
            "Image validation failed",
            step="image_validate",
            status="failed",
            error_type=type(exc).__name__,
            exc_info=True,
        )
        raise HTTPException(status_code=400, detail="Uploaded image is invalid or corrupted.") from exc
    return VisualDocumentPage(source_file=filename or None, page=1, mime_type=mime_type, data_url=data_url)


def extract_text_from_pdf(raw: bytes, filename: str) -> list[DocumentSegment]:
    """Extract machine-readable PDF text without invoking OCR or vision."""

    pages = extract_text_with_pdfplumber(raw)
    return [
        DocumentSegment(source_file=filename or None, page=index + 1, text=page_text.strip())
        for index, page_text in enumerate(pages)
        if page_text.strip()
    ]


def render_pdf_pages_to_images(
    raw: bytes,
    filename: str,
    pages: list[int],
    *,
    dpi: int = PDF_RENDER_DPI,
    max_pages: int = MAX_VISUAL_PAGES,
) -> list[VisualDocumentPage]:
    """Render selected PDF pages to images while enforcing hard safety limits."""

    rendered_pages: list[VisualDocumentPage] = []
    selected_pages = list(pages)
    total_pages = len(selected_pages)
    if total_pages > max_pages:
        selected_pages = selected_pages[:max_pages]
        log_event(
            logging.INFO,
            (
                f"Truncated rendered visual pages from {total_pages} to {len(selected_pages)} "
                f"(max_visual_pages={max_pages})"
            ),
            step="visual_pages_truncated",
            status="ok",
        )

    for page_number in selected_pages:
        try:
            images = convert_from_bytes(raw, dpi=dpi, first_page=page_number, last_page=page_number)
        except Exception as exc:
            log_event(
                logging.ERROR,
                f"Failed to render PDF page {page_number}",
                step="pdf_render",
                status="failed",
                error_type=type(exc).__name__,
                exc_info=True,
            )
            raise HTTPException(status_code=400, detail="Uploaded PDF is invalid or could not be rendered.") from exc
        if not images:
            continue
        mime_type, data_url = image_to_multimodal_data_url(images[0])
        rendered_pages.append(
            VisualDocumentPage(
                source_file=filename or None,
                page=page_number,
                mime_type=mime_type,
                data_url=data_url,
            )
        )
    return rendered_pages


def inspect_pdf_character(raw: bytes, filename: str) -> PdfInspectionResult:
    """Classify a PDF as text, vision, or hybrid using cheap deterministic signals."""

    pages = extract_text_with_pdfplumber(raw)
    page_count = len(pages)
    text_segments = [
        DocumentSegment(source_file=filename or None, page=index + 1, text=page_text.strip())
        for index, page_text in enumerate(pages)
        if page_text.strip()
    ]
    page_lengths = [len(normalize_whitespace(page_text)) for page_text in pages]
    total_text_chars = sum(page_lengths)
    low_text_pages = [index + 1 for index, length in enumerate(page_lengths) if length <= PDF_LOW_TEXT_PAGE_CHARS]
    substantial_text_pages = [index + 1 for index, length in enumerate(page_lengths) if length >= PDF_SUBSTANTIAL_TEXT_PAGE_CHARS]
    low_ratio = len(low_text_pages) / max(page_count, 1)
    substantial_ratio = len(substantial_text_pages) / max(page_count, 1)

    # Bias toward the vision path when a PDF looks heavily scanned. Missing a
    # table because we trusted sparse text extraction is usually worse than
    # paying the extra multimodal cost for a genuinely image-first document.
    if total_text_chars < PDF_MIN_TEXT_CHARS_TOTAL or low_ratio >= 0.8:
        pipeline = "vision"
    elif substantial_ratio >= 0.7 and low_ratio <= 0.2:
        pipeline = "text"
    else:
        pipeline = "hybrid"

    return PdfInspectionResult(
        text_segments=text_segments,
        total_text_chars=total_text_chars,
        page_count=page_count,
        low_text_pages=low_text_pages,
        substantial_text_pages=substantial_text_pages,
        pipeline=pipeline,
    )


def _extract_message_content(response: Any) -> str:
    if getattr(response, "output_text", None):
        return response.output_text
    try:
        output_items = getattr(response, "output", []) or []
        for item in output_items:
            if getattr(item, "type", None) == "message":
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", None) in {"output_text", "text"}:
                        text = getattr(content, "text", None)
                        if text:
                            return text
        raise ValueError("Upstream response missing text output")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Upstream response missing text output") from exc


def build_json_schema(schema_model: type[BaseModel], schema_name: str) -> dict[str, Any]:
    def make_openai_strict_schema(node: Any) -> Any:
        if isinstance(node, dict):
            transformed = {key: make_openai_strict_schema(value) for key, value in node.items() if key != "default"}
            if transformed.get("type") == "object":
                properties = transformed.get("properties", {})
                transformed["required"] = list(properties.keys())
                transformed.setdefault("additionalProperties", False)
            return transformed
        if isinstance(node, list):
            return [make_openai_strict_schema(item) for item in node]
        return node

    return {
        "type": "json_schema",
        "name": schema_name,
        "schema": make_openai_strict_schema(schema_model.model_json_schema()),
        "strict": True,
    }


# ---------------------------------------------------------------------------
# Deterministic graph normalization
# ---------------------------------------------------------------------------
#
# Everything below takes raw extraction candidates and turns them into one
# coherent ownership graph. This is where the backend enforces stable IDs,
# dedupe, endpoint repair, percentage precedence, and final graph consistency.
#
def normalize_entity(entity: Entity) -> Entity:
    payload = entity.model_dump()
    normalized_name = re.sub(r"\s+", " ", entity.name).strip()
    if entity.entity_type == "person":
        normalized_name = strip_person_birth_details(strip_person_titles(normalized_name)) or normalized_name
    payload["name"] = normalized_name
    payload["canonical_name"] = canonicalize_name(strip_person_birth_details(strip_person_titles(entity.canonical_name or normalized_name)))
    payload["registration_number"] = payload.get("registration_number") or extract_registration_number(entity.evidence_text)
    payload["jurisdiction"] = detect_entity_jurisdiction(entity)
    return Entity.model_validate(payload)


def normalize_relationship(relationship: Relationship) -> Relationship:
    """Normalize relationship payloads without inventing unsupported ownership facts."""

    payload = relationship.model_dump()
    payload["from_entity_name"] = normalize_whitespace(relationship.from_entity_name)
    payload["to_entity_name"] = normalize_whitespace(relationship.to_entity_name)
    payload["ownership_percent"] = normalize_ownership_percent(relationship.ownership_percent)
    evidence_lower = (payload.get("evidence_text") or "").lower()
    partnership_role = partnership_role_from_evidence(payload.get("evidence_text"))
    if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
        payload["relationship_type"] = partnership_role
    if relationship.relationship_type == "director_of" and re.search(r"geschäftsführer|geschaeftsfuehrer|\bgf\b|managing director|g[ée]rant", evidence_lower, re.I):
        payload["relationship_type"] = "managing_director_of"
    if relationship.relationship_type in {"other_role", "director_of"} and re.search(r"kommanditist|limited partner", evidence_lower, re.I):
        payload["relationship_type"] = "limited_partner_of"
    if relationship.relationship_type in {"other_role", "director_of", "controls"} and re.search(r"komplement[aä]r|general partner", evidence_lower, re.I):
        payload["relationship_type"] = "general_partner_of"
    if relationship.relationship_type == "beneficiary_of" and re.search(r"stiftung|foundation", evidence_lower, re.I):
        payload["relationship_type"] = "beneficiary_of_foundation"
    if relationship.relationship_type == "trustee_of" and re.search(r"stiftungsvorstand|foundation board|stiftungsrat|trustee", evidence_lower, re.I):
        payload["relationship_type"] = "foundation_board_member_of"
    if relationship.relationship_type == "settlor_of" and re.search(r"stifter|founder", evidence_lower, re.I):
        payload["relationship_type"] = "founder_of_foundation"
    if payload["ownership_percent"] is not None and payload["relationship_type"] != "owns":
        if payload["relationship_type"] == "shareholder_of":
            payload["relationship_type"] = "owns"
        else:
            payload["ownership_percent"] = None
    if payload["ownership_percent"] is not None and payload["relationship_type"] == "owns":
        evidence = payload.get("evidence_text") or ""
        if "%" not in evidence and "percent" not in evidence.lower():
            hints = extract_ownership_row_hints(evidence)
            if hints:
                payload["evidence_text"] = max(hints, key=len)
    return Relationship.model_validate(payload)


def choose_preferred_value(current: Any, candidate: Any) -> Any:
    if current in (None, "", []):
        return candidate
    if candidate in (None, "", []):
        return current
    if isinstance(current, str) and isinstance(candidate, str):
        return candidate if len(candidate) > len(current) else current
    if isinstance(current, list) and isinstance(candidate, list):
        return candidate if len(candidate) > len(current) else current
    return current


def entity_similarity(a: Entity, b: Entity) -> float:
    if a.entity_type != b.entity_type:
        return 0.0
    if a.entity_type == "person":
        return difflib.SequenceMatcher(None, person_core_name(a.name), person_core_name(b.name)).ratio()
    return difflib.SequenceMatcher(None, company_core_name(a.name), company_core_name(b.name)).ratio()


def person_names_conflict(a: Entity, b: Entity) -> bool:
    a_tokens = person_name_tokens(a.name)
    b_tokens = person_name_tokens(b.name)
    if not a_tokens or not b_tokens:
        return True
    if is_likely_ocr_person_name_variant(a, b):
        return False
    if (a_tokens[-1] in PERSON_SUFFIX_TOKENS) != (b_tokens[-1] in PERSON_SUFFIX_TOKENS):
        return True
    if a_tokens[-1] != b_tokens[-1] and a_tokens[-1] not in PERSON_SUFFIX_TOKENS and b_tokens[-1] not in PERSON_SUFFIX_TOKENS:
        return True
    a_base = [token for token in a_tokens if token not in PERSON_SUFFIX_TOKENS]
    b_base = [token for token in b_tokens if token not in PERSON_SUFFIX_TOKENS]
    if not a_base or not b_base:
        return True
    if a_base[0] != b_base[0] or a_base[-1] != b_base[-1]:
        return True
    return False


def company_names_conflict(a: Entity, b: Entity) -> bool:
    a_core = company_core_name(a.name)
    b_core = company_core_name(b.name)
    if not a_core or not b_core:
        return True
    a_tokens = a_core.split()
    b_tokens = b_core.split()
    shared = set(a_tokens) & set(b_tokens)
    return not shared


def metadata_blocks_entity_dedupe(a: Entity, b: Entity) -> bool:
    if a.registration_number and b.registration_number and a.registration_number != b.registration_number:
        return True
    if a.entity_type == "person":
        if a.jurisdiction and b.jurisdiction and a.jurisdiction != b.jurisdiction:
            return True
        if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
            return True
    if (
        a.jurisdiction
        and b.jurisdiction
        and a.jurisdiction != b.jurisdiction
        and entity_similarity(a, b) < 0.98
    ):
        return True
    if a.address and b.address and normalize_whitespace(a.address).lower() != normalize_whitespace(b.address).lower():
        return entity_similarity(a, b) < 0.98
    return False


def should_deduplicate_entity_pair(a: Entity, b: Entity) -> bool:
    if a.entity_type != b.entity_type or metadata_blocks_entity_dedupe(a, b):
        return False
    if a.canonical_name == b.canonical_name:
        return True

    if a.entity_type == "person":
        if person_names_conflict(a, b):
            return False
        return (
            person_core_name(a.name) == person_core_name(b.name)
            or is_likely_ocr_person_name_variant(a, b)
            or entity_similarity(a, b) >= 0.95
            or (
                a.address
                and b.address
                and normalize_whitespace(a.address).lower() == normalize_whitespace(b.address).lower()
                and entity_similarity(a, b) >= 0.93
            )
        )

    if company_names_conflict(a, b):
        return False
    return (
        company_core_name(a.name) == company_core_name(b.name)
        or entity_similarity(a, b) >= 0.93
        or (
            a.registration_number
            and b.registration_number
            and a.registration_number == b.registration_number
        )
    )


def merge_semantic_entity_pair(current: Entity, candidate: Entity) -> Entity:
    chosen = candidate if entity_merge_priority(candidate) > entity_merge_priority(current) else current
    fallback = current if chosen is candidate else candidate
    if not chosen.registration_number and fallback.registration_number:
        chosen, fallback = fallback, chosen
    payload = chosen.model_dump()
    for field in ("registration_number", "jurisdiction", "address", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    payload["canonical_name"] = choose_preferred_value(payload.get("canonical_name"), fallback.canonical_name)
    return Entity.model_validate(payload)


def base_entity_key(entity: Entity) -> tuple[str, str]:
    if entity.entity_type == "person":
        tokens = [token for token in person_name_tokens(entity.name) if token not in PERSON_SUFFIX_TOKENS]
        birth_token = person_birth_token(entity)
        if tokens and birth_token:
            key = f"{tokens[0]} {birth_token}"
        else:
            key = person_core_name(entity.name)
    else:
        key = company_core_name(entity.name)
    return entity.entity_type, key[:12]


def deduplicate_entities(entities: list[Entity]) -> list[Entity]:
    """Apply conservative semantic deduplication before exact merging."""

    buckets: dict[tuple[str, str], list[Entity]] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        buckets.setdefault(base_entity_key(normalized), []).append(normalized)

    deduped: list[Entity] = []
    for bucket in buckets.values():
        bucket_deduped: list[Entity] = []
        for entity in bucket:
            for index, current in enumerate(bucket_deduped):
                if should_deduplicate_entity_pair(current, entity):
                    bucket_deduped[index] = merge_semantic_entity_pair(current, entity)
                    break
            else:
                bucket_deduped.append(entity)
        deduped.extend(bucket_deduped)

    log_event(
        logging.INFO,
        f"Entity semantic dedupe reduced {len(entities)} to {len(deduped)}",
        step="entity_dedupe",
        status="ok",
    )
    return deduped


def should_deduplicate_relationship_pair(a: Relationship, b: Relationship) -> bool:
    if a.relationship_type != b.relationship_type:
        return False
    if a.ownership_percent != b.ownership_percent:
        return False
    if a.ownership_basis != b.ownership_basis and "unknown" not in {a.ownership_basis, b.ownership_basis}:
        return False
    from_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.from_entity_name), normalize_relationship_endpoint_name(b.from_entity_name)
    ).ratio()
    to_similarity = difflib.SequenceMatcher(
        None, normalize_relationship_endpoint_name(a.to_entity_name), normalize_relationship_endpoint_name(b.to_entity_name)
    ).ratio()
    return from_similarity >= 0.95 and to_similarity >= 0.95


def merge_semantic_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("ownership_percent", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["ownership_basis"] = choose_preferred_value(payload.get("ownership_basis"), fallback.ownership_basis)
    if payload.get("ownership_percent") is not None:
        candidate_evidence = [e for e in [payload.get("evidence_text"), fallback.evidence_text] if e]
        evidence_with_percent = [e for e in candidate_evidence if re.search(r"\d{1,3}(?:[.,]\d+)?\s*(%|percent)", e, re.I)]
        if evidence_with_percent:
            payload["evidence_text"] = max(evidence_with_percent, key=len)
        else:
            payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    else:
        payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    payload["from_entity_name"] = choose_preferred_value(payload.get("from_entity_name"), fallback.from_entity_name)
    payload["to_entity_name"] = choose_preferred_value(payload.get("to_entity_name"), fallback.to_entity_name)
    return Relationship.model_validate(payload)


def relationship_similarity_key(relationship: Relationship) -> tuple[str, str, str, float | None]:
    return (
        normalize_relationship_endpoint_name(relationship.from_entity_name)[:14],
        normalize_relationship_endpoint_name(relationship.to_entity_name)[:14],
        relationship.relationship_type,
        relationship.ownership_percent,
    )


def deduplicate_relationships(relationships: list[Relationship]) -> list[Relationship]:
    """Collapse semantically duplicate edges while preserving the best evidence."""

    buckets: dict[tuple[str, str, str, float | None], list[Relationship]] = {}
    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        buckets.setdefault(relationship_similarity_key(normalized), []).append(normalized)

    deduped: list[Relationship] = []
    for bucket in buckets.values():
        bucket_deduped: list[Relationship] = []
        for relationship in bucket:
            for index, current in enumerate(bucket_deduped):
                if should_deduplicate_relationship_pair(current, relationship):
                    bucket_deduped[index] = merge_semantic_relationship_pair(current, relationship)
                    break
            else:
                bucket_deduped.append(relationship)
        deduped.extend(bucket_deduped)

    log_event(
        logging.INFO,
        f"Relationship semantic dedupe reduced {len(relationships)} to {len(deduped)}",
        step="relationship_dedupe",
        status="ok",
    )
    return deduped


def merge_entity_pair(current: Entity, candidate: Entity) -> Entity:
    chosen = candidate if entity_merge_priority(candidate) > entity_merge_priority(current) else current
    fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("jurisdiction", "registration_number", "address", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["name"] = choose_preferred_value(payload.get("name"), fallback.name)
    payload["entity_id"] = choose_preferred_value(payload.get("entity_id"), fallback.entity_id)
    return Entity.model_validate(payload)


def merge_relationship_pair(current: Relationship, candidate: Relationship) -> Relationship:
    if candidate.ownership_percent is not None and current.ownership_percent is None:
        chosen, fallback = candidate, current
    elif current.ownership_percent is not None and candidate.ownership_percent is None:
        chosen, fallback = current, candidate
    else:
        chosen = candidate if confidence_rank(candidate.confidence) > confidence_rank(current.confidence) else current
        fallback = current if chosen is candidate else candidate
    payload = chosen.model_dump()
    for field in ("ownership_percent", "source_file", "page"):
        payload[field] = choose_preferred_value(payload.get(field), getattr(fallback, field))
    if payload.get("ownership_percent") is not None:
        candidate_evidence = [e for e in [payload.get("evidence_text"), fallback.evidence_text] if e]
        evidence_with_percent = [e for e in candidate_evidence if re.search(r"\d{1,3}(?:[.,]\d+)?\s*(%|percent)", e, re.I)]
        payload["evidence_text"] = (
            max(evidence_with_percent, key=len)
            if evidence_with_percent
            else choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
        )
    else:
        payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["relationship_id"] = choose_preferred_value(payload.get("relationship_id"), fallback.relationship_id)
    return Relationship.model_validate(payload)


def merge_entities(entities: list[Entity]) -> list[Entity]:
    merged: dict[tuple[str, str], Entity] = {}
    for entity in entities:
        normalized = normalize_entity(entity)
        key = (normalized.canonical_name, normalized.entity_type)
        merged[key] = merge_entity_pair(merged[key], normalized) if key in merged else normalized
    log_event(logging.INFO, f"Merged {len(merged)} entities", step="merge_entities", status="ok")
    return list(merged.values())


def merge_relationships(relationships: list[Relationship]) -> list[Relationship]:
    merged: dict[tuple[str, str, str, float | None], Relationship] = {}
    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        key = (
            canonicalize_name(normalized.from_entity_name),
            canonicalize_name(normalized.to_entity_name),
            normalized.relationship_type,
            normalized.ownership_percent,
        )
        merged[key] = merge_relationship_pair(merged[key], normalized) if key in merged else normalized
    log_event(logging.INFO, f"Merged {len(merged)} relationships", step="merge_relationships", status="ok")
    return list(merged.values())


def filter_irrelevant_relationships(relationships: list[Relationship], entities: list[Entity]) -> list[Relationship]:
    """Remove noisy or low-value edges before percentage derivation and UBO reasoning."""

    entity_lookup = {entity.name: entity for entity in entities}
    filtered: list[Relationship] = []
    for relationship in relationships:
        target_entity = entity_lookup.get(relationship.to_entity_name)
        source_entity = entity_lookup.get(relationship.from_entity_name)
        evidence = (relationship.evidence_text or "").lower()
        if relationship.relationship_type == "mentioned_in":
            continue
        if target_entity and target_entity.entity_type == "government_body":
            continue
        if source_entity and source_entity.entity_type == "government_body":
            continue
        if relationship.relationship_type == "shareholder_of":
            if not share_capital_parser.is_valid_shareholder_candidate(relationship.from_entity_name, relationship.evidence_text):
                continue
            if relationship.ownership_percent is None and not share_capital_parser.has_ownership_context(relationship.evidence_text):
                continue
        payload = relationship.model_dump()
        partnership_role = partnership_role_from_evidence(relationship.evidence_text)
        if partnership_role and relationship.relationship_type in {"owns", "shareholder_of", "director_of", "other_role", "controls"}:
            payload["relationship_type"] = partnership_role
            payload["ownership_percent"] = None
        if relationship.relationship_type == "director_of" and re.search(r"geschäftsführer|geschaeftsfuehrer|managing director|g[ée]rant", evidence, re.I):
            payload["relationship_type"] = "managing_director_of"
        if relationship.relationship_type in {"director_of", "other_role"} and re.search(r"kommanditist|limited partner", evidence, re.I):
            payload["relationship_type"] = "limited_partner_of"
        if relationship.relationship_type in {"director_of", "other_role", "controls"} and re.search(r"komplement[aä]r|general partner", evidence, re.I):
            payload["relationship_type"] = "general_partner_of"
        if relationship.relationship_type == "director_of" and re.search(r"stiftungsvorstand|foundation board", evidence, re.I):
            payload["relationship_type"] = "foundation_board_member_of"
        if relationship.relationship_type == "director_of" and re.search(r"aufsichtsrat|supervisory board", evidence, re.I):
            payload["relationship_type"] = "supervisory_board_member_of"
        if relationship.relationship_type in {"beneficiary_of", "other_role"} and re.search(
            r"begünstig|beneficiar", evidence, re.I
        ):
            payload["relationship_type"] = "beneficiary_of_foundation"
        if relationship.relationship_type in {"settlor_of", "other_role"} and re.search(r"stifter|founder", evidence, re.I):
            payload["relationship_type"] = "founder_of_foundation"
        if re.search(r"\bverschmelz", evidence, re.I):
            payload["relationship_type"] = "merged_with"
        if re.search(r"\buebertragende gesellschaft\b|\bübertragende gesellschaft\b", evidence, re.I):
            payload["relationship_type"] = "absorbed_entity_of"
        filtered.append(Relationship.model_validate(payload))
    return filtered


def resolve_company_entity(entities: list[Entity]) -> Entity | None:
    companies = [entity for entity in entities if entity.entity_type == "company"]
    if not companies:
        return None
    companies.sort(key=lambda entity: (entity.registration_number is not None, len(entity.evidence_text), confidence_rank(entity.confidence)), reverse=True)
    return companies[0]


def ensure_address_entities(entities: list[Entity]) -> list[Entity]:
    """Materialize address entities for structured `registered_at` edges.

    Many extractors capture addresses as scalar fields on people/companies but
    do not emit a separate address node. The graph layer, however, expects
    `registered_at` to point to an address entity rather than back to the
    source entity itself. Creating deterministic address entities here prevents
    self-referential `registered_at` loops in the final JSON.
    """

    expanded = list(entities)
    existing_addresses = {
        canonicalize_name(entity.name): entity
        for entity in entities
        if entity.entity_type == "address"
    }
    for entity in entities:
        normalized_address = normalize_whitespace(entity.address or "")
        if not normalized_address:
            continue
        address_key = canonicalize_name(normalized_address)
        if not address_key or address_key in existing_addresses:
            continue
        address_entity = Entity.model_validate(
            {
                "entity_id": f"address-{uuid.uuid4()}",
                "entity_type": "address",
                "name": normalized_address,
                "canonical_name": canonicalize_name(normalized_address),
                "jurisdiction": entity.jurisdiction,
                "registration_number": None,
                "address": normalized_address,
                "source_file": entity.source_file,
                "page": entity.page,
                "evidence_text": normalized_address,
                "confidence": entity.confidence,
            }
        )
        expanded.append(address_entity)
        existing_addresses[address_key] = address_entity
    return expanded


def compute_share_percentages(
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> dict[str, float]:
    decisions = share_capital_parser.compute_share_percentage_decisions(share_capital, contributions)
    percentages: dict[str, float] = {}
    for contribution in contributions:
        key = contribution_lookup_key(contribution.get("name"))
        raw_key = canonicalize_name(contribution.get("name") or "")
        decision = decisions.get(raw_key)
        if key and decision is not None:
            percentages[key] = share_capital_parser.decimal_to_float(decision.percent)
    return percentages


def derive_share_capital_from_contributions(
    contributions: list[dict[str, Any]],
) -> tuple[float | None, str | None]:
    """Derive capital from explicit shareholder contributions when no capital line was found."""

    normalized_entries = share_capital_parser.coerce_contribution_entries(contributions)
    # Only do this when we have multiple explicit contribution rows. A single
    # contribution line is not enough to prove we have the full cap table.
    if len(normalized_entries) < 2:
        return None, None
    total = sum((entry.amount for entry in normalized_entries), share_capital_parser.coerce_share_capital_decimal(0))
    if total is None or total <= 0:
        return None, None
    return share_capital_parser.decimal_to_float(total), "Summe der expliziten Gesellschaftereinlagen"


def contribution_lookup_key(name: str | None) -> str:
    return canonicalize_name(strip_person_birth_details(strip_person_titles(name or "")))


def partnership_role_from_evidence(evidence_text: str | None) -> str | None:
    evidence = normalize_whitespace(evidence_text or "")
    if not evidence:
        return None
    if PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(evidence):
        return "limited_partner_of"
    if PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(evidence):
        return "general_partner_of"
    return None


def target_structure_kind(
    entities: list[Entity],
    relationships: list[Relationship],
    segments: list[DocumentSegment],
) -> str:
    """Classify the document subject so ownership derivation respects legal form.

    Capital-company heuristics work well for GmbH/AG style cap tables, but they
    produce false ownership percentages for partnerships where the register only
    exposes partner roles or liability amounts. We therefore classify the
    document subject before deriving percentages.
    """

    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    candidate_texts = [segment.text for segment in segments]
    if target is not None:
        candidate_texts.extend([target.name, target.canonical_name, target.evidence_text or ""])
    full_text = normalize_whitespace(" ".join(text for text in candidate_texts if text))
    return "partnership" if PARTNERSHIP_LEGAL_FORM_PATTERN.search(full_text) else "capital_company"


def _extract_registry_role_name(line: str) -> str | None:
    compact = normalize_whitespace(line)
    if not compact:
        return None
    match = re.match(r"^(?:\d+\s+)?([A-Z])\s+(.+)$", compact)
    candidate = normalize_whitespace(match.group(2)) if match else compact
    candidate = strip_registry_enumerator(candidate, allow_alpha_marker=False)
    candidate = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*[\d.,' ]+\b.*$", "", candidate, flags=re.I).strip(" ,;:-")
    if not candidate:
        return None
    if re.match(r"^(vertritt|eingetragen|antrag|seite|geschaeftsfall|geschäftsfall)\b", candidate, re.I):
        return None
    if candidate.startswith(".") or re.fullmatch(r"[.\-_\s]+", candidate):
        return None
    if "..." in candidate or re.search(r"\.{3,}", compact):
        return None
    if re.fullmatch(r"\d+(?:[.,]\d+)?", candidate):
        return None
    if re.search(r"\b(?:eur|usd|chf|gbp)\b", compact, re.I) and not looks_like_shareholder_name_line(candidate):
        return None
    return candidate


def extract_partnership_role_relationships(
    segments: list[DocumentSegment],
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Recover KG/OG partner roles directly from register sections.

    Partnership excerpts often list Komplementaer/Kommanditist sections without
    explicit ownership percentages. These are valid role facts, but must not be
    converted into `owns` edges or synthetic percentages.
    """

    if target_structure_kind(entities, relationships, segments) != "partnership":
        return [], []

    target = resolve_target_entity(entities, relationships) or resolve_company_entity(entities)
    if target is None or target.entity_type != "company":
        return [], []

    alias_index = build_entity_alias_index(entities)
    recovered: list[Relationship] = []
    notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    header_role: str | None = None
    pending_lines: list[str] = []

    def flush_role_block() -> None:
        nonlocal pending_lines
        if not header_role or not pending_lines:
            pending_lines = []
            return
        name_line = pending_lines[0]
        matched_entity = resolve_entity_reference(
            name_line,
            alias_index=alias_index,
            preferred_types=("person", "company"),
        )
        source_name = matched_entity.name if matched_entity is not None else name_line
        evidence_text = "\n".join(pending_lines)
        key = (
            canonicalize_name(source_name),
            canonicalize_name(target.name),
            header_role,
        )
        if key not in seen:
            recovered.append(
                Relationship.model_validate(
                    {
                        "relationship_id": f"rel-{uuid.uuid4()}",
                        "from_entity_name": source_name,
                        "to_entity_name": target.name,
                        "relationship_type": header_role,
                        "ownership_percent": None,
                        "ownership_basis": "unknown",
                        "source_file": None,
                        "page": None,
                        "evidence_text": evidence_text,
                        "confidence": "high",
                    }
                )
            )
            seen.add(key)
        pending_lines = []

    for segment in segments:
        header_role = None
        pending_lines = []
        for raw_line in segment.text.splitlines():
            compact = normalize_whitespace(raw_line)
            transliterated = transliterate_text(compact)
            if not compact:
                continue
            if re.search(r"vollzugsübersicht|vollzugsuebersicht|personen|information der|business register", compact, re.I):
                flush_role_block()
                header_role = None
                continue
            if PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(compact) or PARTNERSHIP_GENERAL_PARTNER_PATTERN.search(transliterated):
                flush_role_block()
                header_role = "general_partner_of"
                continue
            if PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(compact) or PARTNERSHIP_LIMITED_PARTNER_PATTERN.search(transliterated):
                flush_role_block()
                header_role = "limited_partner_of"
                continue
            if header_role is None:
                continue
            extracted_name = _extract_registry_role_name(compact)
            if extracted_name:
                flush_role_block()
                pending_lines = [extracted_name]
                continue
            if pending_lines and (
                re.search(r"\b(?:eur|usd|chf|gbp|pln|czk|huf)\b|[€$£]", compact, re.I)
                or re.search(r"\bvertritt\b", compact, re.I)
            ):
                pending_lines.append(compact)
        flush_role_block()

    if recovered:
        notes.append(
            "Partnership register roles were extracted as partner relationships. Liability amounts were not converted into ownership percentages."
        )
    return recovered, notes


def apply_share_capital_relationship_updates(
    relationships: list[Relationship],
    entities: list[Entity],
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    *,
    structure_kind: str = "capital_company",
) -> list[Relationship]:
    """Reconcile parsed capital contributions with extracted ownership relationships."""

    if structure_kind == "partnership":
        return relationships
    if share_capital is None or share_capital <= 0:
        return relationships

    company = resolve_shareholder_target_entity(entities, relationships)
    if not company:
        return relationships

    contribution_by_name = {contribution_lookup_key(item["name"]): item for item in contributions}
    contribution_percentages = compute_share_percentages(share_capital, contributions)
    updated: list[Relationship] = []
    seen_keys: set[tuple[str, str]] = set()
    for relationship in relationships:
        payload = relationship.model_dump()
        evidence = payload.get("evidence_text") or ""
        explicit_percent = normalize_ownership_percent(payload.get("ownership_percent"))
        parsed_percent = explicit_percent or normalize_ownership_percent(evidence)
        if payload["relationship_type"] in {"owns", "shareholder_of"}:
            contribution = contribution_by_name.get(contribution_lookup_key(payload["from_entity_name"]))
            if contribution:
                derived = contribution_percentages.get(contribution_lookup_key(payload["from_entity_name"]))
                if derived is not None and parsed_percent is None:
                    # Contribution-backed rows belong to the resolved subject
                    # company even when the extraction model initially attached
                    # them to an upstream shareholder in a multi-company graph.
                    payload["to_entity_name"] = company.name
                    payload["ownership_percent"] = derived
                    payload["relationship_type"] = "owns"
                    payload["ownership_basis"] = "direct"
                    payload["evidence_text"] = choose_preferred_value(evidence, contribution["evidence_text"])
                    payload["source_file"] = choose_preferred_value(payload.get("source_file"), contribution["source_file"])
                    payload["page"] = choose_preferred_value(payload.get("page"), contribution["page"])
            elif parsed_percent is not None:
                payload["ownership_percent"] = parsed_percent
                payload["relationship_type"] = "owns"
            seen_keys.add((canonicalize_name(payload["from_entity_name"]), canonicalize_name(payload["to_entity_name"])))
        updated.append(Relationship.model_validate(payload))

    for contribution in contributions:
        if not share_capital_parser.is_valid_shareholder_candidate(contribution.get("name"), contribution.get("evidence_text")):
            log_event(
                logging.INFO,
                f"Rejected synthetic shareholder candidate '{contribution.get('name')}' due to low-confidence contribution evidence",
                step="shareholder_parse",
                status="filtered",
            )
            continue
        contribution_key = (canonicalize_name(contribution["name"]), canonicalize_name(company.name))
        if contribution_key in seen_keys:
            continue
        derived = contribution_percentages.get(canonicalize_name(contribution["name"]))
        if derived is None:
            continue
        updated.append(
            Relationship.model_validate(
                {
                    "relationship_id": f"rel-{uuid.uuid4()}",
                    "from_entity_name": contribution["name"],
                    "to_entity_name": company.name,
                    "relationship_type": "owns",
                    "ownership_percent": derived,
                    "ownership_basis": "direct",
                    "source_file": contribution["source_file"],
                    "page": contribution["page"],
                    "evidence_text": contribution["evidence_text"],
                    "confidence": "high",
                }
            )
        )
    return updated


def repair_relationship_targets(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> tuple[list[Relationship], set[str]]:
    """Repair obviously wrong relationship endpoints without inventing new facts.

    This pass only rewrites edges when the current endpoint type is implausible
    (for example `owns -> address`) or when contribution evidence strongly
    points to the document subject company.
    """

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships)
    shareholder_target = resolve_shareholder_target_entity(entities, relationships)
    contribution_keys = {contribution_lookup_key(item.get("name")) for item in contributions}
    target_like_entity = target_entity or shareholder_target
    repaired: list[Relationship] = []
    repaired_keys: set[str] = set()

    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        payload = normalized.model_dump()
        original_state = (
            payload["from_entity_name"],
            payload["to_entity_name"],
            payload["relationship_type"],
            normalize_ownership_percent(payload.get("ownership_percent")),
        )
        source_types, target_types = relationship_endpoint_type_preferences(normalized.relationship_type)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index, preferred_types=source_types)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index, preferred_types=target_types)
        to_entity_any = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)

        if (
            normalized.relationship_type in {"owns", "shareholder_of", "managing_director_of", "general_partner_of", "controls"}
            and to_entity_any is not None
            and to_entity_any.entity_type not in {"company", "foundation", "trust"}
            and target_like_entity is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        if normalized.relationship_type == "registered_at":
            if to_entity is None or to_entity.entity_type != "address":
                source_entity = from_entity or resolve_entity_reference(
                    normalized.from_entity_name,
                    alias_index=alias_index,
                    preferred_types=("company", "person", "foundation", "trust"),
                )
                if source_entity and source_entity.address:
                    address_entity = resolve_entity_reference(
                        source_entity.address,
                        alias_index=alias_index,
                        preferred_types=("address",),
                    )
                    payload["to_entity_name"] = address_entity.name if address_entity is not None else source_entity.address

        if (
            normalized.relationship_type in {"owns", "shareholder_of"}
            and target_like_entity is not None
            and contribution_lookup_key(normalized.from_entity_name) in contribution_keys
            and contribution_lookup_key(normalized.to_entity_name) != contribution_lookup_key(target_like_entity.name)
            and share_capital is not None
        ):
            payload["to_entity_name"] = target_like_entity.name

        percent = normalize_ownership_percent(payload.get("ownership_percent"))
        payload["ownership_percent"] = percent
        candidate = Relationship.model_validate(payload)
        if candidate.relationship_type in {"owns", "shareholder_of", "controls"}:
            if normalize_relationship_endpoint_name(candidate.from_entity_name) == normalize_relationship_endpoint_name(candidate.to_entity_name):
                continue
        candidate_state = (
            candidate.from_entity_name,
            candidate.to_entity_name,
            candidate.relationship_type,
            normalize_ownership_percent(candidate.ownership_percent),
        )
        if candidate_state != original_state:
            repaired_keys.add(relationship_repair_key(candidate))
        repaired.append(candidate)

    return deduplicate_relationships(repaired), repaired_keys


def validate_relationship_graph(
    entities: list[Entity],
    relationships: list[Relationship],
) -> tuple[list[Relationship], list[str]]:
    """Apply strict deterministic graph validation before final response assembly."""

    alias_index = build_entity_alias_index(entities)
    notes: list[str] = []
    validated: list[Relationship] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_pairs: defaultdict[tuple[str, str], set[float]] = defaultdict(set)
    adjacency: defaultdict[str, list[str]] = defaultdict(list)

    for relationship in relationships:
        raw_percent_input = relationship.ownership_percent
        normalized = normalize_relationship(relationship)
        from_name = normalize_relationship_endpoint_name(normalized.from_entity_name)
        to_name = normalize_relationship_endpoint_name(normalized.to_entity_name)
        to_entity = resolve_entity_reference(normalized.to_entity_name, alias_index=alias_index)
        from_entity = resolve_entity_reference(normalized.from_entity_name, alias_index=alias_index)

        if normalized.relationship_type in {"owns", "shareholder_of"}:
            if from_name == to_name:
                notes.append(f"Suppressed self-referential ownership edge on {normalized.to_entity_name}.")
                continue
            if to_entity is not None and to_entity.entity_type in {"address", "document", "government_body"}:
                notes.append(
                    f"Suppressed invalid ownership edge to non-ownable target: {normalized.from_entity_name} -> {normalized.to_entity_name}."
                )
                continue
            percent = normalize_ownership_percent(normalized.ownership_percent)
            if raw_percent_input is not None and percent is None:
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({raw_percent_input})."
                )
                continue
            if percent is not None and not (0 <= percent <= 100):
                notes.append(
                    f"Suppressed invalid ownership percentage outside 0-100: {normalized.from_entity_name} -> {normalized.to_entity_name} ({percent})."
                )
                continue
            if normalized.relationship_type == "owns" and percent is not None:
                ownership_totals[to_name] += percent
                ownership_pairs[(from_name, to_name)].add(round(percent, 4))
                if from_entity is not None and from_entity.entity_type in {"company", "foundation", "trust"}:
                    adjacency[from_name].append(to_name)

        if normalized.relationship_type == "registered_at":
            if to_entity is None or to_entity.entity_type != "address":
                notes.append(
                    f"Suppressed invalid registered_at edge that did not resolve to an address: {normalized.from_entity_name} -> {normalized.to_entity_name}."
                )
                continue

        validated.append(normalized)

    for (from_name, to_name), percentages in ownership_pairs.items():
        meaningful = {value for value in percentages if value is not None}
        if len(meaningful) > 1:
            notes.append(
                f"duplicate owner-target conflict: {from_name} -> {to_name} has conflicting ownership percentages {sorted(meaningful)}."
            )

    for target_name, total in ownership_totals.items():
        if total > 100.5:
            notes.append(f"target total > 100 on {target_name}: ownership percentages sum to {round(total, 4)}.")

    visited: set[str] = set()
    active: set[str] = set()

    def walk(node: str, path: list[str]) -> None:
        visited.add(node)
        active.add(node)
        for nxt in adjacency.get(node, []):
            if nxt in active:
                notes.append(f"circular ownership loop detected: {' -> '.join(path + [nxt])}.")
                continue
            if nxt not in visited:
                walk(nxt, path + [nxt])
        active.discard(node)

    for node in list(adjacency.keys()):
        if node not in visited:
            walk(node, [node])

    return validated, sorted(set(note for note in notes if note))


def build_ownership_consistency_notes(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
) -> list[str]:
    """Emit deterministic audit notes for materially inconsistent ownership totals."""

    target_entity = resolve_target_entity(entities, relationships)
    if target_entity is None:
        return []

    incoming = [
        relationship
        for relationship in relationships
        if relationship.relationship_type == "owns"
        and normalize_relationship_endpoint_name(relationship.to_entity_name) == normalize_relationship_endpoint_name(target_entity.name)
        and relationship.ownership_percent is not None
    ]
    if not incoming:
        return []

    total_percent = round(sum(relationship.ownership_percent or 0 for relationship in incoming), 4)
    notes: list[str] = []
    if total_percent > 100.5:
        notes.append(f"Ownership percentages on target exceed 100% ({total_percent}).")
    elif total_percent < 99.5 and share_capital is not None and len(contributions) >= 2:
        notes.append(f"Ownership percentages on target do not sum to ~100% ({total_percent}).")
    return notes


def has_explicit_percent_evidence(relationship: Relationship) -> bool:
    evidence = relationship.evidence_text or ""
    return relationship.ownership_percent is not None and bool(
        re.search(r"\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)", evidence, re.I)
    )


def relationship_structural_support_score(relationship: Relationship, *, repaired: bool) -> tuple[int, int, int, int]:
    """Rank ownership edges by deterministic support strength."""

    evidence = relationship.evidence_text or ""
    return (
        1 if has_explicit_percent_evidence(relationship) else 0,
        1 if has_register_ownership_markers(evidence) or bool(extract_ownership_row_hints(evidence)) else 0,
        1 if relationship.ownership_percent is not None else 0,
        0 if repaired else 1,
    )


def relationship_conflict_penalty(notes: list[str]) -> bool:
    return any(
        marker in note.lower()
        for note in notes
        for marker in ("target total > 100", "circular ownership loop", "inconsistent direct vs indirect chain")
    )


def relationship_repair_key(relationship: Relationship) -> str:
    return relationship.relationship_id


def reweight_relationship_confidence(
    relationship: Relationship,
    *,
    explicit_percent: bool = False,
    derived_percent: bool = False,
    repaired: bool = False,
    conflicting: bool = False,
) -> Relationship:
    """Reweight confidence after deterministic ownership normalization.

    Explicit, internally consistent percentages should surface as the strongest
    facts. Derived or repaired edges remain useful, but should not outrank
    document-backed evidence.
    """

    payload = relationship.model_dump()
    if relationship.relationship_type != "owns":
        return relationship
    if conflicting:
        payload["confidence"] = "low"
    elif explicit_percent and not repaired:
        payload["confidence"] = "high"
    elif explicit_percent and repaired:
        payload["confidence"] = "medium"
    elif derived_percent:
        payload["confidence"] = "low" if repaired else "medium"
    elif repaired:
        payload["confidence"] = "low"
    return Relationship.model_validate(payload)


def merge_ownership_relationship_pair(
    current: Relationship,
    candidate: Relationship,
    *,
    current_repaired: bool = False,
    candidate_repaired: bool = False,
) -> tuple[Relationship, bool]:
    """Choose one canonical ownership edge per owner/target pair."""

    current_explicit = has_explicit_percent_evidence(current)
    candidate_explicit = has_explicit_percent_evidence(candidate)
    if candidate_explicit != current_explicit:
        chosen, fallback = (candidate, current) if candidate_explicit else (current, candidate)
    elif relationship_structural_support_score(candidate, repaired=candidate_repaired) != relationship_structural_support_score(current, repaired=current_repaired):
        chosen, fallback = (
            (candidate, current)
            if relationship_structural_support_score(candidate, repaired=candidate_repaired)
            > relationship_structural_support_score(current, repaired=current_repaired)
            else (current, candidate)
        )
    elif (candidate.ownership_percent is not None) != (current.ownership_percent is not None):
        chosen, fallback = (candidate, current) if candidate.ownership_percent is not None else (current, candidate)
    elif confidence_rank(candidate.confidence) != confidence_rank(current.confidence):
        chosen, fallback = (
            (candidate, current)
            if confidence_rank(candidate.confidence) > confidence_rank(current.confidence)
            else (current, candidate)
        )
    else:
        chosen, fallback = (candidate, current) if len(candidate.evidence_text or "") >= len(current.evidence_text or "") else (current, candidate)

    payload = chosen.model_dump()
    fallback_percent = normalize_ownership_percent(fallback.ownership_percent)
    chosen_percent = normalize_ownership_percent(payload.get("ownership_percent"))
    if chosen_percent is None and fallback_percent is not None:
        payload["ownership_percent"] = fallback_percent
    payload["source_file"] = choose_preferred_value(payload.get("source_file"), fallback.source_file)
    payload["page"] = choose_preferred_value(payload.get("page"), fallback.page)
    payload["evidence_text"] = choose_preferred_value(payload.get("evidence_text"), fallback.evidence_text)
    payload["ownership_basis"] = (
        "direct"
        if payload.get("ownership_basis") == "direct" or fallback.ownership_basis == "direct"
        else choose_preferred_value(payload.get("ownership_basis"), fallback.ownership_basis)
    )
    merged_repaired = candidate_repaired if chosen is candidate else current_repaired
    merged_repaired = merged_repaired or fallback is not None and (candidate_repaired if fallback is candidate else current_repaired)
    return Relationship.model_validate(payload), merged_repaired


def validate_indirect_ownership_consistency(
    entities: list[Entity],
    relationships: list[Relationship],
) -> list[str]:
    """Add audit notes when direct edges materially disagree with indirect chains."""

    entity_by_name = {canonicalize_name(entity.name): entity for entity in entities}
    outgoing: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        outgoing[source_key].append(relationship)

    notes: set[str] = set()

    def walk(
        current_key: str,
        target_key: str,
        percent: float,
        path: list[str],
        visited: set[str],
    ) -> None:
        if current_key in visited:
            return
        visited = visited | {current_key}
        for relationship in outgoing.get(current_key, []):
            next_key = canonicalize_name(relationship.to_entity_name)
            if relationship.ownership_percent is None:
                continue
            effective = round((percent * relationship.ownership_percent) / 100, 4)
            next_path = [*path, relationship.to_entity_name]
            if next_key == target_key and len(next_path) > 2:
                direct_edge = next(
                    (
                        edge
                        for edge in outgoing.get(canonicalize_name(path[0]), [])
                        if canonicalize_name(edge.to_entity_name) == target_key
                    ),
                    None,
                )
                if direct_edge and direct_edge.ownership_percent is not None:
                    if abs(direct_edge.ownership_percent - effective) > 1.0:
                        notes.add(
                            "Indirect ownership chain materially disagrees with a direct edge: "
                            f"{' -> '.join(next_path)} ({effective}%) vs direct {direct_edge.ownership_percent}%."
                        )
            next_entity = entity_by_name.get(next_key)
            if next_entity and next_entity.entity_type in {"company", "foundation", "trust"}:
                walk(next_key, target_key, effective, next_path, visited)

    for relationship in relationships:
        if relationship.relationship_type != "owns" or relationship.ownership_percent is None:
            continue
        source_key = canonicalize_name(relationship.from_entity_name)
        target_key = canonicalize_name(relationship.to_entity_name)
        source_entity = entity_by_name.get(source_key)
        if not source_entity or source_entity.entity_type not in {"company", "foundation", "trust"}:
            continue
        walk(source_key, target_key, 100.0, [relationship.from_entity_name], set())

    return sorted(notes)


def normalize_ownership_graph(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    share_capital: float | None,
    contributions: list[dict[str, Any]],
    repaired_relationship_keys: set[str] | None = None,
) -> tuple[list[Relationship], list[str]]:
    """Normalize ownership edges into a unique, auditable, deterministic graph."""

    alias_index = build_entity_alias_index(entities)
    target_entity = resolve_target_entity(entities, relationships) or resolve_shareholder_target_entity(entities, relationships)
    repaired_relationship_keys = repaired_relationship_keys or set()
    notes: list[str] = []
    non_ownership: list[Relationship] = []
    ownership_by_pair: dict[tuple[str, str], Relationship] = {}
    ownership_pair_repaired: dict[tuple[str, str], bool] = {}

    # Pass 1: canonicalize and validate raw ownership candidates.
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type != "owns":
            non_ownership.append(normalized)
            continue

        owner_entity = resolve_entity_reference(
            normalized.from_entity_name,
            alias_index=alias_index,
            preferred_types=("person", "company", "foundation", "trust"),
        )
        target = resolve_entity_reference(
            normalized.to_entity_name,
            alias_index=alias_index,
            preferred_types=("company", "foundation", "trust"),
        )

        owner_name = normalized.from_entity_name
        if owner_entity is not None and owner_entity.entity_type in {"company", "foundation", "trust"}:
            owner_name = owner_entity.name
        if target is None and target_entity is not None and contribution_lookup_key(normalized.from_entity_name) in {
            contribution_lookup_key(item.get("name")) for item in contributions
        }:
            target = target_entity
        if owner_entity is not None and owner_entity.entity_type == "address":
            continue
        if target is None or target.entity_type not in {"company", "foundation", "trust"}:
            continue
        if normalize_relationship_endpoint_name(owner_name) == normalize_relationship_endpoint_name(target.name):
            continue

        payload = normalized.model_dump()
        payload["from_entity_name"] = owner_name
        payload["to_entity_name"] = target.name
        payload["ownership_percent"] = normalize_ownership_percent(payload.get("ownership_percent"))
        candidate = Relationship.model_validate(payload)
        if candidate.ownership_percent is None and candidate.relationship_type == "owns":
            # Keep owner/target signal for UBO/control logic, but do not treat it as percentage-backed.
            non_ownership.append(candidate)
            continue
        if candidate.ownership_percent is None or not (0 <= candidate.ownership_percent <= 100):
            continue

        pair_key = (
            normalize_relationship_endpoint_name(candidate.from_entity_name),
            normalize_relationship_endpoint_name(candidate.to_entity_name),
        )
        current = ownership_by_pair.get(pair_key)
        candidate_repaired = relationship_repair_key(candidate) in repaired_relationship_keys
        if current:
            current_percent = normalize_ownership_percent(current.ownership_percent)
            candidate_percent = normalize_ownership_percent(candidate.ownership_percent)
            if (
                current_percent is not None
                and candidate_percent is not None
                and abs(current_percent - candidate_percent) > 0.5
            ):
                notes.append(
                    f"duplicate owner-target conflict on {candidate.to_entity_name}: {candidate.from_entity_name} has conflicting percentages {current_percent} and {candidate_percent}."
                )
            merged_relationship, merged_repaired = merge_ownership_relationship_pair(
                current,
                candidate,
                current_repaired=ownership_pair_repaired.get(pair_key, False),
                candidate_repaired=candidate_repaired,
            )
            ownership_by_pair[pair_key] = merged_relationship
            ownership_pair_repaired[pair_key] = merged_repaired
        else:
            ownership_by_pair[pair_key] = candidate
            ownership_pair_repaired[pair_key] = candidate_repaired

    # Pass 2: reason per target company so totals and conflicts are evaluated
    # within the correct ownership scope.
    grouped_by_target: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in ownership_by_pair.values():
        grouped_by_target[normalize_relationship_endpoint_name(relationship.to_entity_name)].append(relationship)

    # Pass 3: choose the strongest set per target and then reweight
    # confidence according to explicit-vs-derived evidence and repair history.
    normalized_ownership: list[Relationship] = []
    for target_key, edges in grouped_by_target.items():
        explicit_edges = [edge for edge in edges if has_explicit_percent_evidence(edge)]
        derived_edges = [edge for edge in edges if edge not in explicit_edges]
        total_explicit = round(sum(edge.ownership_percent or 0 for edge in explicit_edges), 4)
        total_derived = round(sum(edge.ownership_percent or 0 for edge in derived_edges), 4)
        explicit_ranked = sorted(
            explicit_edges,
            key=lambda edge: (
                confidence_rank(edge.confidence),
                bool(edge.source_file),
                edge.page is not None,
                len(edge.evidence_text or ""),
            ),
            reverse=True,
        )

        if explicit_edges and abs(total_explicit - 100.0) <= 1.0:
            chosen_edges = explicit_edges + [edge for edge in derived_edges if normalize_relationship_endpoint_name(edge.from_entity_name) not in {
                normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges
            }]
        elif explicit_edges and total_explicit > 100.5:
            chosen_edges = []
            running_total = 0.0
            explicit_owner_keys: set[str] = set()
            for edge in explicit_ranked:
                owner_key = normalize_relationship_endpoint_name(edge.from_entity_name)
                edge_percent = edge.ownership_percent or 0.0
                if owner_key in explicit_owner_keys:
                    notes.append(
                        f"duplicate owner-target conflict on {edge.to_entity_name}: {edge.from_entity_name} has multiple explicit ownership rows."
                    )
                    continue
                if chosen_edges and running_total + edge_percent > 100.5:
                    notes.append(
                        f"target total > 100 on {edge.to_entity_name}: suppressed weaker conflicting explicit ownership row for {edge.from_entity_name}."
                    )
                    continue
                chosen_edges.append(edge)
                explicit_owner_keys.add(owner_key)
                running_total = round(running_total + edge_percent, 4)
        elif explicit_edges:
            explicit_owner_keys = {
                normalize_relationship_endpoint_name(explicit.from_entity_name) for explicit in explicit_edges
            }
            chosen_edges = explicit_edges + [
                edge
                for edge in derived_edges
                if normalize_relationship_endpoint_name(edge.from_entity_name) not in explicit_owner_keys
            ]
            if derived_edges:
                notes.append(f"explicit vs derived conflict on {edges[0].to_entity_name}: explicit ownership rows took precedence.")
        else:
            chosen_edges = derived_edges

        if total_explicit > 100.5:
            notes.append(
                f"target total > 100 on {edges[0].to_entity_name}: explicit ownership percentages sum to {total_explicit}."
            )
        elif not explicit_edges and total_derived > 100.5:
            notes.append(
                f"target total > 100 on {edges[0].to_entity_name}: derived ownership percentages sum to {total_derived}."
            )
        elif total_explicit and total_explicit < 99.5 and len(chosen_edges) >= 2:
            notes.append(
                f"Ownership explicit percentages on {edges[0].to_entity_name} are incomplete ({total_explicit})."
            )
        elif not total_explicit and total_derived and total_derived < 99.5 and len(chosen_edges) >= 2:
            notes.append(
                f"Ownership derived percentages on {edges[0].to_entity_name} are incomplete ({total_derived})."
            )

        conflicting = relationship_conflict_penalty(notes[-1:]) if notes else False
        for edge in chosen_edges:
            pair_key = (
                normalize_relationship_endpoint_name(edge.from_entity_name),
                normalize_relationship_endpoint_name(edge.to_entity_name),
            )
            normalized_ownership.append(
                reweight_relationship_confidence(
                    edge,
                    explicit_percent=has_explicit_percent_evidence(edge),
                    derived_percent=edge.ownership_percent is not None and not has_explicit_percent_evidence(edge),
                    repaired=ownership_pair_repaired.get(pair_key, False),
                    conflicting=conflicting,
                )
            )

    notes.extend(f"inconsistent direct vs indirect chain: {note}" for note in validate_indirect_ownership_consistency(entities, normalized_ownership))
    final_relationships = non_ownership + normalized_ownership
    final_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            normalize_relationship_endpoint_name(relationship.to_entity_name),
            normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
            relationship.page if relationship.page is not None else -1,
            relationship.source_file or "",
        )
    )
    return final_relationships, sorted(set(note for note in notes if note))


def extract_embedded_date(text: str | None) -> str | None:
    """Extract a canonical YYYY_MM_DD token from free-form dates when present."""

    if not text:
        return None
    match = re.search(r"\b(\d{2})[./-](\d{2})[./-](\d{4})\b", text)
    if match:
        day, month, year = match.groups()
        return f"{year}_{month}_{day}"
    match = re.search(r"\b(\d{4})[./-](\d{2})[./-](\d{2})\b", text)
    if match:
        year, month, day = match.groups()
        return f"{year}_{month}_{day}"
    return None


def slugify_identifier(text: str | None) -> str:
    normalized = canonicalize_name(text or "")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    api_key = get_api_key()
    if not api_key:
        raise HTTPException(status_code=500, detail="Server misconfigured: missing KYCLARITY_API_KEY")

    token = None
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(None, 1)[1].strip()

    if not token or not secrets.compare_digest(token, api_key):
        log_event(logging.WARNING, "Unauthorized request", step="auth", status="failed")
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def require_debug_access(x_debug_token: str | None = Header(default=None, alias="X-Debug-Token")) -> None:
    """Disable high-risk debug surfaces unless operators explicitly opt in."""

    if not DEBUG_ENDPOINTS_ENABLED:
        raise HTTPException(status_code=404, detail="Not found.")
    if DEBUG_ENDPOINTS_TOKEN and not (x_debug_token and secrets.compare_digest(x_debug_token.strip(), DEBUG_ENDPOINTS_TOKEN)):
        raise HTTPException(status_code=403, detail="Invalid or missing debug token.")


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
            exc_info=True,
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


# ---------------------------------------------------------------------------
# Async job endpoints
# ---------------------------------------------------------------------------
#
# These endpoints exist to avoid platform/gateway timeouts on long-running
# document processing. The jobs stay in memory only briefly and are minimized
# before retention.
#
async def process_extraction_job(job_id: str, file_payloads: list[UploadedFilePayload], request_id: str) -> None:
    """Run one asynchronous extraction job to completion and persist a terminal state."""

    request_token = request_id_ctx.set(request_id)
    method_token = request_method_ctx.set("JOB")
    path_token = request_path_ctx.set(f"/jobs/{job_id}")
    job = extraction_jobs[job_id]
    try:
        update_job(job, status="processing")
        payload = await asyncio.wait_for(
            extract_payload_from_uploads(file_payloads),
            timeout=JOB_PROCESSING_TIMEOUT_SECONDS,
        )
        update_job(job, status="completed", result=payload)
        log_event(logging.INFO, f"Job {job_id} completed", step="job", status="completed")
    except asyncio.TimeoutError:
        error_payload = {
            "stage": "pipeline",
            "upstream_service": "pipeline",
            "type": "timeout",
            "details": f"Job exceeded {JOB_PROCESSING_TIMEOUT_SECONDS} seconds.",
            "request_id": request_id,
        }
        update_job(job, status="timed_out", last_error=error_payload)
        log_event(logging.ERROR, f"Job {job_id} timed out", step="job", status="failed", details=error_payload["details"])
    except Exception as exc:
        error_payload = build_job_error_payload(exc)
        terminal_status = "timed_out" if isinstance(exc, HTTPException) and exc.status_code == 504 else "failed"
        update_job(job, status=terminal_status, last_error=error_payload)
        log_event(
            logging.ERROR,
            f"Job {job_id} failed",
            step="job",
            status="failed",
            error_type=type(exc).__name__,
            details=error_payload["details"],
            exc_info=True,
        )
    finally:
        clear_uploaded_file_payloads(file_payloads)
        request_id_ctx.reset(request_token)
        request_method_ctx.reset(method_token)
        request_path_ctx.reset(path_token)


async def create_job(request: Request, files: list[UploadFile] = File(...)):
    purge_expired_jobs()
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    request_id = get_request_id_from_state(request)
    existing_job_id = request_id_job_index.get(request_id)
    if existing_job_id and existing_job_id in extraction_jobs:
        return JSONResponse(serialize_job(extraction_jobs[existing_job_id]), status_code=200)

    file_payloads: list[UploadedFilePayload] = []
    filenames: list[str] = []
    for uploaded_file in files:
        raw = await read_upload_bytes(uploaded_file)
        validate_upload(uploaded_file, raw)
        filename = uploaded_file.filename or ""
        filenames.append(filename)
        file_payloads.append(
            UploadedFilePayload(
                filename=filename,
                content_type=(uploaded_file.content_type or "").lower(),
                raw=raw,
            )
        )

    job_id = str(uuid.uuid4())
    now = utc_now_iso()
    job = ExtractionJob(
        job_id=job_id,
        request_id=request_id,
        status="queued",
        created_at=now,
        updated_at=now,
        files=filenames,
    )
    extraction_jobs[job_id] = job
    request_id_job_index[request_id] = job_id
    asyncio.create_task(process_extraction_job(job_id, file_payloads, request_id))
    return JSONResponse(serialize_job(job), status_code=202, headers={REQUEST_ID_HEADER: request_id})


async def get_job(job_id: str):
    purge_expired_jobs()
    job = extraction_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(serialize_job(job), headers={REQUEST_ID_HEADER: job.request_id})


def upstream_health() -> dict[str, Any]:
    """Report local upstream readiness without adding a live dependency probe.

    The endpoint is meant for operational diagnostics during incidents. It
    distinguishes configuration issues from the local circuit-breaker state so
    callers can tell "missing key" apart from "temporarily backing off".
    """

    openai_state = dict(upstream_health_state["openai"])
    configured = bool(os.getenv("OPENAI_API_KEY"))
    circuit_open = False
    last_failure_at = openai_state.get("last_failure_at")
    if last_failure_at and openai_state.get("consecutive_failures", 0) >= UPSTREAM_FAILURE_THRESHOLD:
        circuit_open = (time.time() - last_failure_at) <= UPSTREAM_CIRCUIT_OPEN_SECONDS
    reachable = None if not configured else (False if circuit_open else bool(openai_state.get("reachable", True)))
    public_state = {
        "configured": configured,
        "reachable": reachable,
        "circuit_open": circuit_open,
    }
    if HEALTH_DETAILS_ENABLED:
        public_state.update(
            {
                "consecutive_failures": openai_state.get("consecutive_failures"),
                "last_error_type": openai_state.get("last_error_type"),
                "last_status_code": openai_state.get("last_status_code"),
                "last_failure_at": openai_state.get("last_failure_at"),
            }
        )
    return {
        "status": "ok" if configured and not circuit_open else "degraded",
        "upstreams": {"openai": public_state},
    }


async def debug_pipeline(stage: str = "ingestion", files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    uploaded_file = files[0]
    raw = await read_upload_bytes(uploaded_file)
    validate_upload(uploaded_file, raw)
    filename = uploaded_file.filename or ""
    content_type = (uploaded_file.content_type or "").lower()
    plan = route_uploaded_file(raw, filename, content_type)
    filtered_segments = plan.relevant_segments or plan.segments

    if stage == "ingestion":
        return {
            "stage": "ingestion",
            "pipeline": plan.pipeline,
            "segment_count": len(plan.segments),
            "relevant_segment_count": len(filtered_segments),
            "visual_pages": len(plan.visual_pages),
        }
    if stage == "llm_extraction":
        result = (
            await process_single_document_call(filtered_segments, plan.visual_pages)
            if plan.pipeline in {"vision", "hybrid"}
            else await process_single_document_call(filtered_segments)
        )
        return {
            "stage": "llm_extraction",
            "entities": [entity.model_dump(mode="json") for entity in result.entities],
            "relationships": [relationship.model_dump(mode="json") for relationship in result.relationships],
            "ambiguities": result.ambiguities,
        }
    if stage == "post_processing":
        result = (
            await process_single_document_call(filtered_segments, plan.visual_pages)
            if plan.pipeline in {"vision", "hybrid"}
            else await process_single_document_call(filtered_segments)
        )
        final_output = post_process_final_output(
            FinalUBOResult.model_validate(
                {
                    "entities": [entity.model_dump(mode="json") for entity in result.entities],
                    "relationships": [relationship.model_dump(mode="json") for relationship in result.relationships],
                    "ubo_analysis": {
                        "target_entity": None,
                        "methodology_version": "python-ubo-engine-v2",
                        "ubo_list": [],
                        "ownership_ubos": [],
                        "foundation_ubos": [],
                        "control_ubos": [],
                        "fallback_ubos": [],
                        "chains": [],
                        "notes": [],
                        "unresolved_ambiguities": result.ambiguities,
                    },
                }
            ),
            plan.segments,
            result.ambiguities,
        )
        return {"stage": "post_processing", "payload": build_response_payload(final_output)}
    raise HTTPException(status_code=400, detail="Unsupported debug stage.")


def root():
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
