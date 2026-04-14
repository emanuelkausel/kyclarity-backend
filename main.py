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
from PIL import Image
from pydantic import BaseModel, ValidationError
from starlette.middleware.base import BaseHTTPMiddleware

# Shared domain heuristics live outside this file so the entrypoint can focus
# on orchestration instead of hard-coded legal-form tables.
from config.jurisdictions import (
    CAPITAL_LABEL_PATTERNS as CONFIG_CAPITAL_LABEL_PATTERNS,
    JURISDICTIONS_CONFIG,
    OWNERSHIP_TERMS,
    detect_legal_form,
    extract_registration_number_with_jurisdiction,
    infer_jurisdiction,
    strip_person_titles,
)
from parsers import share_capital as share_capital_parser
from schemas import ChunkExtractionResult, Entity, FinalUBOResult, Relationship

# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------
#
# This section is the operational control panel for the whole backend. These
# settings influence routing, latency, privacy, retention, and output detail.
# A new engineer should start here before tracing the deeper pipeline.
#
# These runtime knobs are intentionally centralized because they affect cost,
# latency, timeout behavior, and extraction quality across multiple stages.

RUNTIME_ENV = os.getenv("ENV", "").strip().lower()
IS_PRODUCTION_DEFAULT = os.getenv("RENDER", "").strip().lower() == "true" or RUNTIME_ENV == "production"


def env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

PARALLEL_LLM_CALLS = 6
CHUNK_CHAR_LIMIT = 8000
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "3200"))
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "5000"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "150"))
SINGLE_CALL_MAX_RELEVANT_CHARS = int(os.getenv("SINGLE_CALL_MAX_RELEVANT_CHARS", "10000"))
SINGLE_CALL_MAX_PAGES = int(os.getenv("SINGLE_CALL_MAX_PAGES", "5"))
SINGLE_CALL_MAX_SEGMENTS = int(os.getenv("SINGLE_CALL_MAX_SEGMENTS", "6"))
OCR_NOISE_THRESHOLD = float(os.getenv("OCR_NOISE_THRESHOLD", "0.32"))
COMPLEXITY_THRESHOLD = float(os.getenv("COMPLEXITY_THRESHOLD", "4.0"))
PDF_MIN_TEXT_CHARS_TOTAL = int(os.getenv("PDF_MIN_TEXT_CHARS_TOTAL", "400"))
PDF_SUBSTANTIAL_TEXT_PAGE_CHARS = int(os.getenv("PDF_SUBSTANTIAL_TEXT_PAGE_CHARS", "180"))
PDF_LOW_TEXT_PAGE_CHARS = int(os.getenv("PDF_LOW_TEXT_PAGE_CHARS", "60"))
# A slightly lower default keeps scanned register excerpts readable while
# shrinking multimodal payloads enough to reduce latency and timeout risk.
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "110"))
MAX_VISUAL_PAGES = int(os.getenv("MAX_VISUAL_PAGES", "8"))
# Hybrid image batches stay conservative by default because scanned registry
# PDFs are one of the most expensive and timeout-prone workloads.
MAX_VISUAL_PAGES_PER_CALL = int(os.getenv("MAX_VISUAL_PAGES_PER_CALL", "2"))
MAX_VISUAL_PAGES_PER_CALL_VISION = int(os.getenv("MAX_VISUAL_PAGES_PER_CALL_VISION", "1"))
MAX_VISUAL_PAGES_VISION = int(os.getenv("MAX_VISUAL_PAGES_VISION", str(MAX_VISUAL_PAGES)))
MAX_VISUAL_PAGES_HYBRID = int(os.getenv("MAX_VISUAL_PAGES_HYBRID", str(MAX_VISUAL_PAGES_PER_CALL)))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
OPENAI_SERVICE_TIER = os.getenv("OPENAI_SERVICE_TIER", "flex")
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "90"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
OPENAI_RETRY_BACKOFF_SECONDS = float(os.getenv("OPENAI_RETRY_BACKOFF_SECONDS", "1.0"))
OPENAI_RETRY_JITTER_SECONDS = float(os.getenv("OPENAI_RETRY_JITTER_SECONDS", "0.5"))
OPENAI_PROMPT_CACHE_RETENTION = os.getenv("OPENAI_PROMPT_CACHE_RETENTION", "24h")
# Prompt caching can widen the retention surface for sensitive KYC documents,
# so it stays opt-in only and is disabled by default in every environment.
OPENAI_ENABLE_PROMPT_CACHING = env_flag("OPENAI_ENABLE_PROMPT_CACHING", False)
OPENAI_MAX_IMAGE_COUNT = int(os.getenv("OPENAI_MAX_IMAGE_COUNT", str(MAX_VISUAL_PAGES_PER_CALL)))
OPENAI_MAX_BASE64_BYTES = int(os.getenv("OPENAI_MAX_BASE64_BYTES", str(6 * 1024 * 1024)))
OPENAI_MAX_TOTAL_PAYLOAD_BYTES = int(os.getenv("OPENAI_MAX_TOTAL_PAYLOAD_BYTES", str(8 * 1024 * 1024)))
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024)))
REQUEST_ID_HEADER = "X-Request-ID"
UPSTREAM_FAILURE_THRESHOLD = int(os.getenv("UPSTREAM_FAILURE_THRESHOLD", "3"))
UPSTREAM_CIRCUIT_OPEN_SECONDS = float(os.getenv("UPSTREAM_CIRCUIT_OPEN_SECONDS", "30"))
JOB_PROCESSING_TIMEOUT_SECONDS = float(os.getenv("JOB_PROCESSING_TIMEOUT_SECONDS", "240"))
PRIVACY_STRICT_MINIMIZATION = env_flag("PRIVACY_STRICT_MINIMIZATION", IS_PRODUCTION_DEFAULT)
PRIVACY_ENABLE_PSEUDONYMIZATION = env_flag("PRIVACY_ENABLE_PSEUDONYMIZATION", False)
OPENAI_INCLUDE_SOURCE_METADATA = env_flag("OPENAI_INCLUDE_SOURCE_METADATA", not PRIVACY_STRICT_MINIMIZATION)
PUBLIC_ERROR_INCLUDE_DETAILS = env_flag("PUBLIC_ERROR_INCLUDE_DETAILS", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_EVIDENCE_TEXT = env_flag("RESPONSE_INCLUDE_EVIDENCE_TEXT", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_LEGACY_IDS = env_flag("RESPONSE_INCLUDE_LEGACY_IDS", not IS_PRODUCTION_DEFAULT)
RESPONSE_INCLUDE_SOURCE_FILE = env_flag("RESPONSE_INCLUDE_SOURCE_FILE", not IS_PRODUCTION_DEFAULT)
HEALTH_DETAILS_ENABLED = env_flag("HEALTH_DETAILS_ENABLED", False)
DEBUG_ENDPOINTS_ENABLED = env_flag("DEBUG_ENDPOINTS_ENABLED", False)
DEBUG_ENDPOINTS_TOKEN = os.getenv("KYCLARITY_DEBUG_TOKEN", "").strip()
JOB_RETENTION_COMPLETED_SECONDS = float(os.getenv("JOB_RETENTION_COMPLETED_SECONDS", "900"))
JOB_RETENTION_FAILED_SECONDS = float(os.getenv("JOB_RETENTION_FAILED_SECONDS", "300"))
JOB_RETENTION_TIMED_OUT_SECONDS = float(os.getenv("JOB_RETENTION_TIMED_OUT_SECONDS", "300"))
RETENTION_INCLUDE_EVIDENCE_TEXT = env_flag("RETENTION_INCLUDE_EVIDENCE_TEXT", False)
RETENTION_INCLUDE_SOURCE_FILE = env_flag("RETENTION_INCLUDE_SOURCE_FILE", False)
RETENTION_INCLUDE_LEGACY_IDS = env_flag("RETENTION_INCLUDE_LEGACY_IDS", False)
# Privacy-first LLM caps keep parser-assisted fallbacks focused on the smallest
# reasonable subset of document text instead of forwarding whole records.
STRICT_LLM_MAX_SEGMENTS = int(os.getenv("STRICT_LLM_MAX_SEGMENTS", "4"))
STRICT_LLM_MAX_CHARS = int(os.getenv("STRICT_LLM_MAX_CHARS", "6000"))
EXTRACTION_CACHE_TTL_SECONDS = float(os.getenv("EXTRACTION_CACHE_TTL_SECONDS", "300"))
EXTRACTION_CACHE_MAX_ENTRIES = int(os.getenv("EXTRACTION_CACHE_MAX_ENTRIES", "256"))
LOG_STACKTRACES = env_flag("LOG_STACKTRACES", not IS_PRODUCTION_DEFAULT)
CORS_ALLOW_ALL = env_flag("CORS_ALLOW_ALL", not IS_PRODUCTION_DEFAULT)
ALLOWED_CORS_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_CORS_ORIGINS", "").split(",") if origin.strip()]

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".csv",
    ".json",
    ".md",
    ".docx",
    ".pptx",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/csv",
    "application/json",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/tiff",
    "image/bmp",
}
CONFIDENCE_ORDER = {"high": 3, "medium": 2, "low": 1}
PERSON_SUFFIX_TOKENS = {"jr", "sr", "ii", "iii", "iv"}
COMPANY_SUFFIX_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(form).replace(r"\ ", r"\s+")
        for form in sorted(
            {
                *[form for profile in JURISDICTIONS_CONFIG.values() for form in profile.legal_forms],
                "mbh",
                "ltd",
                "limited",
                "llc",
                "inc",
                "incorporated",
                "corp",
                "corporation",
                "plc",
                "oy",
                "ab",
                "kgaa",
                "bv",
                "nv",
            },
            key=len,
            reverse=True,
        )
    )
    + r")\b",
    re.I,
)
CAPITAL_LABEL_PATTERNS = CONFIG_CAPITAL_LABEL_PATTERNS
CONTRIBUTION_HEADER_PATTERNS = (
    r"gesellschafter/?in.*stammeinlage",
    r"shareholders?.*(capital|contribution|holding|ownership)",
    r"shareholder register",
    r"capital subscribed",
    r"capital paid",
    r"capital contribution",
    r"apports?",
    r"associ[ée]s?.*apports?",
    r"soci[ée]taires?.*apports?",
    r"quote",
)
TOTAL_LINE_PATTERNS = (
    r"^summen?:",
    r"^sum(?:me)?:",
    r"^gesamt(?:summe)?:",
    r"^total(?:e)?:",
    r"^totale:",
)
CURRENCY_SYMBOL_TO_CODE = {
    "€": "EUR",
    "$": "USD",
    "£": "GBP",
    "CHF": "CHF",
    "PLN": "PLN",
    "CZK": "CZK",
    "HUF": "HUF",
}
GENERIC_CURRENCY_PATTERN = re.compile(
    r"\b(EUR|USD|CHF|GBP|PLN|CZK|HUF|AUD|CAD|JPY|SEK|NOK|DKK|RON|BGN|RSD|TRY|CNY|HKD|SGD)\b|[€$£]"
)

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
request_method_ctx: ContextVar[str] = ContextVar("request_method", default="-")
request_path_ctx: ContextVar[str] = ContextVar("request_path", default="-")

SENSITIVE_LOG_FIELD_NAMES = {
    "evidence_text",
    "content",
    "input",
    "instructions",
    "address",
    "canonical_name",
    "name",
    "birth_date",
    "date_of_birth",
    "dob",
    "ownership_percent",
    "prompt",
    "output_text",
    "data_url",
}

BASE_EXTRACTION_PROMPT = """
You are a KYC/UBO extraction engine.

Task:
Extract ONLY explicitly supported entities and objective ownership/control/role relationships from the provided document chunk.

Priority:
Ownership structure extraction is critical.
You must pay special attention to:
- shareholders
- shareholding percentages
- ownership chains
- parent/subsidiary relationships
- corporate structure diagrams
- foundation and trust control roles
- beneficial ownership statements
- directors / trustees / beneficiaries only where explicitly stated
- multilingual corporate register documents across Austria, Germany, Switzerland, Luxembourg, Liechtenstein, and similar jurisdictions

Hard rules:
- Do not invent facts.
- Do not perform legal UBO classification.
- Do not infer ownership percentages unless explicitly stated.
- Only use ownership_percent for relationship_type="owns".
- If an ownership or shareholder relationship is explicit but no percentage is stated, keep the relationship and set ownership_percent to null.
- Percentages may appear in prose, tables, bullet lists, OCR-imperfect text, or inline company registers.
- Associate each percentage with the correct from_entity_name and to_entity_name whenever explicitly supported.
- If multiple ownership rows or multiple shareholders are listed, extract each relationship separately.
- Extract role relationships even when no percentage is present.
- Preserve original names exactly as written, and also create a normalized canonical_name.
- Every extracted item must include evidence_text copied from the chunk.
- If page number or source file is unavailable, return null for those fields.
- Return JSON only.
- Do not include any explanatory text outside the JSON.

Allowed entity types:
- person
- company
- trust
- foundation
- government_body
- address
- document

Allowed relationship types:
- owns
- shareholder_of
- managing_director_of
- limited_partner_of
- general_partner_of
- foundation_board_member_of
- founder_of_foundation
- beneficiary_of_foundation
- supervisory_board_member_of
- controls
- other_role
- registered_at
- mentioned_in
- merged_with
- absorbed_entity_of

Ownership extraction guidance:
- If text says "X owns 25% of Y", extract a relationship from X to Y with relationship_type="owns" and ownership_percent=25.
- If text says "Shareholder: X - 25%" and the company is clear from context, extract relationship_type="owns" with ownership_percent=25.
- If text says "Y is 100% owned by X", extract from X to Y with relationship_type="owns" and ownership_percent=100.
- If text says "X holds 12.5 percent", normalize ownership_percent to 12.5.
- If text uses comma decimals such as "12,5%", normalize ownership_percent to 12.5.
- If a relationship is present in a table or list, still extract it.
- When possible, evidence_text for a relationship should include both the owner name, owned entity, and the percentage.
- If the source shows a role without an explicit percentage, use the matching role relationship type and keep ownership_percent null.
- For diagrams: company boxes are legal entities, person boxes are natural persons, arrows/lines imply relationships, and labels such as GF, Kommanditist, Stiftungsvorstand, Begünstigter, Stifter, Aufsichtsrat must be mapped to the closest supported relationship type.
- Recognize international legal forms such as GmbH, AG, KG, OG, OHG, e.K., Verein, Privatstiftung, Stiftung, S.à r.l., S.A., S.C.A., SPF, Fondation, Anstalt.
- Recognize registration numbers such as FN, HRB, HRA, CHE, RCS, and FL references when visible.
- Support multilingual role labels such as Geschäftsführer, Vorstand, Aufsichtsrat, director, board member, trustee, beneficiary, administrateur, bénéficiaire.
- If a diagram relationship is unclear, keep the ambiguity in ambiguities instead of guessing.

For entities, return objects with:
- entity_id: string
- entity_type: one of the allowed entity types
- name: string
- canonical_name: string
- jurisdiction: string or null
- registration_number: string or null
- address: string or null
- source_file: string or null
- page: integer or null
- evidence_text: string
- confidence: one of high, medium, low

For relationships, return objects with:
- relationship_id: string
- from_entity_name: string
- to_entity_name: string
- relationship_type: one of the allowed relationship types
- ownership_percent: number or null
- ownership_basis: one of direct, indirect, unknown
- source_file: string or null
- page: integer or null
- evidence_text: string
- confidence: one of high, medium, low

Return exactly this JSON shape:
{
  "entities": [],
  "relationships": [],
  "ambiguities": []
}
""".strip()

TEXT_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input is text-first.
- Rely on the provided text content and preserve evidence_text as directly quoted document text where possible.
- Do not assume missing visual structure beyond what is explicitly reflected in the text.
""".strip()
)

VISION_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input is image-first.
- Read the visible document pages directly instead of assuming OCR has already extracted the content.
- Use visible layout cues such as rows, columns, boxes, headers, tables, charts, registry fields, and organigram structures.
- Only extract facts that are visibly supported in the page images.
- If text is blurry or unreadable, stay conservative.
- evidence_text may be a short visible text excerpt or concise visual evidence grounded in the image.
""".strip()
)

HYBRID_EXTRACTION_PROMPT = (
    BASE_EXTRACTION_PROMPT
    + "\n\n"
    + """
Input modality guidance:
- The input combines document text and page images.
- Use both sources together and prefer the combination that yields the clearest evidence.
- Use the text for exact wording where available, and use the images for tables, charts, layout, and text that may be incomplete in extraction.
- Do not duplicate facts just because they appear in both text and image input.
- evidence_text should prefer the clearest grounded excerpt available from the combined input.
""".strip()
)

UBO_PROMPT = """
You are a KYC/UBO resolution engine.

You will receive structured JSON with:
- entities
- relationships
- ambiguities

Task:
1. deduplicate entities
2. reconcile conflicting names into canonical entities
3. compute direct and indirect ownership/control chains
4. identify ultimate beneficial owners (UBOs)
5. flag unresolved ambiguities
6. produce a final graph

Hard rules:
- Do not invent missing links.
- Only compute indirect ownership when the intermediate links are explicitly present.
- If multiple interpretations are possible, keep all plausible interpretations in notes and mark them unresolved.
- A UBO must be a natural person unless the data is insufficient.
- Prefer explicit evidence over heuristic matching.
- Return JSON only.
- Do not include explanatory text outside the JSON.

Return exactly this JSON shape:
{
  "entities": [],
  "relationships": [],
  "ubo_analysis": {
    "ubo_list": [
      {
        "person_name": "string",
        "canonical_name": "string",
        "total_effective_ownership_percent": "number|null",
        "control_basis": ["ownership", "voting_rights", "management_control", "other"],
        "chains": ["string"],
        "confidence": "high|medium|low"
      }
    ],
    "chains": [
      {
        "ubo_name": "string",
        "path": ["string"],
        "effective_ownership_percent": "number|null",
        "basis": "direct|indirect|control_only"
      }
    ],
    "notes": [],
    "unresolved_ambiguities": []
  }
}
""".strip()


@dataclass
class DocumentSegment:
    """A provenance-aware text fragment derived from one uploaded document."""

    source_file: str | None
    page: int | None
    text: str


@dataclass
class DocumentChunk:
    """A chunk prepared for one text-only LLM extraction call."""

    source_file: str | None
    page: int | None
    text: str


@dataclass
class VisualDocumentPage:
    """A rendered or uploaded image page prepared for multimodal extraction."""

    source_file: str | None
    page: int | None
    mime_type: str
    data_url: str


@dataclass
class FileIngestionPlan:
    """Normalized ingestion result for one uploaded file.

    Downstream extraction code works exclusively with this structure so file
    type specific handling stays localized to the routing layer.
    """

    pipeline: str
    segments: list[DocumentSegment]
    visual_pages: list[VisualDocumentPage]
    relevant_segments: list[DocumentSegment]
    strategy_hint: str | None = None
    document_class: str = "generic_unstructured_document"
    decision_trace: list[str] = field(default_factory=list)


@dataclass
class UploadedFilePayload:
    """Materialized upload data that can outlive the request/stream lifecycle."""

    filename: str
    content_type: str
    raw: bytes


@dataclass
class ExtractionJob:
    """In-memory async extraction job used to avoid long-lived sync requests."""

    job_id: str
    request_id: str
    status: str
    created_at: str
    updated_at: str
    files: list[str]
    started_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
    retry_count: int = 0
    result: dict[str, Any] | None = None
    last_error: dict[str, Any] | None = None


@dataclass
class PdfInspectionResult:
    """Heuristic PDF characterization used to choose text, vision, or hybrid flow."""

    text_segments: list[DocumentSegment]
    total_text_chars: int
    page_count: int
    low_text_pages: list[int]
    substantial_text_pages: list[int]
    pipeline: str


@dataclass
class ParsedMoneyAmount:
    amount: float
    currency: str | None
    raw_text: str


@dataclass
class ProcessingStrategyMetrics:
    """Deterministic signals used to choose single-call versus chunked extraction."""

    relevant_char_count: int
    page_count: int
    segment_count: int
    ocr_noise_score: float
    complexity_score: float


def clear_uploaded_file_payloads(file_payloads: list["UploadedFilePayload"]) -> None:
    """Drop raw document bytes as soon as processing no longer needs them."""

    for payload in file_payloads:
        payload.raw = b""


def clear_document_segments(segments: list["DocumentSegment"]) -> None:
    """Wipe request-local extracted text once downstream processing is finished."""

    for segment in segments:
        segment.text = ""


def clear_visual_pages(visual_pages: list["VisualDocumentPage"]) -> None:
    """Wipe in-memory image payloads after multimodal processing finishes."""

    for visual_page in visual_pages:
        visual_page.data_url = ""


def sanitize_text_for_logs(text: Any, *, max_length: int = 240) -> str:
    """Redact common personal and secret-bearing patterns from log strings.

    The backend handles KYC/UBO records, so even operational logs must avoid
    carrying raw names, birth dates, addresses, document snippets, prompt
    bodies, or credentials. The sanitizer intentionally trades away forensic
    detail for privacy-safe observability.
    """

    if text is None:
        return ""
    sanitized = str(text)
    sanitized = re.sub(r"data:[^,]+,[A-Za-z0-9+/=]+", "[redacted_data_url]", sanitized)
    sanitized = re.sub(r"(?i)(api[_-]?key|authorization)\s*[:=]\s*(?:bearer\s+)?[^,\s]+", r"\1=[redacted]", sanitized)
    sanitized = re.sub(r"(?i)\bbearer\s+[^,\s]+", "bearer [redacted]", sanitized)
    sanitized = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[redacted_email]", sanitized)
    sanitized = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[redacted_date]", sanitized)
    sanitized = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*\d[\d\s.,']*\b|[€$£]\s*\d[\d\s.,']*", "[redacted_amount]", sanitized)
    sanitized = re.sub(r"\b\d{1,3}(?:[.,]\d+)?\s*%", "[redacted_percent]", sanitized)
    sanitized = re.sub(r"\bFN\s*\d+\s*[A-Za-z]?\b", "[redacted_registration]", sanitized, flags=re.I)
    sanitized = re.sub(
        r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.-]+(?:straße|strasse|gasse|weg|platz|allee|asse|road|street|lane)\s+\d[\w/-]*",
        "[redacted_address]",
        sanitized,
        flags=re.I,
    )
    sanitized = re.sub(r"\b(?:[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+){1,3})\b", "[redacted_name]", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized[:max_length]


def sanitize_value_for_logging(value: Any) -> Any:
    """Recursively sanitize structured values before they reach JSON logs."""

    if value is None:
        return None
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, nested in value.items():
            if str(key).lower() in SENSITIVE_LOG_FIELD_NAMES:
                sanitized[key] = "[redacted]"
            else:
                sanitized[key] = sanitize_value_for_logging(nested)
        return sanitized
    if isinstance(value, list):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, tuple):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, (int, float, bool)):
        return value
    return sanitize_text_for_logs(value)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_ctx.get()),
            "method": getattr(record, "method", request_method_ctx.get()),
            "route": getattr(record, "route", request_path_ctx.get()),
            "step": getattr(record, "step", "app"),
            "status": getattr(record, "status", "unknown"),
            "message": sanitize_text_for_logs(record.getMessage()),
        }

        error_type = getattr(record, "error_type", None)
        duration_ms = getattr(record, "duration_ms", None)
        upstream_service = getattr(record, "upstream_service", None)
        payload_size = getattr(record, "payload_size", None)
        response_status = getattr(record, "response_status", None)
        attempt = getattr(record, "attempt", None)
        details = getattr(record, "details", None)
        if error_type:
            payload["error_type"] = error_type
        if duration_ms is not None:
            payload["duration_ms"] = round(duration_ms, 2)
        if upstream_service:
            payload["upstream_service"] = upstream_service
        if payload_size is not None:
            payload["payload_size"] = payload_size
        if response_status is not None:
            payload["response_status"] = response_status
        if attempt is not None:
            payload["attempt"] = attempt
        if details:
            payload["details"] = sanitize_value_for_logging(details)
        if record.exc_info and LOG_STACKTRACES:
            payload["stacktrace"] = sanitize_text_for_logs(self.formatException(record.exc_info), max_length=1200)

        return json.dumps(payload, ensure_ascii=True)


def configure_logging() -> logging.Logger:
    """Initialize structured JSON logging for application and request events."""

    logger = logging.getLogger("kyclarity")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.propagate = False
    return logger


logger = configure_logging()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# ---------------------------------------------------------------------------
# Process-local runtime state
# ---------------------------------------------------------------------------
#
# The backend intentionally keeps only short-lived in-memory state here:
# - an upstream circuit-breaker snapshot
# - async job state for polling clients
# Neither structure is durable storage.
# In-memory circuit-breaker state is intentionally process-local. It is good
# enough to avoid hammering a degraded upstream from one worker without adding
# external coordination complexity to the request path.
upstream_health_state: dict[str, dict[str, Any]] = defaultdict(
    lambda: {
        "reachable": True,
        "consecutive_failures": 0,
        "last_error_type": None,
        "last_error_message": None,
        "last_status_code": None,
        "last_failure_at": None,
    }
)
extraction_jobs: dict[str, ExtractionJob] = {}
request_id_job_index: dict[str, str] = {}
extraction_result_cache: dict[str, dict[str, Any]] = {}


class UpstreamServiceError(HTTPException):
    """Structured upstream failure used across handlers and partial fallbacks."""

    def __init__(
        self,
        *,
        status_code: int,
        message: str,
        stage: str,
        upstream_service: str,
        error_kind: str,
        details: str,
        upstream_status_code: int | None = None,
        model: str | None = None,
        retry_attempt: int | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.stage = stage
        self.upstream_service = upstream_service
        self.error_kind = error_kind
        self.details = details
        self.upstream_status_code = upstream_status_code
        self.model = model
        self.retry_attempt = retry_attempt


def error_code_for_status(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_server_error",
        502: "upstream_error",
        503: "upstream_unavailable",
        504: "upstream_timeout",
    }.get(status_code, "http_error")


def log_event(
    level: int,
    message: str,
    *,
    step: str,
    status: str,
    request: Request | None = None,
    error_type: str | None = None,
    duration_ms: float | None = None,
    upstream_service: str | None = None,
    payload_size: int | None = None,
    response_status: int | None = None,
    attempt: int | None = None,
    details: str | None = None,
    exc_info: Any = None,
) -> None:
    request_id = request_id_ctx.get()
    method = request_method_ctx.get()
    route = request_path_ctx.get()
    if request is not None:
        request_id = get_request_id_from_state(request)
        method = request.method
        route = request.url.path

    logger.log(
        level,
        sanitize_text_for_logs(message),
        extra={
            "request_id": request_id,
            "method": method,
            "route": route,
            "step": step,
            "status": status,
            "error_type": error_type,
            "duration_ms": duration_ms,
            "upstream_service": upstream_service,
            "payload_size": payload_size,
            "response_status": response_status,
            "attempt": attempt,
            "details": sanitize_value_for_logging(details),
        },
        exc_info=exc_info,
    )


def public_error_details(details: Any) -> str | None:
    """Expose only sanitized error detail strings to callers.

    Production callers need structured failure categories, not raw payload
    fragments. We therefore keep details terse and sanitized by default.
    """

    if not details:
        return None
    sanitized = sanitize_text_for_logs(details, max_length=200)
    if not PUBLIC_ERROR_INCLUDE_DETAILS and IS_PRODUCTION_DEFAULT:
        return sanitized or "Details redacted by server policy."
    return sanitized


def build_error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    *,
    extra_error_fields: dict[str, Any] | None = None,
) -> JSONResponse:
    error_payload = {"code": code, "message": message, "request_id": request_id}
    if extra_error_fields:
        sanitized_extra: dict[str, Any] = {}
        for key, value in extra_error_fields.items():
            if value is None:
                continue
            if key == "details":
                detail_value = public_error_details(value)
                if detail_value:
                    sanitized_extra[key] = detail_value
            else:
                sanitized_extra[key] = sanitize_value_for_logging(value) if isinstance(value, (dict, list, tuple)) else value
        error_payload.update(sanitized_extra)
    return JSONResponse(
        status_code=status_code,
        content={"error": error_payload},
        headers={REQUEST_ID_HEADER: request_id},
    )


def get_request_id_from_state(request: Request) -> str:
    return getattr(request.state, "request_id", request_id_ctx.get())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_retention_seconds(status: str) -> float:
    if status == "completed":
        return JOB_RETENTION_COMPLETED_SECONDS
    if status == "timed_out":
        return JOB_RETENTION_TIMED_OUT_SECONDS
    return JOB_RETENTION_FAILED_SECONDS


def purge_expired_jobs() -> None:
    """Drop completed/failed jobs quickly to avoid retaining personal data."""

    now = time.time()
    expired_ids: list[str] = []
    for job_id, job in extraction_jobs.items():
        if job.status not in {"completed", "failed", "timed_out"}:
            continue
        terminal_at = job.completed_at or job.failed_at or job.updated_at
        try:
            terminal_ts = datetime.fromisoformat(terminal_at).timestamp() if terminal_at else None
        except Exception:
            terminal_ts = None
        if terminal_ts is None:
            continue
        if (now - terminal_ts) >= job_retention_seconds(job.status):
            expired_ids.append(job_id)

    for job_id in expired_ids:
        job = extraction_jobs.pop(job_id, None)
        if not job:
            continue
        if request_id_job_index.get(job.request_id) == job_id:
            request_id_job_index.pop(job.request_id, None)


def sanitized_job_error_payload(error_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not error_payload:
        return error_payload
    payload = dict(error_payload)
    payload["details"] = public_error_details(payload.get("details"))
    return payload


def minimize_payload_for_retention(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip non-essential sensitive fields before async job results are stored.

    Jobs exist to bridge long-running processing, not to retain rich customer
    document traces. We therefore keep the frontend-facing graph shape intact
    while nulling out high-risk provenance fields unless operators explicitly
    opt in for short-lived debugging scenarios.
    """

    if payload is None:
        return None
    minimized = json.loads(json.dumps(payload))
    for entity in minimized.get("entities", []):
        if not RETENTION_INCLUDE_EVIDENCE_TEXT:
            entity["evidence_text"] = None
        if not RETENTION_INCLUDE_SOURCE_FILE:
            entity["source_file"] = None
        if not RETENTION_INCLUDE_LEGACY_IDS:
            entity["legacy_id"] = None
    for relationship in minimized.get("relationships", []):
        if not RETENTION_INCLUDE_EVIDENCE_TEXT:
            relationship["evidence_text"] = None
        if not RETENTION_INCLUDE_SOURCE_FILE:
            relationship["source_file"] = None
        if not RETENTION_INCLUDE_LEGACY_IDS:
            relationship["legacy_id"] = None
    return minimized


def serialize_job(job: ExtractionJob) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "request_id": job.request_id,
        "status": job.status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "failed_at": job.failed_at,
        "retry_count": job.retry_count,
        "files": job.files,
        "result": job.result,
        "last_error": sanitized_job_error_payload(job.last_error),
    }


def update_job(
    job: ExtractionJob,
    *,
    status: str | None = None,
    result: dict[str, Any] | None = None,
    last_error: dict[str, Any] | None = None,
) -> None:
    now = utc_now_iso()
    if status is not None:
        job.status = status
    job.updated_at = now
    if status == "processing" and job.started_at is None:
        job.started_at = now
    if status == "completed":
        job.completed_at = now
        # Stored job results are minimized because async polling should not
        # silently become a secondary persistence layer for personal data.
        job.result = minimize_payload_for_retention(result)
        job.last_error = last_error
    elif status in {"failed", "timed_out"}:
        job.failed_at = now
        job.last_error = last_error
        if result is not None:
            job.result = minimize_payload_for_retention(result)


def build_job_error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, UpstreamServiceError):
        return serialize_processing_error(exc, default_stage="entity_extraction")
    if isinstance(exc, HTTPException):
        return {
            "stage": "pipeline",
            "upstream_service": "pipeline",
            "type": error_code_for_status(exc.status_code),
            "details": public_error_details(exc.detail) or "Request failed.",
            "request_id": request_id_ctx.get(),
        }
    return {
        "stage": "pipeline",
        "upstream_service": "pipeline",
        "type": type(exc).__name__,
        "details": public_error_details(str(exc)) or "Internal pipeline error.",
        "request_id": request_id_ctx.get(),
    }


def estimate_payload_size(input_payload: Any) -> int:
    try:
        return len(json.dumps(input_payload, ensure_ascii=True, default=str))
    except Exception:
        return len(str(input_payload))


def purge_expired_extraction_cache() -> None:
    """Keep the extraction cache short-lived and strictly operational."""

    if not extraction_result_cache:
        return
    now = time.time()
    expired_keys = [
        key
        for key, entry in extraction_result_cache.items()
        if (now - entry.get("created_at", now)) >= EXTRACTION_CACHE_TTL_SECONDS
    ]
    for key in expired_keys:
        extraction_result_cache.pop(key, None)


def normalize_cache_payload(value: Any) -> Any:
    """Normalize request payloads into a stable, privacy-safe cache fingerprint."""

    if isinstance(value, str):
        return normalize_whitespace(value)
    if isinstance(value, list):
        return [normalize_cache_payload(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key in sorted(value.keys()):
            nested = value[key]
            if key == "image_url" and isinstance(nested, str):
                normalized[key] = hashlib.sha256(nested.encode("utf-8")).hexdigest()
            else:
                normalized[key] = normalize_cache_payload(nested)
        return normalized
    return value


def build_extraction_cache_key(*, cache_scope: str, schema_name: str, input_payload: Any) -> str:
    normalized_payload = normalize_cache_payload(input_payload)
    serialized = json.dumps(normalized_payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{OPENAI_MODEL}:{schema_name}:{cache_scope}:{digest}"


def get_cached_extraction_result(cache_key: str, schema: type[BaseModel]) -> BaseModel | None:
    """Return a cached extraction result when an identical request was seen recently."""

    purge_expired_extraction_cache()
    cached = extraction_result_cache.get(cache_key)
    if not cached:
        log_event(logging.INFO, "Extraction cache miss", step="extraction_cache", status="miss")
        return None
    log_event(logging.INFO, "Extraction cache hit", step="extraction_cache", status="hit")
    return schema.model_validate(cached["payload"])


def store_cached_extraction_result(cache_key: str, payload: BaseModel) -> None:
    """Store successful structured extraction results for a short operational TTL."""

    purge_expired_extraction_cache()
    if len(extraction_result_cache) >= EXTRACTION_CACHE_MAX_ENTRIES:
        oldest_key = min(extraction_result_cache.items(), key=lambda item: item[1].get("created_at", 0.0))[0]
        extraction_result_cache.pop(oldest_key, None)
    extraction_result_cache[cache_key] = {
        "created_at": time.time(),
        "payload": payload.model_dump(mode="json"),
    }


def extract_base64_bytes_from_data_url(data_url: str) -> int:
    """Estimate encoded image size from a data URL without decoding the payload."""

    if not data_url or "," not in data_url:
        return 0
    encoded = data_url.split(",", 1)[1]
    return len(encoded.encode("ascii", errors="ignore"))


def sanitize_upstream_details(raw: Any) -> str:
    """Preserve useful upstream diagnostics while stripping payload data."""

    if raw is None:
        return ""
    if isinstance(raw, dict):
        filtered = {
            key: ("[redacted]" if str(key).lower() in SENSITIVE_LOG_FIELD_NAMES else sanitize_value_for_logging(value))
            for key, value in raw.items()
            if str(key).lower() in {"error", "message", "type", "code", "status", "param"}
        }
        text = json.dumps(filtered, ensure_ascii=True, default=str)
    elif isinstance(raw, list):
        text = json.dumps([sanitize_value_for_logging(item) for item in raw[:5]], ensure_ascii=True, default=str)
    else:
        text = str(raw)
    return sanitize_text_for_logs(text, max_length=800)


def calculate_retry_delay(attempt: int) -> float:
    """Apply exponential backoff with jitter so concurrent retries do not synchronize."""

    return OPENAI_RETRY_BACKOFF_SECONDS * (2**attempt) + random.uniform(0, OPENAI_RETRY_JITTER_SECONDS)


def extract_upstream_error_details(exc: APIStatusError) -> tuple[int, str]:
    """Recover the most useful safe-to-log error body from an upstream status failure."""

    status_code = exc.status_code or getattr(exc.response, "status_code", None) or 502
    body = getattr(exc, "body", None)
    if body:
        return status_code, sanitize_upstream_details(body)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            return status_code, sanitize_upstream_details(response.json())
        except Exception:
            try:
                return status_code, sanitize_upstream_details(response.text)
            except Exception:
                pass
    return status_code, sanitize_upstream_details(str(exc))


def enforce_multimodal_guardrails(
    visual_pages: list["VisualDocumentPage"],
    *,
    max_visual_pages_in_call: int,
    text_input: str | None = None,
) -> None:
    """Reject oversized multimodal payloads before they reach the upstream API.

    These checks are conservative on purpose: a local 413 is cheaper and easier
    to explain than paying latency for a request the upstream is likely to
    reject or time out on.
    """

    image_count = len(visual_pages)
    if image_count > min(max_visual_pages_in_call, OPENAI_MAX_IMAGE_COUNT):
        raise HTTPException(status_code=413, detail="Multimodal request exceeds the maximum number of images.")

    total_base64_bytes = sum(extract_base64_bytes_from_data_url(page.data_url) for page in visual_pages)
    if total_base64_bytes > OPENAI_MAX_BASE64_BYTES:
        raise HTTPException(status_code=413, detail="Multimodal image payload exceeds the maximum allowed size.")

    payload_estimate = total_base64_bytes + len((text_input or "").encode("utf-8"))
    if payload_estimate > OPENAI_MAX_TOTAL_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Multimodal request payload is too large.")


def mark_upstream_success(upstream_service: str) -> None:
    state = upstream_health_state[upstream_service]
    state["reachable"] = True
    state["consecutive_failures"] = 0
    state["last_error_type"] = None
    state["last_error_message"] = None
    state["last_status_code"] = None


def mark_upstream_failure(
    upstream_service: str,
    *,
    error_type: str,
    message: str,
    status_code: int | None,
) -> None:
    state = upstream_health_state[upstream_service]
    state["consecutive_failures"] += 1
    state["last_error_type"] = error_type
    state["last_error_message"] = sanitize_text_for_logs(message, max_length=200)
    state["last_status_code"] = status_code
    state["last_failure_at"] = time.time()
    state["reachable"] = state["consecutive_failures"] < UPSTREAM_FAILURE_THRESHOLD


def ensure_upstream_ready(upstream_service: str, *, stage: str) -> None:
    """Fail fast while the local circuit breaker is open for a degraded upstream."""

    state = upstream_health_state[upstream_service]
    last_failure_at = state.get("last_failure_at")
    if not last_failure_at:
        return
    if state.get("consecutive_failures", 0) < UPSTREAM_FAILURE_THRESHOLD:
        return
    if (time.time() - last_failure_at) > UPSTREAM_CIRCUIT_OPEN_SECONDS:
        state["reachable"] = True
        state["consecutive_failures"] = 0
        return
    raise UpstreamServiceError(
        status_code=503,
        message="Upstream service is temporarily unavailable.",
        stage=stage,
        upstream_service=upstream_service,
        error_kind="unavailable",
        details=state.get("last_error_message") or "Circuit breaker open after repeated upstream failures.",
        upstream_status_code=state.get("last_status_code"),
        model=OPENAI_MODEL if upstream_service == "openai" else None,
    )


def serialize_processing_error(exc: Exception, *, default_stage: str) -> dict[str, Any]:
    """Normalize internal exceptions into the partial-result error shape."""

    if isinstance(exc, UpstreamServiceError):
        stage = "entity_extraction" if exc.stage.startswith("llm_") else exc.stage
        payload = {
            "stage": stage,
            "upstream_service": exc.upstream_service,
            "type": exc.error_kind,
            "details": public_error_details(exc.details),
            "request_id": request_id_ctx.get(),
        }
        if exc.upstream_status_code is not None:
            payload["upstream_status_code"] = exc.upstream_status_code
        if exc.model:
            payload["model"] = exc.model
        if exc.retry_attempt is not None:
            payload["retry_attempt"] = exc.retry_attempt
        return payload
    if isinstance(exc, HTTPException):
        return {
            "stage": default_stage,
            "upstream_service": "pipeline",
            "type": error_code_for_status(exc.status_code),
            "details": public_error_details(exc.detail),
            "request_id": request_id_ctx.get(),
        }
    return {
        "stage": default_stage,
        "upstream_service": "pipeline",
        "type": type(exc).__name__,
        "details": public_error_details(str(exc)),
        "request_id": request_id_ctx.get(),
    }


def get_api_key() -> str:
    return os.getenv("KYCLARITY_API_KEY", "").strip()


def is_production_environment() -> bool:
    return IS_PRODUCTION_DEFAULT


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
#
# These helpers deliberately separate matching keys from display values. The
# UI should keep human-readable names, while graph repair, dedupe, and target
# resolution work off canonicalized forms to stay deterministic across OCR
# noise and legal-form variation.
#
def canonicalize_name(name: str) -> str:
    """Build a stable comparison key while preserving display names elsewhere."""

    normalized = re.sub(r"[^\w\s]", " ", name or "")
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return normalized


def confidence_rank(value: str | None) -> int:
    return CONFIDENCE_ORDER.get((value or "").lower(), 0)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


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


def strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(char for char in normalized if not unicodedata.combining(char))


def transliterate_text(text: str) -> str:
    raw = (text or "").lower()
    raw = raw.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return strip_diacritics(raw)


def normalize_company_suffixes(name: str) -> str:
    normalized = transliterate_text(name)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalize_whitespace(normalized)
    tokens = normalized.split()
    while tokens and COMPANY_SUFFIX_PATTERN.fullmatch(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


def normalize_person_name(name: str) -> str:
    normalized = transliterate_text(strip_person_titles(name))
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalize_whitespace(normalized)
    return normalized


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


def person_name_tokens(name: str) -> list[str]:
    return [token for token in normalize_person_name(name).split() if token]


def company_core_name(name: str) -> str:
    return normalize_company_suffixes(name)


def person_core_name(name: str) -> str:
    tokens = person_name_tokens(name)
    if len(tokens) >= 3 and len(tokens[1]) == 1:
        tokens = [tokens[0], *tokens[2:]]
    return " ".join(tokens)


def person_birth_token(entity: Entity) -> str:
    return (
        extract_embedded_date(entity.name)
        or extract_embedded_date(entity.canonical_name)
        or extract_embedded_date(entity.evidence_text)
        or ""
    )


def person_last_name(name: str) -> str:
    tokens = [token for token in person_name_tokens(name) if token not in PERSON_SUFFIX_TOKENS]
    return tokens[-1] if tokens else ""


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


def extract_ownership_row_hints(text: str) -> list[str]:
    hints: list[str] = []
    patterns = [
        r"\b.+?\b(?:owns?|holds?|h[aä]lt|detient|détient)\s+\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)\s+(?:of\s+)?\b.+",
        r"\b.+?\bis\s+\d{1,3}(?:[.,]\d+)?\s*(?:%|percent)\s+owned by\b.+",
        r"\b(?:shareholder|gesellschafter|participation)\b.{0,40}\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|prozent)",
        r".+\|\s*\d{1,3}(?:[.,]\d+)?\s*%\s*(?:\|.+)?",
    ]
    for line in text.splitlines():
        compact = normalize_whitespace(line)
        if not compact:
            continue
        if any(re.search(pattern, compact, re.IGNORECASE) for pattern in patterns):
            hints.append(compact)
    return hints


def has_register_ownership_markers(text: str | None) -> bool:
    compact = normalize_whitespace(text or "")
    if not compact:
        return False
    patterns = (
        r"\bgesellschafter\b",
        r"\bstammeinlage\b",
        r"\bstammkapital\b",
        r"\banteil(?:e|s)?\b",
        r"\bbeteiligung(?:en)?\b",
        r"\bshareholder(?:s)?\b",
        r"\bcapital contribution\b",
        r"\bowned by\b",
        r"\bholding(?:s)?\b",
        r"\bFN\s*\d+\b",
    )
    return any(re.search(pattern, compact, re.I) for pattern in patterns)


def normalize_ownership_percent(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if 0 <= numeric <= 100 else None

    text = normalize_whitespace(str(value)).lower()
    if not text:
        return None
    if any(token in text for token in ("eur", "€", "usd", "chf")):
        return None
    text = text.replace("o/o", "%").replace("°/o", "%")
    text = re.sub(r"percent(age)?|prozent", "%", text)
    has_percent_marker = "%" in text
    text = re.sub(r"(?<=\d)\s*[,;]\s*(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*%\s*", "%", text)
    if not has_percent_marker and not re.fullmatch(r"\d{1,3}(?:[.,]\d{1,4})?", text):
        return None
    match = re.search(r"(\d{1,3}(?:\.\d{1,3})?)\s*%?", text)
    if not match:
        return None
    try:
        numeric = float(match.group(1))
    except ValueError:
        return None
    if not 0 <= numeric <= 100:
        return None
    return numeric


def detect_currency(value: str | None) -> str | None:
    return share_capital_parser.detect_currency(value)


def _parse_localized_number(raw_number: str) -> float | None:
    candidate = normalize_whitespace(raw_number).replace(" ", "").replace("'", "").replace("’", "")
    if not candidate:
        return None
    last_dot = candidate.rfind(".")
    last_comma = candidate.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        if last_dot > last_comma:
            decimal_sep = "."
            thousands_sep = ","
        else:
            decimal_sep = ","
            thousands_sep = "."
        normalized = candidate.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif "," in candidate:
        suffix = candidate.split(",")[-1]
        normalized = candidate.replace(",", ".") if len(suffix) == 2 else candidate.replace(",", "")
    elif "." in candidate:
        suffix = candidate.split(".")[-1]
        normalized = candidate if len(suffix) == 2 else candidate.replace(".", "")
    else:
        normalized = candidate
    try:
        numeric = float(normalized)
    except ValueError:
        return None
    return numeric if numeric > 0 else None


def parse_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    parsed = share_capital_parser.parse_money_amount(value)
    if not parsed:
        return None
    return ParsedMoneyAmount(
        amount=share_capital_parser.decimal_to_float(parsed.amount),
        currency=parsed.currency,
        raw_text=parsed.raw_text,
    )


def extract_money_amount_candidates(value: str | None) -> list[ParsedMoneyAmount]:
    return [parse_money_amount(candidate.raw_text) for candidate in share_capital_parser.extract_money_amount_candidates(value) if parse_money_amount(candidate.raw_text) is not None]


def select_best_money_amount(value: str | None) -> ParsedMoneyAmount | None:
    return parse_money_amount(value)


def parse_euro_amount(value: str | None) -> float | None:
    parsed = select_best_money_amount(value)
    return parsed.amount if parsed else None


def is_total_line(text: str) -> bool:
    return share_capital_parser.is_total_line(text)


def looks_like_contribution_header(text: str) -> bool:
    return share_capital_parser.looks_like_contribution_header(text)


def looks_like_capital_line(text: str) -> bool:
    return share_capital_parser.looks_like_capital_line(text)


def normalize_shareholder_name_candidate(text: str) -> str:
    return share_capital_parser.normalize_shareholder_name_candidate(text)


def looks_like_shareholder_name_line(text: str) -> bool:
    return share_capital_parser.looks_like_shareholder_name_line(text)


def extract_inline_percentage(text: str | None) -> float | None:
    return normalize_ownership_percent(text)


def strip_person_birth_details(name: str) -> str:
    return share_capital_parser.strip_person_birth_details(name)


def extract_registration_number(text: str) -> str | None:
    registration_number, _ = extract_registration_number_with_jurisdiction(text)
    return registration_number


def detect_entity_jurisdiction(entity: Entity) -> str | None:
    return (
        entity.jurisdiction
        or infer_jurisdiction(entity.registration_number, entity.name, entity.evidence_text)
    )


def extract_share_capital(segments: list[DocumentSegment]) -> tuple[float | None, str | None]:
    result = share_capital_parser.extract_share_capital_details(segments)
    return share_capital_parser.decimal_to_float(result.amount), result.evidence_text


def extract_shareholder_contributions(segments: list[DocumentSegment]) -> list[dict[str, Any]]:
    return [share_capital_parser.contribution_to_public_dict(entry) for entry in share_capital_parser.extract_shareholder_contributions_details(segments)]


def infer_entity_type_from_name(name: str) -> str:
    normalized = normalize_whitespace(name)
    legal_form = detect_legal_form(normalized)
    if legal_form:
        return "company"
    return "person"


# ---------------------------------------------------------------------------
# Parser-first extraction layer
# ---------------------------------------------------------------------------
#
# The functions below exist to keep standard register-style documents out of
# the expensive and less deterministic LLM path whenever the layout is clear
# enough for local parsing.
#
def build_parser_entity(
    *,
    name: str,
    evidence_text: str,
    source_file: str | None,
    page: int | None,
    entity_type: str | None = None,
    registration_number: str | None = None,
    address: str | None = None,
    jurisdiction: str | None = None,
) -> Entity:
    resolved_type = entity_type or infer_entity_type_from_name(name)
    canonical_name = canonicalize_name(strip_person_birth_details(strip_person_titles(name)))
    registration = registration_number or extract_registration_number(evidence_text)
    legal_form = detect_legal_form(name) if resolved_type == "company" else None
    if jurisdiction is None:
        jurisdiction = infer_jurisdiction(registration, name, evidence_text) or ("AT" if legal_form else None)
    return Entity.model_validate(
        {
            "entity_id": f"parser-{uuid.uuid4()}",
            "entity_type": resolved_type,
            "name": normalize_whitespace(name),
            "canonical_name": canonical_name,
            "jurisdiction": jurisdiction,
            "registration_number": registration,
            "address": normalize_whitespace(address) if address else None,
            "source_file": source_file,
            "page": page,
            "evidence_text": evidence_text,
            "confidence": "high",
        }
    )


def build_parser_relationship(
    *,
    from_name: str,
    to_name: str,
    relationship_type: str,
    evidence_text: str,
    source_file: str | None,
    page: int | None,
    ownership_percent: float | None = None,
    confidence: str = "high",
) -> Relationship:
    return Relationship.model_validate(
        {
            "relationship_id": f"parser-rel-{uuid.uuid4()}",
            "from_entity_name": normalize_whitespace(from_name),
            "to_entity_name": normalize_whitespace(to_name),
            "relationship_type": relationship_type,
            "ownership_percent": ownership_percent,
            "ownership_basis": "direct" if ownership_percent is not None else "unknown",
            "source_file": source_file,
            "page": page,
            "evidence_text": evidence_text,
            "confidence": confidence,
        }
    )


def parse_register_subject_entity(segments: list[DocumentSegment]) -> Entity | None:
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for index, line in enumerate(lines):
            if re.match(r"^(?:\d+\s+)?firma\b", line, re.I):
                for candidate in lines[index + 1 : index + 4]:
                    if not candidate or re.match(r"^(?:\d+\s+)?(rechtsform|sitz|gesch[aä]ftsanschrift|kapital|gesellschafter)", candidate, re.I):
                        break
                    if detect_legal_form(candidate) or len(candidate.split()) >= 2:
                        return build_parser_entity(
                            name=candidate,
                            evidence_text=f"{line}\n{candidate}",
                            source_file=segment.source_file,
                            page=segment.page,
                            entity_type="company",
                        )
        for line in lines[:5]:
            if detect_legal_form(line):
                return build_parser_entity(
                    name=line,
                    evidence_text=line,
                    source_file=segment.source_file,
                    page=segment.page,
                    entity_type="company",
                )
    return None


def parse_register_address(segments: list[DocumentSegment]) -> tuple[str | None, str | None, int | None]:
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        for index, line in enumerate(lines):
            normalized_line = transliterate_text(line)
            if re.match(r"^(?:\d+\s+)?geschaeftsanschrift\b", normalized_line, re.I) or re.match(r"^(?:\d+\s+)?gesch[aä]ftsanschrift\b", line, re.I):
                address_lines: list[str] = []
                for candidate in lines[index + 1 : index + 4]:
                    normalized_candidate = transliterate_text(candidate)
                    if re.match(r"^(?:\d+\s+)?(gesellschafter|kapital|vertretungsbefugnis|geschaeftsfuehrer|rechtsform|sitz)\b", normalized_candidate, re.I):
                        break
                    address_lines.append(candidate)
                if address_lines:
                    address = normalize_whitespace(", ".join(address_lines))
                    return address, "\n".join([line, *address_lines]), segment.page
    return None, None, None


def parse_management_names(segments: list[DocumentSegment]) -> list[tuple[str, str, int | None]]:
    recovered: list[tuple[str, str, int | None]] = []
    seen: set[str] = set()
    for segment in segments:
        lines = [normalize_whitespace(line) for line in segment.text.splitlines() if normalize_whitespace(line)]
        in_management_block = False
        for line in lines:
            normalized_line = transliterate_text(line)
            if re.match(r"^(?:\d+\s+)?(geschaeftsfuehrer|gesch[aä]ftsf[üu]hrer|director|vorstand|board member)\b", normalized_line, re.I):
                in_management_block = True
                continue
            if in_management_block and re.match(r"^(?:\d+\s+)?(gesellschafter|kapital|rechtsform|sitz|geschaeftsanschrift|gesch[aä]ftsanschrift)\b", normalized_line, re.I):
                in_management_block = False
                continue
            if not in_management_block:
                continue
            if not looks_like_shareholder_name_line(line):
                continue
            normalized = canonicalize_name(strip_person_birth_details(strip_person_titles(line)))
            if normalized in seen:
                continue
            recovered.append((line, line, segment.page))
            seen.add(normalized)
    return recovered


def parse_register_legend_relationships(segments: list[DocumentSegment], subject_entity: Entity | None) -> list[Relationship]:
    if subject_entity is None:
        return []
    relationships: list[Relationship] = []
    label_map = {
        "general partner": "general_partner_of",
        "komplementär": "general_partner_of",
        "komplementaer": "general_partner_of",
        "limited partner": "limited_partner_of",
        "kommanditist": "limited_partner_of",
        "managing director": "managing_director_of",
        "geschäftsführer": "managing_director_of",
    }
    for segment in segments:
        compact = normalize_whitespace(segment.text).lower()
        for label, relationship_type in label_map.items():
            if label in compact:
                relationships.append(
                    build_parser_relationship(
                        from_name=label,
                        to_name=subject_entity.name,
                        relationship_type=relationship_type,
                        evidence_text=segment.text,
                        source_file=segment.source_file,
                        page=segment.page,
                        confidence="low",
                    )
                )
    return relationships


def build_deterministic_document_facts(
    plan: FileIngestionPlan,
) -> tuple[ChunkExtractionResult | None, bool, list[str]]:
    """Extract parser-first facts for structured register-style documents.

    The parser layer only handles document classes where the layout is stable
    enough to be trustworthy. Everything else still flows into the LLM path.
    """

    if not plan.segments:
        return None, False, []

    parser_first_classes = {
        "corporate_register_excerpt",
        "shareholder_list",
        "share_capital_table",
        "partnership_register",
    }
    if plan.document_class not in parser_first_classes:
        return None, False, []

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    ambiguities: list[str] = []
    subject_entity = parse_register_subject_entity(plan.segments)
    if subject_entity is not None:
        entities.append(subject_entity)
    else:
        ambiguities.append("parser_register: subject entity could not be resolved deterministically")

    if subject_entity is not None:
        address, address_evidence, address_page = parse_register_address(plan.segments)
        if address and address_evidence:
            subject_payload = subject_entity.model_dump()
            subject_payload["address"] = address
            subject_payload["evidence_text"] = choose_preferred_value(subject_payload.get("evidence_text"), address_evidence)
            subject_entity = Entity.model_validate(subject_payload)
            entities[0] = subject_entity
            address_entity = build_parser_entity(
                name=address,
                evidence_text=address_evidence,
                source_file=subject_entity.source_file,
                page=address_page,
                entity_type="address",
                address=address,
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(address_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=subject_entity.name,
                    to_name=address_entity.name,
                    relationship_type="registered_at",
                    evidence_text=address_evidence,
                    source_file=subject_entity.source_file,
                    page=address_page,
                )
            )

        for manager_name, evidence_text, page in parse_management_names(plan.segments):
            manager_entity = build_parser_entity(
                name=manager_name,
                evidence_text=evidence_text,
                source_file=subject_entity.source_file,
                page=page,
                entity_type="person",
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(manager_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=manager_entity.name,
                    to_name=subject_entity.name,
                    relationship_type="managing_director_of",
                    evidence_text=evidence_text,
                    source_file=subject_entity.source_file,
                    page=page,
                )
            )

    contributions = extract_shareholder_contributions(plan.segments)
    if subject_entity is not None and contributions:
        for contribution in contributions:
            owner_name = normalize_whitespace(contribution.get("name") or "")
            if not owner_name:
                continue
            owner_entity = build_parser_entity(
                name=owner_name,
                evidence_text=contribution.get("evidence_text") or owner_name,
                source_file=subject_entity.source_file,
                page=contribution.get("page"),
                entity_type=infer_entity_type_from_name(owner_name),
                jurisdiction=subject_entity.jurisdiction,
            )
            entities.append(owner_entity)
            relationships.append(
                build_parser_relationship(
                    from_name=owner_entity.name,
                    to_name=subject_entity.name,
                    relationship_type="shareholder_of",
                    evidence_text=contribution.get("evidence_text") or owner_name,
                    source_file=subject_entity.source_file,
                    page=contribution.get("page"),
                    ownership_percent=normalize_ownership_percent(contribution.get("ownership_percent")),
                )
            )

    if plan.document_class == "partnership_register" and subject_entity is not None:
        partnership_relationships, partnership_notes = extract_partnership_role_relationships(plan.segments, entities, relationships)
        relationships.extend(partnership_relationships)
        ambiguities.extend(f"parser_partnership: {note}" for note in partnership_notes)

    if plan.document_class == "organigram_or_structure_chart" and subject_entity is not None:
        relationships.extend(parse_register_legend_relationships(plan.segments, subject_entity))

    has_subject = subject_entity is not None
    has_structured_relationships = any(
        relationship.relationship_type in {"shareholder_of", "managing_director_of", "general_partner_of", "limited_partner_of", "registered_at"}
        for relationship in relationships
    )
    sufficient = has_subject and has_structured_relationships
    if has_subject and not has_structured_relationships:
        ambiguities.append("parser_register: subject entity found but no high-confidence structured relationships extracted")

    deduped_entities = merge_entities(deduplicate_entities(entities)) if entities else []
    deduped_relationships = merge_relationships(deduplicate_relationships(relationships)) if relationships else []
    return (
        ChunkExtractionResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in deduped_entities],
                "relationships": [relationship.model_dump(mode="json") for relationship in deduped_relationships],
                "ambiguities": sorted(set(ambiguities)),
            }
        ),
        sufficient,
        sorted(set(ambiguities)),
    )


def split_parser_fallback_snippets(text: str) -> list[str]:
    snippets = [normalize_whitespace(part) for part in re.split(r"[\n;]+", text or "") if normalize_whitespace(part)]
    if not snippets:
        return [normalize_whitespace(text)] if normalize_whitespace(text) else []
    combined: list[str] = []
    for index in range(len(snippets) - 1):
        combined_snippet = normalize_whitespace(f"{snippets[index]} {snippets[index + 1]}")
        if combined_snippet:
            combined.append(combined_snippet)
    return list(dict.fromkeys(snippets + combined))


def build_parser_fallback_segments(
    result: FinalUBOResult,
    ambiguities: list[str],
) -> list[DocumentSegment]:
    """Build a synthetic text corpus from extracted evidence when source text is unavailable.

    Vision-heavy PDFs may produce little or no machine-readable text, which
    means the deterministic capital parser cannot see the original register
    lines. In that case we reuse evidence strings and ambiguity notes already
    produced from the document as a conservative parser fallback.
    """

    segments: list[DocumentSegment] = []
    seen: set[tuple[str | None, int | None, str]] = set()
    for entity in result.entities:
        for snippet in split_parser_fallback_snippets(entity.evidence_text):
            key = (entity.source_file, entity.page, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=entity.source_file, page=entity.page, text=snippet))
    for relationship in result.relationships:
        for snippet in split_parser_fallback_snippets(relationship.evidence_text):
            key = (relationship.source_file, relationship.page, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=relationship.source_file, page=relationship.page, text=snippet))
    for ambiguity in ambiguities:
        for snippet in split_parser_fallback_snippets(ambiguity):
            key = (None, None, snippet)
            if key in seen:
                continue
            seen.add(key)
            segments.append(DocumentSegment(source_file=None, page=None, text=snippet))
    return segments


def _matches_relationship_name(text: str, name: str) -> bool:
    normalized_text = canonicalize_name(strip_person_birth_details(strip_person_titles(text)))
    normalized_name = canonicalize_name(strip_person_birth_details(strip_person_titles(name)))
    name_tokens = [token for token in normalized_name.split() if len(token) > 1]
    return bool(name_tokens) and all(token in normalized_text for token in name_tokens)


def _extract_shareholder_marker(relationship: Relationship) -> str | None:
    evidence = relationship.evidence_text or ""
    pattern = rf"(?:^|\n)\s*([A-Z])\s+{re.escape(relationship.from_entity_name)}\b"
    match = re.search(pattern, evidence)
    return match.group(1) if match else None


def _contribution_amount_candidate_score(candidate: Any, snippet: str) -> tuple[int, int, int, float]:
    raw = normalize_whitespace(getattr(candidate, "raw_text", "") or "")
    compact = normalize_whitespace(snippet)
    end_position = compact.rfind(raw) if raw else -1
    near_capital_terms = 0
    if raw and end_position >= 0:
        window = compact[max(0, end_position - 32) : min(len(compact), end_position + len(raw) + 16)]
        near_capital_terms = int(
            bool(re.search(r"\b(stammeinlage|hierauf geleistet|kapital|einlage|share capital|contribution)\b", window, re.I))
        )
    looks_like_date = bool(re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", raw))
    return (
        int(getattr(candidate, "currency", None) is not None),
        near_capital_terms,
        int(end_position >= 0),
        -float(getattr(candidate, "amount", 0.0)) if looks_like_date else float(getattr(candidate, "amount", 0.0)),
    )


def select_best_contribution_amount(snippet: str) -> ParsedMoneyAmount | None:
    terminal = share_capital_parser.parse_contribution_line_amount(snippet)
    if terminal is not None:
        return ParsedMoneyAmount(
            amount=share_capital_parser.decimal_to_float(terminal.amount),
            currency=terminal.currency,
            raw_text=terminal.raw_text,
        )

    candidates = share_capital_parser.extract_money_amount_candidates(snippet)
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: _contribution_amount_candidate_score(candidate, snippet))
    return ParsedMoneyAmount(
        amount=share_capital_parser.decimal_to_float(best.amount),
        currency=best.currency,
        raw_text=best.raw_text,
    )


def _has_explicit_money_context(text: str) -> bool:
    compact = normalize_whitespace(text)
    if not compact:
        return False
    has_numeric_money_pattern = bool(
        re.search(r"(?:\b[A-Z]{3}\b|[€$£])\s*\d", compact)
        or re.search(r"\d\s*(?:\b[A-Z]{3}\b|[€$£])", compact)
        or re.search(r"\d[.'’,\s]\d{3}(?:[.,]\d{2})?", compact)
    )
    has_share_capital_context = bool(
        re.search(r"\b(stammeinlage|hierauf geleistet|kapital|einlage|share capital|contribution|eur|usd|chf|gbp|pln|czk|huf)\b", compact, re.I)
        or re.search(r"[€$£]", compact)
    )
    if re.search(r"\bgeb\.?\b|\bgeboren\b|\b\d{2}\.\d{2}\.\d{4}\b", compact, re.I) and not has_share_capital_context:
        return False
    return has_numeric_money_pattern and has_share_capital_context


def recover_contributions_from_extracted_evidence(
    result: FinalUBOResult,
    ambiguities: list[str],
) -> list[dict[str, Any]]:
    """Recover contribution amounts from model evidence when raw parser input is missing.

    This is a last-mile deterministic fallback for vision/hybrid documents. It
    never invents contributions: it only uses money values explicitly present in
    extracted evidence or ambiguity notes and only for already extracted
    shareholder relationships.
    """

    shareholder_relationships = [
        relationship
        for relationship in result.relationships
        if relationship.relationship_type in {"shareholder_of", "owns"}
    ]
    if not shareholder_relationships:
        return []

    snippets: list[tuple[str, str | None, int | None]] = []
    for relationship in shareholder_relationships:
        for snippet in split_parser_fallback_snippets(relationship.evidence_text):
            snippets.append((snippet, relationship.source_file, relationship.page))
    for ambiguity in ambiguities:
        for snippet in split_parser_fallback_snippets(ambiguity):
            snippets.append((snippet, None, None))

    recovered: dict[str, dict[str, Any]] = {}
    for relationship in shareholder_relationships:
        rel_key = canonicalize_name(relationship.from_entity_name)
        for snippet, source_file, page in snippets:
            if not _matches_relationship_name(snippet, relationship.from_entity_name):
                continue
            if not _has_explicit_money_context(snippet):
                continue
            # Shareholder rows often contain birth dates or row markers before
            # the actual contribution amount. Prefer the terminal contribution
            # value on the line so person metadata does not get misread as money.
            parsed_amount = select_best_contribution_amount(snippet)
            if parsed_amount is None:
                continue
            recovered[rel_key] = {
                "name": relationship.from_entity_name,
                "amount": parsed_amount.amount,
                "currency": parsed_amount.currency,
                "ownership_percent": normalize_ownership_percent(snippet),
                "evidence_text": snippet,
                "page": relationship.page if relationship.page is not None else page,
                "source_file": relationship.source_file or source_file,
                "source_kind": "llm_evidence_fallback",
                "decision_trace": ["matched_relationship_name_to_evidence_amount"],
            }
            break

    if len(recovered) == len(shareholder_relationships):
        return list(recovered.values())

    marker_map = {
        marker: relationship
        for relationship in shareholder_relationships
        if (marker := _extract_shareholder_marker(relationship))
    }
    each_pattern = re.compile(
        r"(?P<amount>(?:EUR|USD|CHF|GBP|PLN|CZK|HUF|€|\$|£)?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?)\s*"
        r"(?:each|je)\s*(?:for|fuer|für)\s*(?P<labels>[A-Z](?:\s*,\s*[A-Z])*(?:\s*(?:and|und)\s*[A-Z])?)",
        re.I,
    )
    generic_each_pattern = re.compile(
        r"(?P<amount>(?:EUR|USD|CHF|GBP|PLN|CZK|HUF|€|\$|£)?\s*[0-9][0-9\s.'’,]*(?:[.,]\d{2})?)\s*"
        r"(?:each|je)\b",
        re.I,
    )
    for ambiguity in ambiguities:
        for snippet in split_parser_fallback_snippets(ambiguity):
            match = each_pattern.search(snippet)
            if match:
                parsed_amount = select_best_contribution_amount(match.group("amount"))
                if parsed_amount is None:
                    continue
                label_tail_parts = re.split(r"\b(?:for|fuer|für)\b", snippet, maxsplit=1, flags=re.I)
                label_tail = label_tail_parts[1] if len(label_tail_parts) > 1 else match.group("labels")
                labels = [label.upper() for label in re.findall(r"\b([A-Z])\b", label_tail)]
                for label in labels:
                    relationship = marker_map.get(label)
                    if not relationship:
                        continue
                    rel_key = canonicalize_name(relationship.from_entity_name)
                    recovered.setdefault(
                        rel_key,
                        {
                            "name": relationship.from_entity_name,
                            "amount": parsed_amount.amount,
                            "currency": parsed_amount.currency,
                            "ownership_percent": normalize_ownership_percent(snippet),
                            "evidence_text": snippet,
                            "page": relationship.page,
                            "source_file": relationship.source_file,
                            "source_kind": "llm_evidence_fallback",
                            "decision_trace": [f"matched_shareholder_marker:{label}"],
                        },
                    )
                continue

            generic_each_match = generic_each_pattern.search(snippet)
            if not generic_each_match:
                continue
            if not re.search(r"\bshareholders?\b|\bgesellschafter", snippet, re.I):
                continue
            parsed_amount = select_best_contribution_amount(generic_each_match.group("amount"))
            if parsed_amount is None:
                continue
            for relationship in shareholder_relationships:
                rel_key = canonicalize_name(relationship.from_entity_name)
                recovered.setdefault(
                    rel_key,
                    {
                        "name": relationship.from_entity_name,
                        "amount": parsed_amount.amount,
                        "currency": parsed_amount.currency,
                        "ownership_percent": normalize_ownership_percent(snippet),
                        "evidence_text": snippet,
                        "page": relationship.page,
                        "source_file": relationship.source_file,
                        "source_kind": "llm_evidence_fallback",
                        "decision_trace": ["matched_generic_equal_contribution_note"],
                    },
                )

    return list(recovered.values())


def normalize_person_entity(entity: Entity) -> Entity:
    if entity.entity_type != "person":
        return entity
    payload = entity.model_dump()
    cleaned_name = strip_person_birth_details(strip_person_titles(entity.name))
    payload["name"] = cleaned_name or entity.name
    payload["canonical_name"] = canonicalize_name(strip_person_birth_details(strip_person_titles(entity.canonical_name or entity.name)))
    return Entity.model_validate(payload)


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


app = FastAPI(title="KYClarity Ultra-Fast KYC Backend")
app.add_middleware(RequestContextMiddleware)
cors_origins = ["*"] if CORS_ALLOW_ALL else ALLOWED_CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=bool(cors_origins and cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    validate_runtime_configuration()


@app.exception_handler(HTTPException)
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


@app.exception_handler(RequestValidationError)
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


@app.exception_handler(Exception)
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


def image_to_png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_visual_page_from_image(raw: bytes, filename: str) -> VisualDocumentPage:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            data_url = image_to_png_data_url(image.convert("RGB"))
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
    return VisualDocumentPage(source_file=filename or None, page=1, mime_type="image/png", data_url=data_url)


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
        rendered_pages.append(
            VisualDocumentPage(
                source_file=filename or None,
                page=page_number,
                mime_type="image/png",
                data_url=image_to_png_data_url(images[0].convert("RGB")),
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


def collect_document_text(segments: list[DocumentSegment]) -> str:
    return "\n".join(segment.text for segment in segments if segment.text).strip()


# ---------------------------------------------------------------------------
# Ingestion and extraction strategy selection
# ---------------------------------------------------------------------------
#
# This layer decides two things before any heavy extraction happens:
# 1. which technical pipeline to use (`text`, `hybrid`, `vision`)
# 2. which semantic document class the file most likely belongs to
# The rest of the backend uses those decisions to choose parser-first or
# LLM-assisted processing with clear precedence rules.
#
def classify_document_structure(
    *,
    filename: str,
    pipeline: str,
    segments: list[DocumentSegment],
    visual_pages: list[VisualDocumentPage],
) -> tuple[str, list[str]]:
    """Classify the document into a deterministic extraction class.

    The routing decision is intentionally explainable. Standard register and
    cap-table style documents should take the parser-first path, while vision-
    heavy or semantically ambiguous material can still use the LLM-led flow.
    """

    full_text = collect_document_text(segments)
    normalized = normalize_whitespace(full_text).lower()
    reasons: list[str] = []

    if not normalized and visual_pages:
        reasons.append("no reliable text extracted; multimodal interpretation remains necessary")
        return "generic_unstructured_document", reasons

    if re.search(r"\b(privatstiftung|stiftung|foundation|trust|treuhand|beneficiary|settlor|trustee)\b", normalized):
        reasons.append("foundation/trust terminology detected")
        return "foundation_or_trust_document", reasons

    if re.search(r"\b(organigramm|organigram|structure chart|ownership chart|legend|diagramm|ubo)\b", normalized):
        reasons.append("organigram or legend terminology detected")
        return "organigram_or_structure_chart", reasons

    if re.search(r"\b(kommanditgesellschaft|gmbh & co kg|kg\b|og\b|ohg\b|kommanditist|komplement[äa]r|unbeschr[aä]nkt haftende)\b", normalized):
        reasons.append("partnership register markers detected")
        return "partnership_register", reasons

    contribution_markers = (
        has_register_ownership_markers(full_text)
        or bool(re.search(r"\b(stammeinlage|hierauf geleistet|kapitalanteil|share capital|capital contribution)\b", normalized))
    )
    contribution_lines = len(extract_ownership_row_hints(full_text))
    if contribution_markers and contribution_lines >= 2:
        reasons.append("shareholder contribution markers and repeated ownership rows detected")
        return "share_capital_table", reasons

    if re.search(r"\b(shareholder list|gesellschafterliste|gesellschafter/in|shareholder|owner list)\b", normalized):
        reasons.append("shareholder list markers detected")
        return "shareholder_list", reasons

    register_markers = sum(
        1
        for pattern in (
            r"\bfirma\b",
            r"\brechtsform\b",
            r"\bgesch[aä]ftsanschrift\b",
            r"\bsitz\b",
            r"\b(registration|firmenbuch|handelsregister)\b",
        )
        if re.search(pattern, normalized)
    )
    if register_markers >= 2:
        reasons.append("commercial register headings detected")
        return "corporate_register_excerpt", reasons

    reasons.append(f"no strong structured-class heuristic matched for pipeline={pipeline}")
    return "generic_unstructured_document", reasons


def route_uploaded_file(raw: bytes, filename: str, content_type: str) -> FileIngestionPlan:
    """Normalize one upload into a routing plan for the downstream pipeline."""

    input_kind = detect_input_kind(filename, content_type)
    if input_kind == "image":
        visual_page = build_visual_page_from_image(raw, filename)
        document_class, decision_trace = classify_document_structure(
            filename=filename,
            pipeline="vision",
            segments=[],
            visual_pages=[visual_page],
        )
        log_event(logging.INFO, "Pipeline selected=vision for uploaded image", step="ingestion_route", status="ok")
        return FileIngestionPlan(
            pipeline="vision",
            segments=[],
            visual_pages=[visual_page],
            relevant_segments=[],
            strategy_hint="single_call",
            document_class=document_class,
            decision_trace=decision_trace,
        )

    if input_kind == "pdf":
        inspection = inspect_pdf_character(raw, filename)
        relevant_segments = filter_relevant_segments(inspection.text_segments) if inspection.text_segments else []
        pipeline_visual_limit = MAX_VISUAL_PAGES_VISION if inspection.pipeline == "vision" else MAX_VISUAL_PAGES_HYBRID
        # Blend two signals for rendering priority:
        # 1. pages with little text, which are likely scanned tables
        # 2. pages whose extracted text already looks ownership-heavy, because
        #    hybrid OCR often recovers fragments of the most important cap-table page.
        ownership_pages = [
            segment.page
            for segment in relevant_segments
            if segment.page is not None and has_register_ownership_markers(segment.text)
        ]
        visual_candidates = list(dict.fromkeys(ownership_pages + inspection.low_text_pages))
        if not visual_candidates:
            visual_candidates = list(range(1, inspection.page_count + 1))
        if len(visual_candidates) > pipeline_visual_limit:
            log_event(
                logging.INFO,
                (
                    f"Truncated visual page candidates from {len(visual_candidates)} to {pipeline_visual_limit} "
                    f"(total_pdf_pages={inspection.page_count}, pipeline={inspection.pipeline})"
                ),
                step="visual_pages_truncated",
                status="ok",
            )
            visual_candidates = visual_candidates[:pipeline_visual_limit]
        visual_pages = (
            render_pdf_pages_to_images(raw, filename, visual_candidates, max_pages=pipeline_visual_limit)
            if inspection.pipeline != "text"
            else []
        )
        log_event(
            logging.INFO,
            (
                f"Pipeline selected={inspection.pipeline} for uploaded pdf "
                f"(pages={inspection.page_count}, total_text_chars={inspection.total_text_chars}, "
                f"visual_pages={len(visual_pages)})"
            ),
            step="ingestion_route",
            status="ok",
        )
        document_class, decision_trace = classify_document_structure(
            filename=filename,
            pipeline=inspection.pipeline,
            segments=inspection.text_segments,
            visual_pages=visual_pages,
        )
        return FileIngestionPlan(
            pipeline=inspection.pipeline,
            segments=inspection.text_segments,
            visual_pages=visual_pages,
            relevant_segments=relevant_segments,
            strategy_hint="single_call" if inspection.pipeline != "text" else None,
            document_class=document_class,
            decision_trace=decision_trace,
        )

    segments = extract_text_from_text_file(raw, filename, content_type)
    relevant_segments = filter_relevant_segments(segments) if segments else []
    document_class, decision_trace = classify_document_structure(
        filename=filename,
        pipeline="text",
        segments=segments,
        visual_pages=[],
    )
    log_event(logging.INFO, "Pipeline selected=text for uploaded document", step="ingestion_route", status="ok")
    return FileIngestionPlan(
        pipeline="text",
        segments=segments,
        visual_pages=[],
        relevant_segments=relevant_segments,
        document_class=document_class,
        decision_trace=decision_trace,
    )

def score_segment_relevance(segment: DocumentSegment) -> int:
    """Cheap relevance scoring used to avoid wasting model calls on obvious noise."""

    text = normalize_whitespace(segment.text).lower()
    if not text:
        return 0

    keyword_groups = {
        "ownership": (
            "owner",
            "ownership",
            "shareholder",
            "shares",
            "beneficial",
            "ubo",
            "holding",
            "owned by",
            "beneficial owner",
            "capital",
            "quota",
            "equity",
            "stake",
            "parent company",
            "subsidiary",
            "anteil",
            "beteiligung",
            "gesellschafter",
            "hält",
            "haelt",
            "participation",
            "detient",
            "détient",
        ),
        "control": (
            "director",
            "manager",
            "managing",
            "control",
            "trustee",
            "settlor",
            "beneficiary",
            "board",
            "geschäftsführer",
            "geschaeftsfuehrer",
            "vorstand",
            "aufsichtsrat",
            "administrateur",
            "bénéficiaire",
            "beneficiaire",
        ),
        "identity": ("passport", "id", "identity", "birth", "nationality", "address", "residence"),
        "registration": (
            "register",
            "registration",
            "incorporated",
            "company",
            "gmbh",
            "ltd",
            "inc",
            "llc",
            "ag",
            "kg",
            "ohg",
            "verein",
            "anstalt",
            "s.à r.l.",
            "sa",
            "spf",
            "fondation",
        ),
    }
    score = 0
    for words in keyword_groups.values():
        if any(re.search(r"\b" + re.escape(word) + r"\b", text, re.I) for word in words):
            score += 2

    if re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*%", text):
        score += 3
    if re.search(r"\b(owns?|controls?|director(?:s)?|shareholder(?:s)?|stake|equity|capital|quota|anteil|beteiligung|gesellschafter|detient|détient)\b", text):
        score += 3
    if re.search(r"\b\d{1,3}(?:[.,]\d+)?\s*(percent|%)\b", text):
        score += 2
    if extract_ownership_row_hints(segment.text):
        score += 4
    if has_register_ownership_markers(segment.text):
        score += 4
    if re.search(r"\b(?:eur|usd|chf|gbp|€)\b", text) and re.search(r"\d[.\s,'’]\d{3}", text):
        score += 2
    if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", segment.text):
        score += 1
    if len(text) < 80:
        score -= 1
    return score


def filter_relevant_segments(segments: list[DocumentSegment]) -> list[DocumentSegment]:
    """Keep relevant segments conservatively; fall back to all segments on uncertainty."""

    relevant = [segment for segment in segments if score_segment_relevance(segment) > 0]
    if not relevant:
        log_event(logging.INFO, "Segment pre-filter kept all segments", step="segment_filter", status="fallback")
        return segments
    log_event(
        logging.INFO,
        f"Segment pre-filter kept {len(relevant)} of {len(segments)} segments",
        step="segment_filter",
        status="ok",
    )
    return relevant


def estimate_ocr_noise(segments: list[DocumentSegment]) -> float:
    text = "\n".join(segment.text for segment in segments if segment.text).strip()
    if not text:
        return 0.0

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tokens = re.findall(r"\b\S+\b", text)
    short_lines = sum(1 for line in lines if len(line) < 24)
    broken_tokens = sum(1 for token in tokens if len(token) <= 2 or re.search(r"[A-Za-z]\d|\d[A-Za-z]", token))
    symbol_bursts = len(re.findall(r"[^\w\s]{2,}", text))
    non_alnum_chars = sum(1 for char in text if not char.isalnum() and not char.isspace())

    line_ratio = short_lines / max(len(lines), 1)
    broken_ratio = broken_tokens / max(len(tokens), 1)
    symbol_ratio = symbol_bursts / max(len(lines), 1)
    noise_ratio = non_alnum_chars / max(len(text), 1)
    return min(1.0, (line_ratio * 0.35) + (broken_ratio * 0.35) + (symbol_ratio * 0.2) + (noise_ratio * 0.1))


def has_table_or_list_heaviness(segments: list[DocumentSegment]) -> bool:
    lines = [line.strip() for segment in segments for line in segment.text.splitlines() if line.strip()]
    if not lines:
        return False

    table_like = sum(1 for line in lines if line.count("|") >= 2 or re.search(r"\S+\s{3,}\S+", line))
    list_like = sum(1 for line in lines if re.match(r"^([-*•]|\d+[.)]|[a-zA-Z][.)])\s+", line))
    heading_like = sum(1 for line in lines if re.match(r"^[A-Z][A-Z0-9\s/&-]{6,}$", line))
    dense_colons = sum(1 for line in lines if line.count(":") >= 2)
    heavy_lines = table_like + list_like + heading_like + dense_colons
    return (heavy_lines / max(len(lines), 1)) >= 0.18


def estimate_document_complexity(segments: list[DocumentSegment]) -> float:
    if not segments:
        return 0.0

    lines = [normalize_whitespace(line) for segment in segments for line in segment.text.splitlines() if line.strip()]
    normalized_lines = [line.lower() for line in lines if len(line) >= 40]
    repeated_lines = len(normalized_lines) - len(set(normalized_lines))
    repeated_ratio = repeated_lines / max(len(normalized_lines), 1)
    multi_page = len({segment.page for segment in segments if segment.page is not None})
    section_breaks = sum(segment.text.count("\n\n") for segment in segments)
    complexity = (
        (1.5 if has_table_or_list_heaviness(segments) else 0.0)
        + min(2.0, section_breaks / 8.0)
        + min(1.5, repeated_ratio * 4.0)
        + min(2.0, multi_page / 3.0)
        + min(1.5, len(segments) / 6.0)
    )
    return round(complexity, 2)


def collect_processing_strategy_metrics(segments: list[DocumentSegment]) -> ProcessingStrategyMetrics:
    relevant_char_count = sum(len(segment.text) for segment in segments)
    page_count = len({segment.page for segment in segments if segment.page is not None})
    return ProcessingStrategyMetrics(
        relevant_char_count=relevant_char_count,
        page_count=page_count,
        segment_count=len(segments),
        ocr_noise_score=round(estimate_ocr_noise(segments), 3),
        complexity_score=estimate_document_complexity(segments),
    )


def choose_processing_strategy(segments: list[DocumentSegment]) -> tuple[str, ProcessingStrategyMetrics]:
    """Choose single-call versus chunked processing without involving another model."""

    metrics = collect_processing_strategy_metrics(segments)
    has_high_value_ownership = any(
        extract_ownership_row_hints(segment.text) or has_register_ownership_markers(segment.text)
        for segment in segments
    )
    table_heavy = has_table_or_list_heaviness(segments)
    chunked_reasons = [
        metrics.relevant_char_count > SINGLE_CALL_MAX_RELEVANT_CHARS,
        metrics.page_count > SINGLE_CALL_MAX_PAGES,
        metrics.segment_count > SINGLE_CALL_MAX_SEGMENTS,
        metrics.ocr_noise_score >= OCR_NOISE_THRESHOLD,
        metrics.complexity_score >= COMPLEXITY_THRESHOLD,
        table_heavy,
    ]
    # Short register excerpts with ownership-heavy blocks are usually more
    # accurate as one coherent prompt than split across chunks.
    if (
        has_high_value_ownership
        and metrics.relevant_char_count <= min(SINGLE_CALL_MAX_RELEVANT_CHARS, 5500)
        and metrics.page_count <= 3
        and metrics.ocr_noise_score < OCR_NOISE_THRESHOLD
    ):
        chunked_reasons[-1] = False
    strategy = "chunked" if any(chunked_reasons) else "single_call"
    log_event(
        logging.INFO,
        (
            f"Strategy selected={strategy} "
            f"(relevant_chars={metrics.relevant_char_count}, pages={metrics.page_count}, "
            f"segments={metrics.segment_count}, complexity={metrics.complexity_score}, "
            f"ocr_noise={metrics.ocr_noise_score})"
        ),
        step="strategy_choice",
        status="ok",
    )
    return strategy, metrics


def build_single_call_input(segments: list[DocumentSegment]) -> str:
    pages = sorted({segment.page for segment in segments if segment.page is not None})
    page_span = f"{pages[0]}-{pages[-1]}" if pages else "null"
    combined_blocks = "\n\n".join(build_segment_block(segment) for segment in segments if segment.text.strip())
    metadata_lines = [
        "Document file metadata:",
        f"- page_span: {page_span}",
        f"- segment_count: {len(segments)}",
    ]
    if OPENAI_INCLUDE_SOURCE_METADATA:
        source_files = sorted({segment.source_file for segment in segments if segment.source_file})
        metadata_lines.insert(1, f"- source_files: {', '.join(source_files) if source_files else 'null'}")
    return privacy_transform_text_for_upstream(
        "\n".join(metadata_lines) + "\n\nDocument content:\n" + combined_blocks
    )


def prepare_segments_for_llm(
    segments: list[DocumentSegment],
    *,
    document_class: str,
) -> list[DocumentSegment]:
    """Define the privacy boundary for text forwarded to the LLM.

    Data inside this function is considered "allowed for LLM" and should be a
    strict subset of the locally available document text. When minimization is
    enabled, standard register-style documents are reduced to the highest-signal
    segments only. If that leaves nothing trustworthy to send, callers should
    prefer local deterministic output over forcing a broad upstream prompt.
    """

    if not segments:
        return []

    if not PRIVACY_STRICT_MINIMIZATION:
        return segments

    structured_classes = {
        "corporate_register_excerpt",
        "shareholder_list",
        "share_capital_table",
        "partnership_register",
        "foundation_or_trust_document",
    }
    ranked = sorted(
        segments,
        key=lambda segment: (
            score_segment_relevance(segment),
            has_register_ownership_markers(segment.text),
            bool(extract_ownership_row_hints(segment.text)),
            -(segment.page or 0),
        ),
        reverse=True,
    )
    max_segments = STRICT_LLM_MAX_SEGMENTS if document_class in structured_classes else max(STRICT_LLM_MAX_SEGMENTS, 6)
    max_chars = STRICT_LLM_MAX_CHARS if document_class in structured_classes else max(STRICT_LLM_MAX_CHARS, 9000)

    selected: list[DocumentSegment] = []
    total_chars = 0
    for segment in ranked:
        segment_score = score_segment_relevance(segment)
        if document_class in structured_classes and segment_score <= 0:
            continue
        segment_chars = len(segment.text or "")
        if selected and (len(selected) >= max_segments or total_chars + segment_chars > max_chars):
            continue
        selected.append(segment)
        total_chars += segment_chars

    return selected or segments[:1]


def should_deescalate_hybrid_to_text(
    *,
    document_class: str,
    segments: list[DocumentSegment],
    visual_pages: list[VisualDocumentPage],
) -> bool:
    """Prefer text-only extraction when structured text already carries the key evidence."""

    if not segments or not visual_pages:
        return False
    if document_class not in {"corporate_register_excerpt", "shareholder_list", "share_capital_table", "partnership_register"}:
        return False
    full_text = collect_document_text(segments)
    ownership_segments = [
        segment
        for segment in segments
        if has_register_ownership_markers(segment.text) or bool(extract_ownership_row_hints(segment.text))
    ]
    return (
        len(ownership_segments) >= 1
        and len(segments) <= STRICT_LLM_MAX_SEGMENTS
        and len(full_text) <= STRICT_LLM_MAX_CHARS
    )


def single_call_payload_too_large(input_text: str) -> bool:
    return len(input_text) > min(CHUNK_CHAR_LIMIT, SINGLE_CALL_MAX_RELEVANT_CHARS + 1500)


def compute_overlap(text: str, base_overlap_chars: int) -> int:
    overlap = max(120, min(base_overlap_chars, 180))
    tail = text[-300:]
    if not tail:
        return overlap
    if extract_ownership_row_hints(tail) or len(re.findall(r"\d{1,3}(?:[.,]\d+)?\s*%", tail)) >= 2:
        return min(overlap + 100, 280)
    if not re.search(r"[.!?]\s+[A-Z(\"\[]", tail) or re.search(r"[:;]\s*$", tail):
        return min(overlap + 80, 260)
    if tail.count("|") >= 2 or re.search(r"\n[-*]\s", tail):
        return min(overlap + 60, 240)
    return overlap


def build_segment_block(segment: DocumentSegment) -> str:
    marker_parts = []
    if OPENAI_INCLUDE_SOURCE_METADATA and segment.source_file:
        marker_parts.append(f"source_file={segment.source_file}")
    marker_parts.append(f"page={segment.page}" if segment.page is not None else "page=null")
    return f"[{' '.join(marker_parts)}]\n{segment.text.strip()}"


def split_text_for_chunking(text: str) -> list[str]:
    """Split on readable boundaries while protecting ownership-heavy blocks."""

    blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not blocks:
        return [text.strip()]

    grouped: list[str] = []
    current_group: list[str] = []
    current_has_ownership = False

    for block in blocks:
        block_has_ownership = bool(extract_ownership_row_hints(block)) or len(
            re.findall(r"\d{1,3}(?:[.,]\d+)?\s*%", block)
        ) >= 2
        if current_group and not (current_has_ownership or block_has_ownership):
            grouped.append("\n\n".join(current_group).strip())
            current_group = [block]
            current_has_ownership = block_has_ownership
            continue
        if current_group and current_has_ownership and len("\n\n".join(current_group + [block])) > 2200:
            grouped.append("\n\n".join(current_group).strip())
            current_group = [block]
            current_has_ownership = block_has_ownership
            continue
        current_group.append(block)
        current_has_ownership = current_has_ownership or block_has_ownership

    if current_group:
        grouped.append("\n\n".join(current_group).strip())
    return grouped


def dedupe_chunks(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    seen: set[str] = set()
    deduped: list[DocumentChunk] = []
    for chunk in chunks:
        normalized = normalize_whitespace(chunk.text).lower()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        deduped.append(chunk)
    if len(deduped) != len(chunks):
        log_event(
            logging.INFO,
            f"Suppressed {len(chunks) - len(deduped)} duplicate chunks",
            step="chunk_dedupe",
            status="ok",
        )
    return deduped


def adaptive_chunk_segments(
    segments: list[DocumentSegment],
    *,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
) -> list[DocumentChunk]:
    """Create chunks that balance coherence, provenance, and token efficiency."""

    total_chars = sum(len(segment.text or "") for segment in segments)
    if (
        segments
        and total_chars <= int(target_chars * 1.2)
        and any(has_register_ownership_markers(segment.text) or extract_ownership_row_hints(segment.text) for segment in segments)
    ):
        chunk_text = "\n\n".join(build_segment_block(segment) for segment in segments if segment.text.strip()).strip()
        if chunk_text:
            chunk = DocumentChunk(
                source_file=segments[0].source_file,
                page=segments[0].page,
                text=chunk_text,
            )
            log_event(logging.INFO, "Created 1 ownership-preserving chunk", step="chunk_text", status="ok")
            return [chunk]

    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_len = 0
    current_source: str | None = None
    current_page: int | None = None

    def flush() -> None:
        nonlocal current_parts, current_len, current_source, current_page
        if not current_parts:
            return
        chunk_text = "\n\n".join(part for part in current_parts if part.strip()).strip()
        if not chunk_text:
            current_parts = []
            current_len = 0
            return
        chunks.append(DocumentChunk(source_file=current_source, page=current_page, text=chunk_text))
        overlap_len = compute_overlap(chunk_text, overlap_chars)
        overlap_text = chunk_text[-overlap_len:].strip() if overlap_len > 0 else ""
        current_parts = [overlap_text] if overlap_text else []
        current_len = len(overlap_text)

    for segment in segments:
        segment_blocks = split_text_for_chunking(build_segment_block(segment))
        if current_source != segment.source_file and current_parts:
            flush()
        if current_source != segment.source_file:
            current_parts = []
            current_len = 0
            current_source = segment.source_file
            current_page = segment.page

        for block in segment_blocks:
            block_len = len(block)
            if current_len and current_len + block_len > max_chars:
                flush()
                current_source = segment.source_file
                current_page = segment.page

            if block_len > max_chars:
                sentences = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", block) if piece.strip()]
                sentence_buffer: list[str] = []
                sentence_len = 0
                for sentence in sentences:
                    if sentence_buffer and sentence_len + len(sentence) + 1 > target_chars:
                        current_parts.append(" ".join(sentence_buffer))
                        current_len += sentence_len
                        flush()
                        current_source = segment.source_file
                        current_page = segment.page
                        sentence_buffer = []
                        sentence_len = 0
                    sentence_buffer.append(sentence)
                    sentence_len += len(sentence) + 1
                if sentence_buffer:
                    block = " ".join(sentence_buffer)
                    block_len = len(block)

            current_parts.append(block)
            current_len += block_len + 2
            if current_page is None:
                current_page = segment.page
            if current_len >= target_chars:
                flush()
                current_source = segment.source_file
                current_page = segment.page

    flush()
    deduped = dedupe_chunks(chunks)
    log_event(logging.INFO, f"Created {len(deduped)} chunks", step="chunk_text", status="ok")
    return deduped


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
# OpenAI integration
# ---------------------------------------------------------------------------
#
# All structured upstream calls are centralized below. This is deliberate:
# retries, rate-limit handling, privacy controls, payload guardrails, and
# response validation must stay consistent regardless of which extraction path
# triggered the call.
#
def call_openai_structured(
    *,
    instructions: str,
    input_payload: Any,
    schema_model: type[BaseModel],
    schema_name: str,
    step: str,
) -> str:
    """Perform one structured Responses API call with retry/backoff and rich diagnostics.

    The helper centralizes timeout, rate-limit, connection, and invalid-response
    handling so the extraction pipeline can consistently choose between
    retrying, tripping the circuit breaker, or returning a partial result.
    """

    upstream_service = "openai"
    ensure_upstream_ready(upstream_service, stage=step)
    payload_size = estimate_payload_size(input_payload)
    last_exc: Exception | None = None

    for attempt in range(OPENAI_MAX_RETRIES + 1):
        started = time.perf_counter()
        try:
            request_kwargs = {
                "model": OPENAI_MODEL,
                "service_tier": OPENAI_SERVICE_TIER,
                "temperature": 0,
                "timeout": max(OPENAI_TIMEOUT_SECONDS, 60),
                "instructions": instructions,
                "input": input_payload,
                "text": {"format": build_json_schema(schema_model, schema_name)},
                # Privacy-sensitive KYC documents must not be retained by the
                # upstream API as stored response artifacts.
                "store": False,
            }
            if OPENAI_ENABLE_PROMPT_CACHING:
                request_kwargs["prompt_cache_key"] = f"kyclarity:{step}:{OPENAI_MODEL}"
                request_kwargs["prompt_cache_retention"] = OPENAI_PROMPT_CACHE_RETENTION
            response = client.responses.create(
                **request_kwargs,
            )
            raw = _extract_message_content(response)
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_success(upstream_service)
            log_event(
                logging.INFO,
                f"Upstream call succeeded (model={OPENAI_MODEL}, service_tier={OPENAI_SERVICE_TIER})",
                step=step,
                status="ok",
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=200,
                attempt=attempt + 1,
            )
            return raw
        except APITimeoutError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI request timed out.",
                status_code=504,
            )
            log_event(
                logging.ERROR,
                "Upstream timeout",
                step=step,
                status="retrying" if attempt < OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=504,
                attempt=attempt + 1,
                details="OpenAI request timed out.",
                exc_info=True,
            )
            if attempt < OPENAI_MAX_RETRIES:
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=504,
                message="Upstream timeout during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="timeout",
                details="OpenAI request timed out.",
                upstream_status_code=504,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except APIConnectionError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message="OpenAI connection error.",
                status_code=503,
            )
            log_event(
                logging.ERROR,
                "Upstream connection failure",
                step=step,
                status="retrying" if attempt < OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=503,
                attempt=attempt + 1,
                details="OpenAI connection error.",
                exc_info=True,
            )
            if attempt < OPENAI_MAX_RETRIES:
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=503,
                message="Upstream connection error during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details="OpenAI connection error.",
                upstream_status_code=503,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except APIStatusError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            status_code, upstream_details = extract_upstream_error_details(exc)
            # 429 is treated separately from generic 5xx because the right
            # mitigation is "wait and retry" rather than immediately assuming
            # a hard upstream outage.
            is_rate_limited = status_code == 429
            details = (
                f"OpenAI returned status {status_code} "
                f"(model={OPENAI_MODEL}, attempt={attempt + 1}, stage={step}): {upstream_details or 'No body returned.'}"
            )
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=status_code,
            )
            log_event(
                logging.ERROR,
                f"Upstream returned status {status_code}",
                step=step,
                status="retrying" if attempt < OPENAI_MAX_RETRIES and (status_code >= 500 or is_rate_limited) else "failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=status_code,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            if attempt < OPENAI_MAX_RETRIES and (status_code >= 500 or is_rate_limited):
                time.sleep(calculate_retry_delay(attempt))
                continue
            raise UpstreamServiceError(
                status_code=429 if is_rate_limited else 502,
                message="Upstream service returned an error." if not is_rate_limited else "Upstream rate limit reached during document analysis.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="rate_limit" if is_rate_limited else ("invalid_response" if status_code < 500 else "connection"),
                details=details,
                upstream_status_code=status_code,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except OpenAIError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = "Unexpected OpenAI SDK error."
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            log_event(
                logging.ERROR,
                "Unexpected upstream error",
                step=step,
                status="failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=502,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            raise UpstreamServiceError(
                status_code=502,
                message="Unexpected upstream service error.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="connection",
                details=details,
                upstream_status_code=502,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc
        except ValueError as exc:
            last_exc = exc
            duration_ms = (time.perf_counter() - started) * 1000
            details = str(exc)
            mark_upstream_failure(
                upstream_service,
                error_type=type(exc).__name__,
                message=details,
                status_code=502,
            )
            log_event(
                logging.ERROR,
                details,
                step=step,
                status="failed",
                error_type=type(exc).__name__,
                duration_ms=duration_ms,
                upstream_service=upstream_service,
                payload_size=payload_size,
                response_status=502,
                attempt=attempt + 1,
                details=details,
                exc_info=True,
            )
            raise UpstreamServiceError(
                status_code=502,
                message="Invalid upstream response.",
                stage=step,
                upstream_service=upstream_service,
                error_kind="invalid_response",
                details=details,
                upstream_status_code=502,
                model=OPENAI_MODEL,
                retry_attempt=attempt + 1,
            ) from exc

    raise UpstreamServiceError(
        status_code=502,
        message="Unexpected upstream service error.",
        stage=step,
        upstream_service="openai",
        error_kind="connection",
        details=str(last_exc) if last_exc else "Unknown upstream failure.",
        upstream_status_code=502,
        model=OPENAI_MODEL,
        retry_attempt=OPENAI_MAX_RETRIES + 1,
    ) from last_exc


def validate_structured_payload(raw: str, schema: type[BaseModel], *, step: str) -> BaseModel:
    """Validate model output locally even after upstream JSON Schema enforcement."""

    if not raw or not raw.strip():
        raise ValueError("Upstream response was empty")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Upstream response was not a JSON object")
    return schema.model_validate(data)


async def retry_openai_call(
    *,
    instructions: str,
    input_payload: Any,
    schema: type[BaseModel],
    schema_name: str,
    step: str,
    cache_scope: str,
) -> BaseModel:
    cache_key = build_extraction_cache_key(cache_scope=cache_scope, schema_name=schema_name, input_payload=input_payload)
    cached = get_cached_extraction_result(cache_key, schema)
    if cached is not None:
        return cached
    current_input = input_payload
    last_exc: Exception | None = None

    for attempt in range(OPENAI_MAX_RETRIES + 1):
        raw = await run_in_threadpool(
            call_openai_structured,
            instructions=instructions,
            input_payload=current_input,
            schema_model=schema,
            schema_name=schema_name,
            step=step,
        )
        try:
            validated = validate_structured_payload(raw, schema, step=step)
            store_cached_extraction_result(cache_key, validated)
            return validated
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
            log_event(
                logging.WARNING,
                f"Structured validation failed on attempt {attempt + 1}: {str(exc)}",
                step=f"{step}_validate",
                status="retrying" if attempt < OPENAI_MAX_RETRIES else "failed",
                error_type=type(exc).__name__,
                upstream_service="openai",
                attempt=attempt + 1,
                details=str(exc),
            )
            if attempt >= OPENAI_MAX_RETRIES:
                break
            retry_note = (
                "Retry instruction: The previous output failed schema validation. "
                "Return only the exact required JSON object and do not omit required fields."
            )
            if isinstance(input_payload, str):
                current_input = f"{input_payload}\n\n{retry_note}"
            else:
                current_input = [
                    *input_payload,
                    {"role": "user", "content": [{"type": "input_text", "text": retry_note}]},
                ]

    raise UpstreamServiceError(
        status_code=502,
        message="Invalid upstream response.",
        stage=step,
        upstream_service="openai",
        error_kind="invalid_response",
        details=str(last_exc) if last_exc else "Structured validation failed.",
        upstream_status_code=502,
        model=OPENAI_MODEL,
        retry_attempt=OPENAI_MAX_RETRIES + 1,
    ) from last_exc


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


def normalize_relationship_endpoint_name(name: str) -> str:
    normalized = canonicalize_name(transliterate_text(name))
    return normalize_company_suffixes(normalized)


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


def resolve_shareholder_target_entity(
    entities: list[Entity],
    relationships: list[Relationship],
) -> Entity | None:
    """Choose the most plausible target company for share-capital enrichment.

    The generic entity resolver picks the "best" company overall, which works
    for single-company register excerpts but fails on ownership diagrams where
    multiple company entities are present. For ownership-percentage enrichment we
    instead want the company that existing shareholder relationships already
    point to.
    """

    # When the document subject can already be identified from target-facing
    # roles (registered office, managing director, etc.), prefer that company
    # over whichever company noisy shareholder rows currently point to.
    document_subject = resolve_target_entity(entities, relationships)
    if document_subject is not None and document_subject.entity_type == "company":
        return document_subject

    candidate_counts: dict[str, int] = {}
    for relationship in relationships:
        if relationship.relationship_type not in {"shareholder_of", "owns"}:
            continue
        if normalize_ownership_percent(relationship.ownership_percent) is not None:
            continue
        key = canonicalize_name(relationship.to_entity_name)
        if key:
            candidate_counts[key] = candidate_counts.get(key, 0) + 1

    if candidate_counts:
        entity_by_name = {canonicalize_name(entity.name): entity for entity in entities if entity.entity_type == "company"}
        ranked_targets = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
        for target_name, _count in ranked_targets:
            target_entity = entity_by_name.get(target_name)
            if target_entity is not None:
                return target_entity

    return resolve_company_entity(entities)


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
    candidate = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*[\d.,' ]+\b.*$", "", candidate, flags=re.I).strip(" ,;:-")
    if not candidate or re.match(r"^(vertritt|eingetragen|antrag|seite)\b", candidate, re.I):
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


def add_fn_ambiguity_notes(entities: list[Entity], ambiguities: list[str]) -> list[str]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for entity in entities:
        if entity.entity_type != "company":
            continue
        grouped[company_core_name(entity.name)].add(entity.registration_number or "")
    notes = list(ambiguities)
    for core_name, reg_numbers in grouped.items():
        meaningful = {value for value in reg_numbers if value}
        if len(meaningful) > 1:
            notes.append(f"Mehrere Gesellschaften mit aehnlichem Namen und unterschiedlicher FN erkannt: {core_name}")
    return sorted(set(note for note in notes if note))


def resolve_target_entity(entities: list[Entity], relationships: list[Relationship]) -> Entity | None:
    """Resolve the primary subject company/foundation described by the document.

    Register excerpts and cap-table style outputs often contain multiple company
    entities. The operational target is usually the entity that other
    relationships point to (shareholders, managing directors, registered office),
    not simply the first or "best" company extracted. Falling back to a generic
    company sort can therefore make the entire UBO walk start from the wrong
    node.
    """

    preferred_types = {"company", "foundation", "trust"}
    entity_by_name = {canonicalize_name(entity.name): entity for entity in entities if entity.entity_type in preferred_types}
    candidate_scores: defaultdict[str, int] = defaultdict(int)
    relationship_weights = {
        # The document subject is usually the entity being owned/managed/registered,
        # not an upstream shareholder that itself happens to have owners. Roles that
        # are inherently target-facing therefore get the strongest weight.
        "general_partner_of": 6,
        "limited_partner_of": 5,
        "managing_director_of": 6,
        "director_of": 6,
        "registered_at": 7,
        "owns": 2,
        "shareholder_of": 2,
        "controls": 3,
        "foundation_board_member_of": 4,
        "founder_of_foundation": 4,
        "beneficiary_of_foundation": 4,
        "supervisory_board_member_of": 4,
    }

    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        weight = relationship_weights.get(normalized.relationship_type)
        if weight is None:
            continue
        candidate_keys: list[str] = []
        if normalized.relationship_type == "registered_at":
            candidate_keys.append(canonicalize_name(normalized.from_entity_name))
        else:
            candidate_keys.append(canonicalize_name(normalized.to_entity_name))
        for candidate_key in candidate_keys:
            if not candidate_key:
                continue
            target_entity = entity_by_name.get(candidate_key)
            if target_entity is None:
                continue
            if (
                normalized.relationship_type in {"owns", "shareholder_of"}
                and normalize_relationship_endpoint_name(normalized.from_entity_name)
                == normalize_relationship_endpoint_name(normalized.to_entity_name)
            ):
                continue
            candidate_scores[candidate_key] += weight

    if candidate_scores:
        ranked_candidates = sorted(
            candidate_scores.items(),
            key=lambda item: (
                item[1],
                entity_by_name[item[0]].entity_type == "company",
                entity_by_name[item[0]].registration_number is not None,
                len(entity_by_name[item[0]].evidence_text or ""),
                confidence_rank(entity_by_name[item[0]].confidence),
            ),
            reverse=True,
        )
        return entity_by_name[ranked_candidates[0][0]]

    candidates = list(entity_by_name.values())
    if not candidates:
        return None
    candidates.sort(
        key=lambda entity: (
            entity.entity_type == "company",
            entity.registration_number is not None,
            len(entity.evidence_text or ""),
            confidence_rank(entity.confidence),
        ),
        reverse=True,
    )
    return candidates[0]


def make_ubo_item(
    *,
    person_name: str,
    percent: float | None,
    control_basis: str,
    chains: list[str],
    confidence: str,
    is_fallback_ubo: bool = False,
) -> dict[str, Any]:
    return {
        "person_name": person_name,
        "canonical_name": canonicalize_name(person_name),
        "total_effective_ownership_percent": round(percent, 4) if percent is not None else None,
        "control_basis": [control_basis],
        "chains": sorted(set(chains)),
        "is_fallback_ubo": is_fallback_ubo,
        "confidence": confidence,
    }


def build_ubo_analysis(
    entities: list[Entity],
    relationships: list[Relationship],
    share_capital: float | None,
    capital_evidence: str | None,
    ambiguities: list[str],
) -> Any:
    """Derive UBOs deterministically from the normalized relationship graph.

    Extraction only collects objective structure. Legal classification happens
    here in Python so ownership, foundation control, and fallback logic remain
    reproducible and auditable.
    """

    entity_by_name = {entity.name: entity for entity in entities}
    incoming_ownership: dict[str, list[Relationship]] = defaultdict(list)
    outgoing_role_edges: dict[str, list[Relationship]] = defaultdict(list)
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type == "owns" and normalized.ownership_percent is not None:
            incoming_ownership[normalized.to_entity_name].append(normalized)
        else:
            outgoing_role_edges[normalized.from_entity_name].append(normalized)

    target_entity = resolve_target_entity(entities, relationships)
    chains: list[dict[str, Any]] = []
    ownership_totals: defaultdict[str, float] = defaultdict(float)
    ownership_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    foundation_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    control_chain_strings: defaultdict[str, list[str]] = defaultdict(list)
    foundation_exposure: dict[str, float | None] = {}

    def walk_ownership(target_name: str, current_percent: float | None, path: list[str], visited: set[str]) -> None:
        if target_name in visited:
            return
        visited = visited | {target_name}
        for relationship in incoming_ownership.get(target_name, []):
            owner_name = relationship.from_entity_name
            owner_entity = entity_by_name.get(owner_name)
            if not owner_entity:
                continue
            effective_percent = relationship.ownership_percent if current_percent is None else round(
                (current_percent * relationship.ownership_percent) / 100, 4
            )
            next_path = [owner_name, *path]
            if owner_entity.entity_type == "person":
                basis = "direct" if len(next_path) == 2 else "indirect"
                chains.append(
                    {
                        "ubo_name": owner_name,
                        "path": next_path,
                        "effective_ownership_percent": effective_percent,
                        "basis": basis,
                    }
                )
                ownership_totals[owner_name] += effective_percent
                ownership_chain_strings[owner_name].append(" -> ".join(next_path))
            else:
                if owner_entity.entity_type in {"foundation", "trust"}:
                    existing = foundation_exposure.get(owner_name)
                    foundation_exposure[owner_name] = (
                        effective_percent
                        if existing is None
                        else max(existing, effective_percent)
                    )
                walk_ownership(owner_name, effective_percent, next_path, visited)

    if target_entity:
        walk_ownership(target_entity.name, None, [target_entity.name], set())

    ownership_ubos: list[dict[str, Any]] = []
    for person_name, total_percent in sorted(ownership_totals.items()):
        if total_percent < 25:
            continue
        basis = "direct_ownership" if all(len(chain.split(" -> ")) == 2 for chain in ownership_chain_strings[person_name]) else "indirect_ownership"
        confidence = "high" if share_capital is not None else "medium"
        ownership_ubos.append(
            make_ubo_item(
                person_name=person_name,
                percent=total_percent,
                control_basis=basis,
                chains=ownership_chain_strings[person_name],
                confidence=confidence,
            )
        )

    foundation_ubos: list[dict[str, Any]] = []
    foundation_role_types = {
        "foundation_board_member_of",
        "founder_of_foundation",
        "beneficiary_of_foundation",
        "supervisory_board_member_of",
        "controls",
    }
    relevant_foundations: set[str] = set()
    if target_entity and target_entity.entity_type == "foundation":
        relevant_foundations.add(target_entity.name)
    for foundation_name, exposure in foundation_exposure.items():
        if exposure is None or exposure >= 25:
            relevant_foundations.add(foundation_name)
    for foundation_name in relevant_foundations:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type not in foundation_role_types:
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(foundation_name):
                continue
            person = entity_by_name.get(normalized.from_entity_name)
            if not person or person.entity_type != "person":
                continue
            chain_parts = [person.name, foundation_name]
            if target_entity and foundation_name != target_entity.name:
                chain_parts.append(target_entity.name)
            chain_str = " -> ".join(chain_parts)
            foundation_chain_strings[person.name].append(chain_str)
            chains.append(
                {
                    "ubo_name": person.name,
                    "path": chain_parts,
                    "effective_ownership_percent": foundation_exposure.get(foundation_name),
                    "basis": "control_only",
                }
            )
            foundation_ubos.append(
                make_ubo_item(
                    person_name=person.name,
                    percent=None,
                    control_basis="foundation_control",
                    chains=[chain_str],
                    confidence="high",
                )
            )

    control_ubos: list[dict[str, Any]] = []
    control_role_types = {"controls", "general_partner_of"}
    for relationship in relationships:
        normalized = normalize_relationship(relationship)
        if normalized.relationship_type not in control_role_types:
            continue
        person = entity_by_name.get(normalized.from_entity_name)
        if not person or person.entity_type != "person":
            continue
        if target_entity and canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
            continue
        chain_str = f"{person.name} -> {normalized.to_entity_name}"
        control_chain_strings[person.name].append(chain_str)
        chains.append(
            {
                "ubo_name": person.name,
                "path": [person.name, normalized.to_entity_name],
                "effective_ownership_percent": None,
                "basis": "control_only",
            }
        )
        control_ubos.append(
            make_ubo_item(
                person_name=person.name,
                percent=None,
                control_basis="other_control",
                chains=[chain_str],
                confidence="medium",
            )
        )

    if target_entity:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type not in control_role_types:
                continue
            controller_entity = entity_by_name.get(normalized.from_entity_name)
            if not controller_entity or controller_entity.entity_type != "company":
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
                continue
            for owner_rel in incoming_ownership.get(controller_entity.name, []):
                owner_person = entity_by_name.get(owner_rel.from_entity_name)
                if not owner_person or owner_person.entity_type != "person":
                    continue
                if owner_rel.ownership_percent is None or owner_rel.ownership_percent < 25:
                    continue
                chain_str = f"{owner_person.name} -> {controller_entity.name} -> {target_entity.name}"
                control_chain_strings[owner_person.name].append(chain_str)
                chains.append(
                    {
                        "ubo_name": owner_person.name,
                        "path": [owner_person.name, controller_entity.name, target_entity.name],
                        "effective_ownership_percent": owner_rel.ownership_percent,
                        "basis": "control_only",
                    }
                )
                control_ubos.append(
                    make_ubo_item(
                        person_name=owner_person.name,
                        percent=None,
                        control_basis="other_control",
                        chains=[chain_str],
                        confidence="medium",
                    )
                )

    seen_ubo_keys = {canonicalize_name(item["person_name"]) for item in ownership_ubos + foundation_ubos + control_ubos}
    fallback_ubos: list[dict[str, Any]] = []
    if not seen_ubo_keys and target_entity:
        for relationship in relationships:
            normalized = normalize_relationship(relationship)
            if normalized.relationship_type != "managing_director_of":
                continue
            if canonicalize_name(normalized.to_entity_name) != canonicalize_name(target_entity.name):
                continue
            person = entity_by_name.get(normalized.from_entity_name)
            if not person or person.entity_type != "person":
                continue
            chains.append(
                {
                    "ubo_name": person.name,
                    "path": [person.name, target_entity.name],
                    "effective_ownership_percent": None,
                    "basis": "control_only",
                }
            )
            fallback_ubos.append(
                make_ubo_item(
                    person_name=person.name,
                    percent=None,
                    control_basis="senior_managing_official",
                    chains=[f"{person.name} -> {target_entity.name}"],
                    confidence="medium",
                    is_fallback_ubo=True,
                )
            )

    all_ubo_items = ownership_ubos + foundation_ubos + control_ubos + fallback_ubos
    deduped_ubo_items: dict[str, dict[str, Any]] = {}
    for item in all_ubo_items:
        key = canonicalize_name(item["person_name"])
        if key not in deduped_ubo_items:
            deduped_ubo_items[key] = item
            continue
        current = deduped_ubo_items[key]
        current["chains"] = sorted(set(current["chains"] + item["chains"]))
        if current["total_effective_ownership_percent"] is None:
            current["total_effective_ownership_percent"] = item["total_effective_ownership_percent"]
        current["is_fallback_ubo"] = current["is_fallback_ubo"] and item["is_fallback_ubo"]
        current["control_basis"] = sorted(set(current["control_basis"] + item["control_basis"]))
        if confidence_rank(item["confidence"]) > confidence_rank(current["confidence"]):
            current["confidence"] = item["confidence"]

    notes: list[str] = []
    if share_capital is None:
        notes.append("Stammkapital konnte nicht sicher erkannt werden; Prozentwerte bleiben teilweise null.")
    elif capital_evidence:
        notes.append(f"Stammkapital erkannt: {capital_evidence}")
    if foundation_ubos:
        notes.append("Foundation-related UBOs classified under WiEReG foundation control rules.")
    if fallback_ubos:
        notes.append("Senior managing official fallback applied because no ownership or control UBO could be established.")

    unresolved = add_fn_ambiguity_notes(entities, ambiguities)
    from schemas import UBOAnalysis

    return UBOAnalysis.model_validate(
        {
            "target_entity": target_entity.name if target_entity else None,
            "methodology_version": "python-ubo-engine-v2",
            "ubo_list": list(deduped_ubo_items.values()),
            "ownership_ubos": ownership_ubos,
            "foundation_ubos": foundation_ubos,
            "control_ubos": control_ubos,
            "fallback_ubos": fallback_ubos,
            "chains": chains,
            "notes": sorted(set(note for note in notes if note)),
            "unresolved_ambiguities": unresolved,
        }
    )


# ---------------------------------------------------------------------------
# Final output assembly
# ---------------------------------------------------------------------------
#
# This stage is the deterministic "truth maintainer" of the backend. Any noisy
# parser or LLM candidates must pass through here before the API response is
# considered stable enough for the frontend.
#
def post_process_final_output(
    result: FinalUBOResult,
    segments: list[DocumentSegment],
    ambiguities: list[str],
) -> FinalUBOResult:
    """Finalize raw extraction output into the stable API response model."""

    normalized_entities = ensure_address_entities(
        [normalize_person_entity(normalize_entity(entity)) for entity in result.entities]
    )
    structure_kind = target_structure_kind(normalized_entities, result.relationships, segments)
    partnership_relationships, partnership_notes = extract_partnership_role_relationships(
        segments,
        normalized_entities,
        result.relationships,
    )
    capital_result = share_capital_parser.extract_share_capital_details(segments)
    contribution_entries = share_capital_parser.extract_shareholder_contributions_details(segments)
    if structure_kind == "partnership":
        # Partnership registers often expose liability amounts rather than true
        # equity percentages. We keep the role facts, but suppress the
        # capital-company derivation path so `Haftsumme` never turns into
        # synthetic ownership percentages.
        if contribution_entries or capital_result.amount is not None:
            log_event(
                logging.INFO,
                "Suppressed ownership percentage derivation for partnership-style register excerpt",
                step="share_capital_parse",
                status="suppressed",
            )
        capital_result = share_capital_parser.ShareCapitalExtraction(
            amount=None,
            evidence_text=None,
            source_kind=None,
            decision_trace=(),
        )
        contribution_entries = []
    if structure_kind != "partnership" and (capital_result.amount is None or not contribution_entries):
        fallback_segments = build_parser_fallback_segments(result, ambiguities)
        if fallback_segments:
            if capital_result.amount is None:
                fallback_capital = share_capital_parser.extract_share_capital_details(fallback_segments)
                if fallback_capital.amount is not None:
                    capital_result = fallback_capital
                    log_event(
                        logging.INFO,
                        f"Capital recovered from extracted evidence fallback: {fallback_capital.evidence_text}",
                        step="share_capital_parse",
                        status="fallback",
                    )
            if not contribution_entries:
                contribution_entries = share_capital_parser.extract_shareholder_contributions_details(fallback_segments)
                if contribution_entries:
                    log_event(
                        logging.INFO,
                        (
                            f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                            "from extracted evidence fallback"
                        ),
                        step="shareholder_parse",
                        status="fallback",
                    )
    if structure_kind != "partnership" and not contribution_entries:
        contribution_entries = share_capital_parser.coerce_contribution_entries(
            recover_contributions_from_extracted_evidence(result, ambiguities)
        )
        if contribution_entries:
            log_event(
                logging.INFO,
                (
                    f"Recovered {len(contribution_entries)} shareholder contribution candidates "
                    "from LLM evidence fallback"
                ),
                step="shareholder_parse",
                status="fallback",
            )
    share_percentage_decisions = share_capital_parser.compute_share_percentage_decisions(capital_result.amount, contribution_entries)
    share_capital = share_capital_parser.decimal_to_float(capital_result.amount)
    capital_evidence = capital_result.evidence_text
    contributions = [share_capital_parser.contribution_to_public_dict(entry) for entry in contribution_entries]
    if share_capital is None and contributions:
        derived_capital, derived_evidence = derive_share_capital_from_contributions(contributions)
        if derived_capital is not None:
            share_capital = derived_capital
            capital_evidence = derived_evidence
            share_percentage_decisions = share_capital_parser.compute_share_percentage_decisions(share_capital, contribution_entries)
            log_event(
                logging.INFO,
                f"Capital derived from explicit shareholder contribution sum: {derived_evidence}",
                step="share_capital_parse",
                status="fallback",
            )
    if capital_result.amount is not None:
        capital_msg = "Capital recognized via sum-line fallback" if capital_result.source_kind == "fallback_sum_line" else "Capital recognized via labeled document line"
        log_event(logging.INFO, f"{capital_msg}: {capital_result.evidence_text}", step="share_capital_parse", status="ok")
    elif any(share_capital_parser.is_total_line(normalize_whitespace(line)) for segment in segments for line in segment.text.splitlines()):
        log_event(logging.INFO, "Capital fallback candidates found but no plausible amount selected", step="share_capital_parse", status="fallback")
    if contribution_entries:
        log_event(
            logging.INFO,
            f"Structured shareholder extraction produced {len(contribution_entries)} contribution candidates",
            step="shareholder_parse",
            status="ok",
        )
    if share_percentage_decisions:
        document_count = sum(1 for decision in share_percentage_decisions.values() if decision.source_kind == "document_explicit")
        computed_count = sum(1 for decision in share_percentage_decisions.values() if decision.source_kind == "computed")
        log_event(
            logging.INFO,
            f"Ownership percentage decisions resolved {document_count} document values and {computed_count} computed values",
            step="ownership_percent",
            status="ok",
        )
    if partnership_notes:
        ambiguities = [*ambiguities, *partnership_notes]
    filtered_relationships = filter_irrelevant_relationships(
        [*result.relationships, *partnership_relationships],
        normalized_entities,
    )
    capital_relationships = apply_share_capital_relationship_updates(
        filtered_relationships,
        normalized_entities,
        share_capital,
        contributions,
        structure_kind=structure_kind,
    )
    repaired_relationships, repaired_relationship_keys = repair_relationship_targets(
        normalized_entities,
        capital_relationships,
        share_capital=share_capital,
        contributions=contributions,
    )
    normalized_relationships, normalization_notes = normalize_ownership_graph(
        normalized_entities,
        repaired_relationships,
        share_capital=share_capital,
        contributions=contributions,
        repaired_relationship_keys=repaired_relationship_keys,
    )
    validated_relationships, validation_notes = validate_relationship_graph(
        normalized_entities,
        normalized_relationships,
    )
    deduped_entities = deduplicate_entities(normalized_entities)
    deduped_relationships = deduplicate_relationships(validated_relationships)
    merged_entities = merge_entities(deduped_entities)
    merged_relationships = merge_relationships(deduped_relationships)
    merged_entities.sort(
        key=lambda entity: (
            entity.entity_type,
            canonicalize_name(entity.name),
            entity.registration_number or "",
            entity.address or "",
        )
    )
    merged_relationships.sort(
        key=lambda relationship: (
            relationship.relationship_type,
            normalize_relationship_endpoint_name(relationship.to_entity_name),
            normalize_relationship_endpoint_name(relationship.from_entity_name),
            relationship.ownership_percent if relationship.ownership_percent is not None else -1.0,
        )
    )
    ubo_analysis = build_ubo_analysis(
        merged_entities,
        merged_relationships,
        share_capital,
        capital_evidence,
        [*ambiguities, *normalization_notes, *validation_notes],
    )
    ubo_notes = list(ubo_analysis.notes)
    ubo_notes.extend(normalization_notes)
    ubo_notes.extend(validation_notes)
    ubo_notes.extend(
        build_ownership_consistency_notes(
            merged_entities,
            merged_relationships,
            share_capital=share_capital,
            contributions=contributions,
        )
    )
    if sorted(set(ubo_notes)) != list(ubo_analysis.notes):
        ubo_analysis = ubo_analysis.model_copy(update={"notes": sorted(set(note for note in ubo_notes if note))})
    return FinalUBOResult(
        entities=merged_entities,
        relationships=merged_relationships,
        ubo_analysis=ubo_analysis,
    )


async def llm_process_chunk(chunk: DocumentChunk) -> ChunkExtractionResult:
    """Run one text chunk through the extraction prompt and normalize the result."""

    source_file_line = ""
    if OPENAI_INCLUDE_SOURCE_METADATA:
        source_file_line = f"- source_file: {chunk.source_file or 'null'}\n"
    user_content = (
        "Document chunk metadata:\n"
        f"{source_file_line}"
        f"- primary_page: {chunk.page if chunk.page is not None else 'null'}\n\n"
        "Document chunk:\n"
        f"{chunk.text}"
    )
    user_content = privacy_transform_text_for_upstream(user_content)
    result = await retry_openai_call(
        instructions=select_extraction_prompt(has_text=True, has_visual_pages=False),
        input_payload=user_content,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step="llm_chunk",
        cache_scope="text_chunk",
    )

    normalized_entities = [normalize_entity(entity) for entity in result.entities]
    normalized_relationships = [normalize_relationship(relationship) for relationship in result.relationships]
    return ChunkExtractionResult(
        entities=normalized_entities,
        relationships=normalized_relationships,
        ambiguities=result.ambiguities,
    )


def build_openai_input_parts(
    *,
    text_input: str | None = None,
    visual_pages: list[VisualDocumentPage] | None = None,
    max_visual_pages_in_call: int | None = None,
) -> list[dict[str, Any]] | str:
    """Build the exact user payload sent to the Responses API.

    Vision and hybrid calls include lightweight metadata blocks before each
    image so provenance can be reconstructed even when the model omits it.
    """

    visual_pages = visual_pages or []
    if not visual_pages:
        return text_input or ""

    max_visual_pages_in_call = max_visual_pages_in_call or MAX_VISUAL_PAGES_PER_CALL
    allowed_visual_pages = min(max_visual_pages_in_call, OPENAI_MAX_IMAGE_COUNT)
    total_visual_pages = len(visual_pages)
    if total_visual_pages > allowed_visual_pages:
        log_event(
            logging.INFO,
            (
                f"Truncated visual inputs from {total_visual_pages} to {allowed_visual_pages} "
                f"(max_visual_pages_per_call={max_visual_pages_in_call}, max_image_count={OPENAI_MAX_IMAGE_COUNT})"
            ),
            step="visual_pages_truncated",
            status="ok",
        )

    selected_visual_pages = visual_pages[:allowed_visual_pages]
    # Guardrails run after truncation so batching can shrink a request into a
    # safe size instead of failing it purely because more source pages exist.
    enforce_multimodal_guardrails(
        selected_visual_pages,
        max_visual_pages_in_call=max_visual_pages_in_call,
        text_input=text_input,
    )

    content_parts: list[dict[str, Any]] = []
    if text_input:
        content_parts.append({"type": "input_text", "text": privacy_transform_text_for_upstream(text_input)})
    else:
        content_parts.append(
            {
                "type": "input_text",
                "text": "Analyze the provided visual document pages directly and extract only evidence-backed facts.",
            }
        )
    for visual_page in selected_visual_pages:
        metadata_lines = ["Visual page metadata:"]
        if OPENAI_INCLUDE_SOURCE_METADATA:
            metadata_lines.append(f"- source_file: {visual_page.source_file or 'null'}")
        metadata_lines.append(f"- page: {visual_page.page if visual_page.page is not None else 'null'}")
        metadata = privacy_transform_text_for_upstream("\n".join(metadata_lines))
        content_parts.append({"type": "input_text", "text": metadata})
        content_parts.append({"type": "input_image", "image_url": visual_page.data_url})
    return [{"role": "user", "content": content_parts}]


def select_extraction_prompt(
    *,
    has_text: bool,
    has_visual_pages: bool,
) -> str:
    """Choose the narrowest prompt variant that matches the active modality."""

    if has_text and has_visual_pages:
        return HYBRID_EXTRACTION_PROMPT
    if has_visual_pages:
        return VISION_EXTRACTION_PROMPT
    return TEXT_EXTRACTION_PROMPT


def estimate_multimodal_timeout_risk(*, text_input: str | None, visual_pages_in_call: int, pipeline: str) -> str:
    text_length = len(text_input or "")
    risk_score = visual_pages_in_call * 2
    if text_length > 4000:
        risk_score += 1
    if text_length > 10000:
        risk_score += 1
    if pipeline == "hybrid":
        risk_score += 1
    if risk_score >= 8:
        return "high"
    if risk_score >= 4:
        return "medium"
    return "low"


def chunk_visual_pages(visual_pages: list[VisualDocumentPage], batch_size: int) -> list[list[VisualDocumentPage]]:
    if batch_size <= 0:
        return [visual_pages] if visual_pages else []
    return [visual_pages[index : index + batch_size] for index in range(0, len(visual_pages), batch_size)]


async def execute_structured_extraction_call(
    *,
    input_text: str | None,
    visual_pages: list[VisualDocumentPage],
    step: str,
    pipeline: str,
    strategy: str,
) -> ChunkExtractionResult:
    """Execute one multimodal extraction call with timeout-risk observability."""

    timeout_risk = estimate_multimodal_timeout_risk(
        text_input=input_text,
        visual_pages_in_call=len(visual_pages),
        pipeline=pipeline,
    )
    log_event(
        logging.INFO,
        (
            f"Preparing multimodal extraction call "
            f"(pipeline={pipeline}, strategy={strategy}, visual_pages_total={len(visual_pages)}, "
            f"visual_pages_in_call={len(visual_pages)}, timeout_seconds={OPENAI_TIMEOUT_SECONDS}, timeout_risk={timeout_risk})"
        ),
        step="multimodal_call",
        status="ok",
    )
    input_payload = build_openai_input_parts(
        text_input=input_text,
        visual_pages=visual_pages,
        max_visual_pages_in_call=max(len(visual_pages), 1),
    )
    return await retry_openai_call(
        instructions=select_extraction_prompt(
            has_text=bool(input_text and input_text.strip()),
            has_visual_pages=bool(visual_pages),
        ),
        input_payload=input_payload,
        schema=ChunkExtractionResult,
        schema_name="chunk_extraction_result",
        step=step,
        cache_scope=f"{pipeline}_{strategy}",
    )


async def process_single_document_call(
    segments: list[DocumentSegment],
    visual_pages: list[VisualDocumentPage] | None = None,
) -> ChunkExtractionResult:
    """Process one document in as few model calls as safely possible.

    This path is preferred when the evidence can stay coherent in one request,
    which is especially important for shareholder tables and short register
    excerpts where splitting often hurts ownership accuracy.
    """

    visual_pages = visual_pages or []
    input_text = build_single_call_input(segments) if segments else None
    pipeline = "hybrid" if input_text and visual_pages else ("vision" if visual_pages else "text")
    strategy = "single_call"
    if not visual_pages:
        result = await execute_structured_extraction_call(
            input_text=input_text,
            visual_pages=[],
            step="llm_single",
            pipeline=pipeline,
            strategy=strategy,
        )
    else:
        per_call_visual_limit = (
            MAX_VISUAL_PAGES_PER_CALL_VISION
            if pipeline == "vision"
            else MAX_VISUAL_PAGES_PER_CALL
        )
        # Vision documents get the strictest default because they are the most
        # timeout-prone; hybrid documents can often tolerate slightly larger
        # image batches thanks to the accompanying text context.
        batch_size = min(
            per_call_visual_limit,
            MAX_VISUAL_PAGES_HYBRID if pipeline == "hybrid" else MAX_VISUAL_PAGES_VISION,
            len(visual_pages),
        )
        while True:
            try:
                batch_results: list[ChunkExtractionResult] = []
                visual_batches = chunk_visual_pages(visual_pages, batch_size)
                for index, visual_batch in enumerate(visual_batches):
                    batch_text = input_text if index == 0 else None
                    batch_results.append(
                        await execute_structured_extraction_call(
                            input_text=batch_text,
                            visual_pages=visual_batch,
                            step="llm_single",
                            pipeline=pipeline,
                            strategy=strategy,
                        )
                    )
                result = ChunkExtractionResult(
                    entities=[entity for batch in batch_results for entity in batch.entities],
                    relationships=[relationship for batch in batch_results for relationship in batch.relationships],
                    ambiguities=[ambiguity for batch in batch_results for ambiguity in batch.ambiguities],
                )
                break
            except HTTPException as exc:
                if (
                    exc.status_code in {502, 504}
                    and batch_size > 1
                    and visual_pages
                ):
                    # Shrink the batch first so we preserve image evidence
                    # whenever the upstream can still handle a smaller payload.
                    next_batch_size = max(1, batch_size // 2)
                    log_event(
                        logging.INFO,
                        (
                            f"Reducing multimodal batch size from {batch_size} to {next_batch_size} "
                            f"(pipeline={pipeline}, strategy={strategy}, fallback_stage=batch_resize)"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    batch_size = next_batch_size
                    continue
                if exc.status_code in {502, 504} and input_text and pipeline == "hybrid":
                    # Text-only fallback is intentionally last-resort. Hybrid
                    # was chosen because some evidence is visual-only, but a
                    # partial text result is still better than a hard failure.
                    log_event(
                        logging.INFO,
                        (
                            "Hybrid multimodal extraction failed after batch reduction; "
                            "falling back to text-only extraction (fallback_stage=text_only_last_resort)"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    result = await execute_structured_extraction_call(
                        input_text=input_text,
                        visual_pages=[],
                        step="llm_single",
                        pipeline="text",
                        strategy="single_call",
                    )
                    break
                raise

    source_file = next((segment.source_file for segment in segments if segment.source_file), None) or next(
        (visual_page.source_file for visual_page in visual_pages if visual_page.source_file),
        None,
    )
    pages = {segment.page for segment in segments if segment.page is not None}
    if not pages:
        pages = {visual_page.page for visual_page in visual_pages if visual_page.page is not None}
    fallback_chunk = DocumentChunk(
        source_file=source_file,
        page=next(iter(pages)) if len(pages) == 1 else None,
        text=input_text or "",
    )
    normalized = ChunkExtractionResult(
        entities=[normalize_entity(entity) for entity in result.entities],
        relationships=[normalize_relationship(relationship) for relationship in result.relationships],
        ambiguities=result.ambiguities,
    )
    return enrich_missing_provenance(normalized, fallback_chunk)


async def process_chunked_document_call(segments: list[DocumentSegment]) -> ChunkExtractionResult:
    """Run the chunked text pipeline with bounded parallelism.

    Chunking is the fallback for large or noisy text corpora that would become
    unreliable or too large as one prompt.
    """

    chunks = adaptive_chunk_segments(
        segments,
        target_chars=min(CHUNK_TARGET_CHARS, CHUNK_MAX_CHARS),
        max_chars=min(CHUNK_MAX_CHARS, CHUNK_CHAR_LIMIT),
        overlap_chars=CHUNK_OVERLAP_CHARS,
    )
    if not chunks:
        return ChunkExtractionResult(entities=[], relationships=[], ambiguities=[])

    sem = asyncio.Semaphore(PARALLEL_LLM_CALLS)

    async def guarded_chunk_call(chunk: DocumentChunk) -> ChunkExtractionResult:
        async with sem:
            result = await llm_process_chunk(chunk)
            return enrich_missing_provenance(result, chunk)

    results = await asyncio.gather(*(guarded_chunk_call(chunk) for chunk in chunks))
    return ChunkExtractionResult(
        entities=[entity for result in results for entity in result.entities],
        relationships=[relationship for result in results for relationship in result.relationships],
        ambiguities=[ambiguity for result in results for ambiguity in result.ambiguities],
    )


def enrich_missing_provenance(result: ChunkExtractionResult, chunk: DocumentChunk) -> ChunkExtractionResult:
    """Backfill provenance omitted by the model using the source chunk metadata."""

    entities = []
    for entity in result.entities:
        payload = entity.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        entities.append(Entity.model_validate(payload))

    relationships = []
    for relationship in result.relationships:
        payload = relationship.model_dump()
        payload["source_file"] = payload.get("source_file") or chunk.source_file
        payload["page"] = payload.get("page") if payload.get("page") is not None else chunk.page
        relationships.append(Relationship.model_validate(payload))

    return ChunkExtractionResult(entities=entities, relationships=relationships, ambiguities=result.ambiguities)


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


def stable_entity_id_base(entity: Entity) -> str:
    """Build a deterministic, human-readable base identifier for response payloads."""

    entity_type = entity.entity_type
    if entity_type == "person":
        person_name = strip_person_birth_details(strip_person_titles(entity.name))
        person_slug = slugify_identifier(person_name or entity.canonical_name or entity.name)
        birth_token = (
            extract_embedded_date(entity.name)
            or extract_embedded_date(entity.canonical_name)
            or extract_embedded_date(entity.evidence_text)
        )
        return f"person_{person_slug}_{birth_token}" if birth_token else f"person_{person_slug}"
    if entity_type == "company":
        return f"company_{slugify_identifier(entity.canonical_name or entity.name)}"
    if entity_type == "address":
        return f"address_{slugify_identifier(entity.canonical_name or entity.name or entity.address)}"
    if entity_type == "government_body":
        return f"government_body_{slugify_identifier(entity.canonical_name or entity.name)}"
    if entity_type == "document":
        return f"document_{slugify_identifier(entity.canonical_name or entity.name)}"
    return f"{entity_type}_{slugify_identifier(entity.canonical_name or entity.name)}"


def stable_entity_signature(entity: Entity) -> str:
    return "|".join(
        [
            entity.entity_type or "",
            canonicalize_name(entity.canonical_name or entity.name),
            canonicalize_name(entity.registration_number or ""),
            extract_embedded_date(entity.name) or extract_embedded_date(entity.canonical_name) or "",
            canonicalize_name(entity.address or ""),
            canonicalize_name(entity.evidence_text or ""),
        ]
    )


def build_stable_entity_ids(entities: list[Entity]) -> dict[int, str]:
    """Assign deterministic response IDs without relying on extraction order.

    Extraction output can legitimately reuse legacy `entity_id` values across
    independently parsed chunks. The response layer therefore keys stable IDs by
    object identity instead of the legacy ID so two distinct entities can never
    overwrite each other during serialization.
    """

    by_base: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        by_base[stable_entity_id_base(entity)].append(entity)

    resolved: dict[int, str] = {}
    for base, bucket in by_base.items():
        if len(bucket) == 1:
            resolved[id(bucket[0])] = base
            continue
        for entity in sorted(bucket, key=stable_entity_signature):
            signature = stable_entity_signature(entity)
            suffix = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:8]
            resolved[id(entity)] = f"{base}_{suffix}"
    return resolved


def entity_resolution_aliases(entity: Entity) -> set[str]:
    aliases = {
        canonicalize_name(entity.name),
        canonicalize_name(entity.canonical_name),
        normalize_relationship_endpoint_name(entity.name),
    }
    if entity.entity_type == "person":
        stripped_name = strip_person_birth_details(strip_person_titles(entity.name))
        stripped_canonical = strip_person_birth_details(strip_person_titles(entity.canonical_name))
        aliases.add(canonicalize_name(stripped_name))
        aliases.add(canonicalize_name(stripped_canonical))
    if entity.entity_type == "company":
        aliases.add(normalize_company_suffixes(canonicalize_name(entity.name)))
        aliases.add(normalize_company_suffixes(canonicalize_name(entity.canonical_name)))
        if entity.registration_number:
            aliases.add(canonicalize_name(entity.registration_number))
    if entity.address:
        aliases.add(canonicalize_name(entity.address))
    return {alias for alias in aliases if alias}


def build_entity_alias_index(entities: list[Entity]) -> dict[str, list[Entity]]:
    alias_index: defaultdict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        for alias in entity_resolution_aliases(entity):
            alias_index[alias].append(entity)
    return dict(alias_index)


def resolve_entity_reference(
    name: str,
    *,
    alias_index: dict[str, list[Entity]],
    preferred_types: tuple[str, ...] = (),
) -> Entity | None:
    candidates: list[Entity] = []
    seen_keys: set[int] = set()
    normalized_name = canonicalize_name(name)
    stripped_name = canonicalize_name(strip_person_birth_details(strip_person_titles(name)))
    normalized_company_name = normalize_company_suffixes(normalized_name)
    reference_registration = extract_registration_number(name or "")
    lookup_keys = [
        normalized_name,
        normalize_relationship_endpoint_name(name),
        stripped_name,
        normalized_company_name,
        canonicalize_name(reference_registration or ""),
    ]
    for key in lookup_keys:
        if not key:
            continue
        for entity in alias_index.get(key, []):
            dedupe_key = id(entity)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            candidates.append(entity)
    if not candidates:
        return None

    preferred_rank = {entity_type: index for index, entity_type in enumerate(preferred_types)}
    candidates.sort(
        key=lambda entity: (
            preferred_rank.get(entity.entity_type, len(preferred_types)),
            reference_registration is None or canonicalize_name(entity.registration_number or "") != canonicalize_name(reference_registration),
            canonicalize_name(entity.name) != normalized_name,
            canonicalize_name(strip_person_birth_details(strip_person_titles(entity.name))) != stripped_name,
            normalize_company_suffixes(canonicalize_name(entity.name)) != normalized_company_name,
            -len(entity.evidence_text or ""),
            -confidence_rank(entity.confidence),
            entity.registration_number is None,
        )
    )
    return candidates[0]


def relationship_endpoint_type_preferences(relationship_type: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if relationship_type == "registered_at":
        return ("company", "foundation", "trust", "person"), ("address",)
    if relationship_type in {
        "owns",
        "shareholder_of",
        "managing_director_of",
        "director_of",
        "general_partner_of",
        "limited_partner_of",
        "controls",
    }:
        return ("person", "company", "foundation", "trust"), ("company", "foundation", "trust")
    return ("person", "company", "foundation", "trust", "government_body", "document", "address"), (
        "company",
        "foundation",
        "trust",
        "person",
        "government_body",
        "document",
        "address",
    )


def stable_relationship_id(relationship: Relationship, from_entity_id: str | None, to_entity_id: str | None) -> str:
    signature = "|".join(
        [
            relationship.relationship_type,
            from_entity_id or canonicalize_name(relationship.from_entity_name),
            to_entity_id or canonicalize_name(relationship.to_entity_name),
            f"{normalize_ownership_percent(relationship.ownership_percent) or ''}",
        ]
    )
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:10]
    return f"relationship_{relationship.relationship_type}_{digest}"


def maybe_public_field(key: str, value: Any) -> Any:
    """Hide privacy-sensitive response fields unless explicitly enabled."""

    if key == "evidence_text" and not RESPONSE_INCLUDE_EVIDENCE_TEXT:
        return None
    if key == "legacy_id" and not RESPONSE_INCLUDE_LEGACY_IDS:
        return None
    if key == "source_file" and not RESPONSE_INCLUDE_SOURCE_FILE:
        return None
    return value


def build_response_payload(result: FinalUBOResult) -> dict[str, Any]:
    """Translate internal schema objects to the stable frontend response shape."""

    stable_entity_ids = build_stable_entity_ids(result.entities)
    alias_index = build_entity_alias_index(result.entities)
    target_entity = resolve_target_entity(result.entities, result.relationships)
    if result.ubo_analysis.target_entity:
        target_entity = resolve_entity_reference(
            result.ubo_analysis.target_entity,
            alias_index=alias_index,
            preferred_types=("company", "foundation", "trust"),
        ) or target_entity

    entities_payload = [
        {
            "id": stable_entity_ids.get(id(entity), entity.entity_id),
            "type": entity.entity_type,
            "name": entity.name,
            "display_name": entity.name,
            "canonical_name": entity.canonical_name,
            "jurisdiction": entity.jurisdiction,
            "registration_number": entity.registration_number,
            "address": entity.address,
            "source_file": maybe_public_field("source_file", entity.source_file),
            "page": entity.page,
            "evidence_text": maybe_public_field("evidence_text", entity.evidence_text),
            "confidence": entity.confidence,
            "legacy_id": maybe_public_field("legacy_id", entity.entity_id),
        }
        for entity in result.entities
    ]

    relationships_payload = []
    for relationship in result.relationships:
        source_types, target_types = relationship_endpoint_type_preferences(relationship.relationship_type)
        from_entity = resolve_entity_reference(
            relationship.from_entity_name,
            alias_index=alias_index,
            preferred_types=source_types,
        )
        to_entity = resolve_entity_reference(
            relationship.to_entity_name,
            alias_index=alias_index,
            preferred_types=target_types,
        )
        from_entity_id = stable_entity_ids.get(id(from_entity)) if from_entity else None
        to_entity_id = stable_entity_ids.get(id(to_entity)) if to_entity else None
        relationships_payload.append(
            {
                "id": stable_relationship_id(relationship, from_entity_id, to_entity_id),
                "from": relationship.from_entity_name,
                "to": relationship.to_entity_name,
                "from_entity_id": from_entity_id,
                "to_entity_id": to_entity_id,
                "type": relationship.relationship_type,
                "ownership_percent": relationship.ownership_percent,
                "ownership_basis": relationship.ownership_basis,
                "source_file": maybe_public_field("source_file", relationship.source_file),
                "page": relationship.page,
                "evidence_text": maybe_public_field("evidence_text", relationship.evidence_text),
                "confidence": relationship.confidence,
                "legacy_id": maybe_public_field("legacy_id", relationship.relationship_id),
            }
        )

    ubo_analysis_payload = result.ubo_analysis.model_dump(mode="json")
    ubo_analysis_payload["target_entity_id"] = (
        stable_entity_ids.get(id(target_entity)) if target_entity is not None else None
    )

    return {
        "entities": entities_payload,
        "relationships": relationships_payload,
        "ubo_analysis": ubo_analysis_payload,
        "graph": {
            "target_entity_id": stable_entity_ids.get(id(target_entity)) if target_entity is not None else None,
        },
    }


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


async def extract_payload_from_uploads(file_payloads: list[UploadedFilePayload]) -> dict[str, Any]:
    """Run the full extraction pipeline on already materialized uploads.

    High-level execution order:
    1. Inspect each upload and create a routing plan.
    2. Run parser-first extraction when the document class is structured enough.
    3. Send only the minimum necessary text/images to the LLM if still needed.
    4. Merge all intermediate results across files.
    5. Normalize the ownership graph and UBO output deterministically.
    6. Wipe request-local sensitive buffers before returning.
    """

    if not file_payloads:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    extracted_results: list[ChunkExtractionResult] = []
    processing_errors: list[dict[str, Any]] = []
    found_extractable_segments = False
    all_segments: list[DocumentSegment] = []
    processed_visual_pages: list[VisualDocumentPage] = []
    try:
        for uploaded_file in file_payloads:
            raw = uploaded_file.raw
            filename = uploaded_file.filename
            content_type = uploaded_file.content_type
            log_event(
                logging.INFO,
                f"Processing upload (bytes={len(raw)})",
                step="upload_validate",
                status="ok",
            )
            plan = route_uploaded_file(raw, filename, content_type)
            uploaded_file.raw = b""
            if not plan.segments and not plan.visual_pages:
                continue

            found_extractable_segments = True
            all_segments.extend(plan.segments)
            processed_visual_pages.extend(plan.visual_pages)
            filtered_segments = plan.relevant_segments or plan.segments
            deterministic_result, parser_sufficient, parser_notes = build_deterministic_document_facts(plan)
            llm_segments = prepare_segments_for_llm(
                filtered_segments,
                document_class=plan.document_class,
            )
            visual_pages_for_extraction = plan.visual_pages
            if plan.pipeline == "hybrid" and should_deescalate_hybrid_to_text(
                document_class=plan.document_class,
                segments=llm_segments,
                visual_pages=plan.visual_pages,
            ):
                visual_pages_for_extraction = []
                log_event(
                    logging.INFO,
                    f"De-escalated hybrid extraction to text-only for class={plan.document_class}",
                    step="strategy_fallback",
                    status="fallback",
                )
            if plan.decision_trace:
                log_event(
                    logging.INFO,
                    (
                        f"Document class selected={plan.document_class}; "
                        f"reasons={'; '.join(plan.decision_trace[:4])}"
                    ),
                    step="document_class",
                    status="ok",
                )
            if parser_notes:
                log_event(
                    logging.INFO,
                    f"Parser extracted structured facts with {len(parser_notes)} parser notes",
                    step="parser_first",
                    status="ok" if parser_sufficient else "partial",
                )

            # Privacy boundary: when parser-first extraction is already strong
            # enough, do not escalate the same document into an upstream prompt.
            if parser_sufficient and deterministic_result is not None:
                extracted_results.append(deterministic_result)
                log_event(
                    logging.INFO,
                    f"Skipping LLM extraction because parser sufficiency passed for class={plan.document_class}",
                    step="parser_sufficiency",
                    status="ok",
                )
                continue
            if deterministic_result is not None and not llm_segments and not visual_pages_for_extraction:
                extracted_results.append(deterministic_result)
                log_event(
                    logging.INFO,
                    "Skipping LLM extraction because minimization left no safe high-signal text segments",
                    step="privacy_minimization",
                    status="fallback",
                )
                continue

            if visual_pages_for_extraction:
                try:
                    result = await process_single_document_call(llm_segments, visual_pages_for_extraction)
                except HTTPException as exc:
                    if exc.status_code == 502 and exc.detail == "Invalid upstream response." and llm_segments:
                        log_event(
                            logging.INFO,
                            f"{plan.pipeline.capitalize()} extraction failed validation; falling back to chunked text analysis",
                            step="strategy_fallback",
                            status="fallback",
                        )
                        try:
                            result = await process_chunked_document_call(llm_segments)
                        except HTTPException as fallback_exc:
                            if fallback_exc.status_code in {429, 502, 503, 504}:
                                processing_errors.append(serialize_processing_error(fallback_exc, default_stage="entity_extraction"))
                                log_event(
                                    logging.WARNING,
                                    "Chunked text fallback also failed; returning partial multimodal result",
                                    step="partial_fallback",
                                    status="fallback",
                                    upstream_service=getattr(fallback_exc, "upstream_service", "openai"),
                                    details=str(fallback_exc.detail),
                                )
                                continue
                            raise
                    elif exc.status_code in {429, 502, 503, 504}:
                        processing_errors.append(serialize_processing_error(exc, default_stage="entity_extraction"))
                        log_event(
                            logging.WARNING,
                            "Continuing with partial result after multimodal upstream failure",
                            step="partial_fallback",
                            status="fallback",
                            upstream_service=getattr(exc, "upstream_service", "openai"),
                            details=str(exc.detail),
                        )
                        continue
                    else:
                        raise
            else:
                strategy, metrics = choose_processing_strategy(llm_segments)
                single_call_input = build_single_call_input(llm_segments)
                if strategy == "single_call" and single_call_payload_too_large(single_call_input):
                    log_event(
                        logging.INFO,
                        (
                            f"Single-call input exceeded safe limit; falling back to chunked "
                            f"(relevant_chars={metrics.relevant_char_count}, segments={metrics.segment_count})"
                        ),
                        step="strategy_fallback",
                        status="fallback",
                    )
                    strategy = "chunked"

                if strategy == "single_call":
                    try:
                        result = await process_single_document_call(llm_segments)
                    except HTTPException as exc:
                        if exc.status_code == 502 and exc.detail == "Invalid upstream response.":
                            log_event(
                                logging.INFO,
                                "Single-call extraction failed validation; falling back to chunked",
                                step="strategy_fallback",
                                status="fallback",
                            )
                            try:
                                result = await process_chunked_document_call(llm_segments)
                            except HTTPException as fallback_exc:
                                if fallback_exc.status_code in {429, 502, 503, 504}:
                                    processing_errors.append(serialize_processing_error(fallback_exc, default_stage="entity_extraction"))
                                    log_event(
                                        logging.WARNING,
                                        "Chunked fallback also failed; returning partial text result",
                                        step="partial_fallback",
                                        status="fallback",
                                        upstream_service=getattr(fallback_exc, "upstream_service", "openai"),
                                        details=str(fallback_exc.detail),
                                    )
                                    continue
                                raise
                        elif exc.status_code in {429, 502, 503, 504}:
                            processing_errors.append(serialize_processing_error(exc, default_stage="entity_extraction"))
                            log_event(
                                logging.WARNING,
                                "Continuing with partial result after text extraction upstream failure",
                                step="partial_fallback",
                                status="fallback",
                                upstream_service=getattr(exc, "upstream_service", "openai"),
                                details=str(exc.detail),
                            )
                            continue
                        else:
                            raise
                else:
                    try:
                        result = await process_chunked_document_call(llm_segments)
                    except HTTPException as exc:
                        if exc.status_code in {429, 502, 503, 504}:
                            processing_errors.append(serialize_processing_error(exc, default_stage="entity_extraction"))
                            log_event(
                                logging.WARNING,
                                "Continuing with partial result after chunked upstream failure",
                                step="partial_fallback",
                                status="fallback",
                                upstream_service=getattr(exc, "upstream_service", "openai"),
                                details=str(exc.detail),
                            )
                            continue
                        raise

            if deterministic_result is not None:
                result = ChunkExtractionResult.model_validate(
                    {
                        "entities": [
                            *[entity.model_dump(mode="json") for entity in deterministic_result.entities],
                            *[entity.model_dump(mode="json") for entity in result.entities],
                        ],
                        "relationships": [
                            *[relationship.model_dump(mode="json") for relationship in deterministic_result.relationships],
                            *[relationship.model_dump(mode="json") for relationship in result.relationships],
                        ],
                        "ambiguities": [*deterministic_result.ambiguities, *result.ambiguities],
                    }
                )
            extracted_results.append(result)
    finally:
        clear_uploaded_file_payloads(file_payloads)
        clear_visual_pages(processed_visual_pages)

    if not found_extractable_segments:
        raise HTTPException(status_code=400, detail="No extractable content found in uploaded files.")
    if not extracted_results and not processing_errors:
        raise HTTPException(status_code=400, detail="No processable document content found.")

    deduped_entities = deduplicate_entities([entity for result in extracted_results for entity in result.entities]) if extracted_results else []
    deduped_relationships = deduplicate_relationships(
        [relationship for result in extracted_results for relationship in result.relationships]
    ) if extracted_results else []
    merged_entities = merge_entities(deduped_entities) if deduped_entities else []
    merged_relationships = merge_relationships(deduped_relationships) if deduped_relationships else []
    ambiguities = [ambiguity for result in extracted_results for ambiguity in result.ambiguities] if extracted_results else []

    final_output = post_process_final_output(
        FinalUBOResult.model_validate(
            {
                "entities": [entity.model_dump(mode="json") for entity in merged_entities],
                "relationships": [relationship.model_dump(mode="json") for relationship in merged_relationships],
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
                    "unresolved_ambiguities": [],
                },
            }
        ),
        all_segments,
        ambiguities,
    )
    payload = build_response_payload(final_output)
    clear_document_segments(all_segments)
    if processing_errors:
        payload["partial"] = True
        payload["processing_errors"] = processing_errors
    return payload


@app.post("/extract", dependencies=[Depends(require_api_key)])
async def extract(files: list[UploadFile] = File(...)):
    purge_expired_jobs()
    file_payloads: list[UploadedFilePayload] = []
    try:
        for uploaded_file in files:
            raw = await read_upload_bytes(uploaded_file)
            validate_upload(uploaded_file, raw)
            file_payloads.append(
                UploadedFilePayload(
                    filename=uploaded_file.filename or "",
                    content_type=(uploaded_file.content_type or "").lower(),
                    raw=raw,
                )
            )
        payload = await extract_payload_from_uploads(file_payloads)
        log_event(logging.INFO, "Extraction completed", step="response", status="ok")
        return JSONResponse(payload, headers={REQUEST_ID_HEADER: request_id_ctx.get()})
    finally:
        clear_uploaded_file_payloads(file_payloads)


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


@app.post("/jobs", dependencies=[Depends(require_api_key)])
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


@app.get("/jobs/{job_id}", dependencies=[Depends(require_api_key)])
async def get_job(job_id: str):
    purge_expired_jobs()
    job = extraction_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(serialize_job(job), headers={REQUEST_ID_HEADER: job.request_id})


@app.get("/health/upstreams", dependencies=[Depends(require_api_key)])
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


@app.post("/debug/pipeline", dependencies=[Depends(require_api_key), Depends(require_debug_access)])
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


@app.get("/")
def root():
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
