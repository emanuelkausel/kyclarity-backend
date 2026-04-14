"""Privacy boundaries and redaction helpers.

These helpers sit on every boundary where sensitive KYC payloads could escape
their intended scope: logs, upstream prompts, and request-local buffers.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from config.runtime import PRIVACY_ENABLE_PSEUDONYMIZATION, UploadedFilePayload, DocumentSegment, VisualDocumentPage, SENSITIVE_LOG_FIELD_NAMES


def clear_uploaded_file_payloads(file_payloads: list[UploadedFilePayload]) -> None:
    """Drop raw document bytes as soon as processing no longer needs them."""

    for payload in file_payloads:
        payload.raw = b""


def clear_document_segments(segments: list[DocumentSegment]) -> None:
    """Wipe request-local extracted text once downstream processing is finished."""

    for segment in segments:
        segment.text = ""


def clear_visual_pages(visual_pages: list[VisualDocumentPage]) -> None:
    """Wipe in-memory image payloads after multimodal processing finishes."""

    for visual_page in visual_pages:
        visual_page.data_url = ""


def sanitize_text_for_logs(text: Any, *, max_length: int = 240) -> str:
    """Redact common personal and secret-bearing patterns from log strings."""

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
        items = list(value.items())
        for key, nested in items[:20]:
            if str(key).lower() in SENSITIVE_LOG_FIELD_NAMES:
                sanitized[key] = "[redacted]"
            else:
                sanitized[key] = sanitize_value_for_logging(nested)
        if len(items) > 20:
            sanitized["_truncated_keys"] = len(items) - 20
        return sanitized
    if isinstance(value, list):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, tuple):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, (int, float, bool)):
        return value
    return sanitize_text_for_logs(value)


def privacy_transform_text_for_upstream(text: str) -> str:
    """Apply optional pseudonymization before sending text to an upstream model."""

    transformed = text
    if PRIVACY_ENABLE_PSEUDONYMIZATION:
        transformed = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[DATE]", transformed)
        transformed = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", transformed)
        transformed = re.sub(r"\b(?:FN|HRB|HRA|RCS|CHE|UID|VAT)\s*[:.-]?\s*[\w./-]+\b", "[REGISTRATION]", transformed, flags=re.I)
    transformed = unicodedata.normalize("NFKC", transformed)
    return transformed
