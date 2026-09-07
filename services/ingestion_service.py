"""Upload ingestion and document inspection helpers.

This module keeps file-type detection, PDF inspection, visual rendering, and
document-class routing outside the main orchestration module.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import zipfile
from collections import defaultdict
from typing import Any
from xml.etree import ElementTree as ET

import pdfplumber
import pytesseract
from fastapi import HTTPException
from pdf2image import convert_from_bytes
from PIL import Image, ImageOps

from config.jurisdictions import detect_legal_form
from config.runtime import (
    MAX_VISUAL_PAGES,
    MAX_VISUAL_PAGES_HYBRID,
    MAX_VISUAL_PAGES_VISION,
    MULTIMODAL_IMAGE_MAX_DIMENSION,
    MULTIMODAL_IMAGE_MIN_DIMENSION,
    MULTIMODAL_IMAGE_MIN_JPEG_QUALITY,
    MULTIMODAL_IMAGE_TARGET_BYTES,
    OPENAI_MAX_BASE64_BYTES,
    PDF_LOW_TEXT_PAGE_CHARS,
    PDF_MIN_TEXT_CHARS_TOTAL,
    PDF_RENDER_DPI,
    PDF_SUBSTANTIAL_TEXT_PAGE_CHARS,
    DocumentSegment,
    FileIngestionPlan,
    PdfInspectionResult,
    VisualDocumentPage,
)
from domain.logging_utils import log_event
from domain.normalization import normalize_whitespace
from parsers.corporate_sections import (
    LI_GRID_HEADER_PATTERNS,
    is_formation_document,
    parse_liechtenstein_ownerships,
)
from services.document_metadata import build_document_metadata
from services.parser_service import (
    AUSTRIAN_PERSON_REGISTRY_HISTORY_BOUNDARY,
    AUSTRIAN_PERSON_REGISTRY_START,
    AUSTRIAN_PERSON_REGISTRY_STOP,
    _austrian_person_registry_row_label,
    _company_names_are_close_ocr_variants,
    _find_liechtenstein_register_subject_row,
    extract_shareholder_contributions,
    extract_identity_visible_name_candidates_from_text,
    extract_ownership_row_hints,
    has_register_ownership_markers,
    parse_austrian_person_registry_entries,
    parse_register_address,
    parse_registered_seat,
    parse_register_role_assignments,
    parse_register_subject_entity,
)


_COMPLETE_AUSTRIAN_FN = re.compile(r"\bFN\s*\d{1,8}\s*[a-z]\b", re.I)
_MALFORMED_AUSTRIAN_FN = re.compile(r"\bFN\s*\d{7,8}\b", re.I)
_AUSTRIAN_REGISTER_MARKER = re.compile(
    r"\b(?:firmenbuch|gesch[aä]ftsf[uü]hrer(?:/in)?|gesellschafter(?:/in)?|stammeinlage)\b",
    re.I,
)
_LIECHTENSTEIN_REGISTER_MARKER = re.compile(
    r"(?:\bFL[-\s]?\d|\bliechtenstein\b|\bhandelsregister(?:auszug)?\b)",
    re.I,
)
_LIECHTENSTEIN_OWNERSHIP_MARKER = re.compile(
    r"\b(?:stammkapital|stammeinlage|gesellschafter(?:/in)?|anteil(?:e)?)\b",
    re.I,
)
_REGISTER_OCR_FALLBACK_DPI = 240
_PERSON_REGISTRY_OCR_DPI = 300
_PERSON_REGISTRY_OCR_ALTERNATE_DPI = 360
_PERSON_REGISTRY_OCR_MAX_PAGES = 2
_PERSON_REGISTRY_OCR_METHOD = "ocr_person_registry_psm6"
_PERSON_REGISTRY_OCR_ALTERNATE_METHOD = "ocr_person_registry_psm6_alt"
_STRONG_AUSTRIAN_REGISTER_MARKER = re.compile(
    r"\b(?:firmenbuch|vollzugs(?:[uü]bersicht|uebersicht))\b|"
    r"\bFN\s*\d{1,8}\s*[a-z]\b",
    re.I,
)


def _register_ocr_quality_score(text: str) -> tuple[int, int, int]:
    """Rank local OCR variants by complete identity and table structure."""

    normalized = normalize_layout_text(text)
    structural_lines = sum(
        1
        for line in normalized.splitlines()
        if _AUSTRIAN_REGISTER_MARKER.search(line)
        or re.search(
            r"\b(?:angaben\s+zur\s+verwaltung|revisionsstelle|repr[aä]sentanz|zustelladresse)\b",
            line,
            re.I,
        )
    )
    complete_identity = int(
        bool(_COMPLETE_AUSTRIAN_FN.search(normalized))
        or bool(re.search(r"\bFL[-\s]?\d{1,8}(?:\.\d{3}\.\d{3}-\d)?\b", normalized, re.I))
    )
    return complete_identity, structural_lines, len(normalized.splitlines())


def _select_structurally_complete_liechtenstein_ocr_candidate(
    candidates: list[str],
    *,
    filename: str,
    page_number: int,
    original_text: str | None = None,
) -> str | None:
    """Select a complete LI OCR ownership grid without replacing sound facts.

    OCR layout modes can preserve different columns from the same scanned
    table.  A mode is eligible only when one line contains both required
    shareholder-header meanings and the existing conservative parser resolves
    a subject plus coherent ownership facts without any table ambiguity. A
    whole candidate is preferred when it preserves the baseline subject,
    roles, location, and dates. Otherwise only that candidate's already-parsed
    ownership header and evidence rows are appended to the baseline. Rows from
    competing OCR interpretations are never combined.
    """

    baseline_segment = DocumentSegment(
        source_file=filename or None,
        page=page_number,
        text=normalize_layout_text(original_text or ""),
        extraction_method="ocr",
    )
    baseline_subject = parse_register_subject_entity([baseline_segment])
    baseline_roles = set(_register_role_signature([baseline_segment]))
    baseline_address = parse_register_address([baseline_segment])[0]
    baseline_seat = parse_registered_seat(
        [baseline_segment],
        subject_name=baseline_subject.name if baseline_subject is not None else None,
    )
    baseline_metadata = build_document_metadata(
        document_class="corporate_register_excerpt",
        segments=[baseline_segment],
        source_file=filename or None,
    )

    for candidate in candidates:
        normalized = normalize_layout_text(candidate)
        if not normalized:
            continue
        complete_header_present = any(
            {kind for kind, pattern in LI_GRID_HEADER_PATTERNS if pattern.search(line)}
            >= {"owner", "subscribed"}
            for line in normalized.splitlines()
        )
        if not complete_header_present:
            continue

        segment = DocumentSegment(
            source_file=filename or None,
            page=page_number,
            text=normalized,
            extraction_method="ocr",
        )
        ambiguities: list[str] = []
        ownerships = parse_liechtenstein_ownerships(
            [segment],
            ambiguities=ambiguities,
        )
        if ambiguities or not ownerships:
            continue
        if any(
            ownership.amount is None or ownership.ownership_percent is None
            for ownership in ownerships
        ):
            continue
        candidate_subject_row = _find_liechtenstein_register_subject_row(segment)
        if candidate_subject_row is None:
            continue
        candidate_subject = parse_register_subject_entity([segment])
        if baseline_subject is not None:
            if candidate_subject is None:
                continue
            same_registration = bool(
                baseline_subject.registration_number
                and candidate_subject.registration_number
                == baseline_subject.registration_number
            )
            names_are_close = _company_names_are_close_ocr_variants(
                baseline_subject.name,
                candidate_subject.name,
            )
            same_legal_form = bool(
                (baseline_form := detect_legal_form(baseline_subject.name))
                and (candidate_form := detect_legal_form(candidate_subject.name))
                and baseline_form.casefold() == candidate_form.casefold()
            )
            # An exact registration number is stronger identity evidence than
            # OCR-string similarity, but retain the legal-form guard so a
            # neighbouring grid company cannot become the subject.
            if not names_are_close and not (same_registration and same_legal_form):
                continue
            if baseline_subject.registration_number and not same_registration:
                continue

        complete_header = next(
            (
                line
                for line in normalized.splitlines()
                if {
                    kind
                    for kind, pattern in LI_GRID_HEADER_PATTERNS
                    if pattern.search(line)
                }
                >= {"owner", "subscribed"}
            ),
            None,
        )
        if complete_header is None:
            continue

        candidate_seat = parse_registered_seat(
            [segment],
            subject_name=baseline_subject.name if baseline_subject is not None else None,
        )
        candidate_metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[segment],
            source_file=filename or None,
        )
        baseline_dates = tuple(
            baseline_metadata.get(key)
            for key in ("issued_at", "as_of_date", "registration_date")
        )
        candidate_dates = tuple(
            candidate_metadata.get(key)
            for key in ("issued_at", "as_of_date", "registration_date")
        )
        baseline_text = normalize_layout_text(original_text or "")
        if not baseline_text:
            return normalized
        if (
            _register_subject_signature([segment])
            == _register_subject_signature([baseline_segment])
            and set(_register_role_signature([segment])) == baseline_roles
            and parse_register_address([segment])[0] == baseline_address
            and (candidate_seat or {}).get("seat") == (baseline_seat or {}).get("seat")
            and all(
                baseline_value is None or candidate_value == baseline_value
                for baseline_value, candidate_value in zip(
                    baseline_dates,
                    candidate_dates,
                    strict=True,
                )
            )
        ):
            return normalized

        # Retain the low-resolution subject, date, seat, and role evidence,
        # remove only its demonstrably incomplete capital-grid header, and add
        # the complete high-resolution header-bound ownership rows. This avoids
        # replacing unrelated facts with a different OCR interpretation.
        baseline_lines: list[str] = []
        for line in normalize_layout_text(original_text or "").splitlines():
            header_kinds = {
                kind for kind, pattern in LI_GRID_HEADER_PATTERNS if pattern.search(line)
            }
            if len(header_kinds) >= 2 and not {"owner", "subscribed"}.issubset(
                header_kinds
            ):
                continue
            baseline_lines.append(line)
        composite_text = normalize_layout_text(
            "\n".join(
                [
                    *baseline_lines,
                    complete_header,
                    *(ownership.evidence_text for ownership in ownerships),
                ]
            )
        )
        composite_segment = DocumentSegment(
            source_file=filename or None,
            page=page_number,
            text=composite_text,
            extraction_method="ocr",
        )
        composite_ambiguities: list[str] = []
        composite_ownerships = parse_liechtenstein_ownerships(
            [composite_segment],
            ambiguities=composite_ambiguities,
        )
        if (
            composite_ambiguities
            or not composite_ownerships
            or any(
                ownership.amount is None or ownership.ownership_percent is None
                for ownership in composite_ownerships
            )
        ):
            continue
        if _register_subject_signature([composite_segment]) != _register_subject_signature(
            [baseline_segment]
        ):
            continue
        if set(_register_role_signature([composite_segment])) != baseline_roles:
            continue
        if parse_register_address([composite_segment])[0] != baseline_address:
            continue
        composite_seat = parse_registered_seat(
            [composite_segment],
            subject_name=baseline_subject.name if baseline_subject is not None else None,
        )
        if (composite_seat or {}).get("seat") != (baseline_seat or {}).get("seat"):
            continue
        composite_metadata = build_document_metadata(
            document_class="corporate_register_excerpt",
            segments=[composite_segment],
            source_file=filename or None,
        )
        if any(
            baseline_metadata.get(key) is not None
            and composite_metadata.get(key) != baseline_metadata.get(key)
            for key in ("issued_at", "as_of_date", "registration_date")
        ):
            continue
        return composite_text
    return None


def detect_input_kind(filename: str, content_type: str) -> str:
    """Map an upload to the coarse ingestion family used by the routing layer."""

    ext = os.path.splitext((filename or "").lower())[1]
    content_type = (content_type or "").lower()
    if ext == ".pdf" or content_type == "application/pdf":
        return "pdf"
    if content_type.startswith("image/") or ext in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}:
        return "image"
    return "text"


def normalize_layout_text(text: str) -> str:
    """Normalize OCR text without destroying row and section boundaries.

    Tesseract returns meaningful newlines for register rows and headings.  The
    generic whitespace normalizer intentionally flattens those newlines, which
    is useful for names but unsafe for tables.  Keep one compact line per OCR
    line and collapse only repeated blank rows here.
    """

    lines = [normalize_whitespace(line) for line in (text or "").splitlines()]
    return "\n".join(line for line in lines if line)


def extract_text_with_pdfplumber(pdf_bytes: bytes) -> list[str]:
    pages_text: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
    return pages_text


def extract_text_with_ocr(
    pdf_bytes: bytes,
    filename: str,
    *,
    pages: list[int],
    dpi: int | None = None,
    lang: str = "deu+eng",
    identity_hint: bool = False,
) -> list[DocumentSegment]:
    """OCR only the low-text PDF pages that are most likely to hold scanned tables.

    The older monolithic backend implicitly benefited from OCR-derived text on
    difficult register excerpts. The split architecture drifted toward
    vision-only handling for scanned PDFs, which weakened deterministic capital
    parsing. This helper restores that safety net while keeping OCR narrow and
    page-targeted instead of broad full-document processing.
    """

    dpi = dpi or PDF_RENDER_DPI
    ocr_segments: list[DocumentSegment] = []
    for page_number in pages:
        try:
            images = convert_from_bytes(pdf_bytes, dpi=dpi, first_page=page_number, last_page=page_number)
        except Exception:
            log_event(
                logging.WARNING,
                f"OCR page render failed for PDF page {page_number}",
                step="extract_ocr",
                status="fallback",
                error_type="OCRRenderError",
                exc_info=False,
            )
            continue
        if not images:
            continue
        try:
            text = _extract_image_ocr_text(
                images[0],
                lang=lang,
                identity_hint=identity_hint,
            )

            # A common scan failure turns the Austrian check letter into a
            # seventh digit.  Re-render only that affected register page at a
            # higher local resolution; this is deterministic, provider-free,
            # and avoids multiplying OCR cost for ordinary pages.
            needs_austrian_retry = bool(
                not identity_hint
                and dpi < _REGISTER_OCR_FALLBACK_DPI
                and _MALFORMED_AUSTRIAN_FN.search(text)
                and not _COMPLETE_AUSTRIAN_FN.search(text)
                and _AUSTRIAN_REGISTER_MARKER.search(text)
            )
            needs_liechtenstein_retry = bool(
                not identity_hint
                and dpi < _REGISTER_OCR_FALLBACK_DPI
                and _LIECHTENSTEIN_REGISTER_MARKER.search(text)
                and _LIECHTENSTEIN_OWNERSHIP_MARKER.search(text)
            )
            if needs_austrian_retry or needs_liechtenstein_retry:
                try:
                    fallback_images = convert_from_bytes(
                        pdf_bytes,
                        dpi=_REGISTER_OCR_FALLBACK_DPI,
                        first_page=page_number,
                        last_page=page_number,
                    )
                    fallback_candidates = []
                    selected_candidate = None
                    if fallback_images and needs_liechtenstein_retry:
                        # Stop as soon as one whole-page interpretation satisfies
                        # all parser and preservation invariants. This bounds the
                        # common successful case to one high-resolution OCR pass.
                        for config in (None, "--psm 4", "--psm 6"):
                            kwargs = {"lang": lang}
                            if config is not None:
                                kwargs["config"] = config
                            candidate = pytesseract.image_to_string(
                                fallback_images[0].convert("RGB"),
                                **kwargs,
                            )
                            selected_candidate = (
                                _select_structurally_complete_liechtenstein_ocr_candidate(
                                    [candidate],
                                    filename=filename,
                                    page_number=page_number,
                                    original_text=text,
                                )
                            )
                            if selected_candidate is not None:
                                break
                    elif fallback_images:
                        fallback_candidates = [
                            pytesseract.image_to_string(
                                fallback_images[0].convert("RGB"),
                                lang=lang,
                            ),
                            pytesseract.image_to_string(
                                fallback_images[0].convert("RGB"),
                                lang=lang,
                                config="--psm 4",
                            ),
                        ]
                    normalized_candidates = [
                        normalize_layout_text(candidate)
                        for candidate in fallback_candidates
                        if normalize_layout_text(candidate)
                    ]
                    if needs_austrian_retry:
                        normalized_candidates = [
                            candidate
                            for candidate in normalized_candidates
                            if _COMPLETE_AUSTRIAN_FN.search(candidate)
                        ]
                    if needs_liechtenstein_retry:
                        if selected_candidate is not None:
                            text = selected_candidate
                        else:
                            # Keep the original OCR transcription.  An incomplete
                            # retry must not erase non-ownership evidence.
                            log_event(
                                logging.INFO,
                                "No structurally complete LI OCR retry candidate was selected",
                                step="extract_ocr",
                                status="fallback",
                            )
                    elif normalized_candidates:
                        text = max(normalized_candidates, key=_register_ocr_quality_score)
                except Exception:
                    # The original low-resolution OCR remains usable evidence;
                    # a best-effort local retry must never erase it.
                    log_event(
                        logging.WARNING,
                        f"High-resolution OCR retry failed for PDF page {page_number}",
                        step="extract_ocr",
                        status="fallback",
                        error_type="OCRRetryError",
                        exc_info=False,
                    )
        except Exception:
            log_event(
                logging.WARNING,
                f"OCR text extraction failed for PDF page {page_number}",
                step="extract_ocr",
                status="fallback",
                error_type="OCRExtractionError",
                exc_info=False,
            )
            continue
        normalized = normalize_layout_text(text)
        if not normalized:
            continue
        ocr_segments.append(
            DocumentSegment(
                source_file=filename or None,
                page=page_number,
                text=normalized,
            )
        )
    if ocr_segments:
        log_event(
            logging.INFO,
            f"OCR recovered text for {len(ocr_segments)} PDF pages",
            step="extract_ocr",
            status="ok",
        )
    return ocr_segments


def _copy_segment_with_text(
    segment: DocumentSegment,
    text: str,
    *,
    extraction_method: str | None = None,
) -> DocumentSegment:
    return DocumentSegment(
        source_file=segment.source_file,
        page=segment.page,
        text=text,
        source_document_id=segment.source_document_id,
        extraction_method=extraction_method or segment.extraction_method,
    )


def _bounded_austrian_person_registry_segments(
    segments: list[DocumentSegment],
) -> tuple[list[DocumentSegment], bool]:
    """Keep only one complete, current ``PERSONEN`` section from OCR text."""

    section_active = False
    found_start = False
    found_stop = False
    bounded: list[DocumentSegment] = []
    for segment in segments:
        selected_lines: list[str] = []
        for raw_line in segment.text.splitlines():
            line = normalize_whitespace(raw_line)
            if not line:
                continue
            if not section_active:
                if found_start:
                    continue
                if AUSTRIAN_PERSON_REGISTRY_START.search(line):
                    section_active = True
                    found_start = True
                    selected_lines.append(line)
                continue
            if (
                AUSTRIAN_PERSON_REGISTRY_HISTORY_BOUNDARY.match(line)
                or AUSTRIAN_PERSON_REGISTRY_STOP.match(line)
            ):
                found_stop = True
                section_active = False
                break
            selected_lines.append(line)
        if selected_lines:
            bounded.append(
                _copy_segment_with_text(
                    segment,
                    "\n".join(selected_lines),
                    extraction_method=(
                        segment.extraction_method or _PERSON_REGISTRY_OCR_METHOD
                    ),
                )
            )
    return bounded, found_start and found_stop


def _replace_austrian_person_registry_section(
    segments: list[DocumentSegment],
    replacement: list[DocumentSegment],
) -> list[DocumentSegment] | None:
    """Replace the low-resolution section while retaining all surrounding text."""

    prefix: list[DocumentSegment] = []
    suffix: list[DocumentSegment] = []
    section_active = False
    found_start = False
    found_stop = False
    for segment in segments:
        before_lines: list[str] = []
        after_lines: list[str] = []
        for raw_line in segment.text.splitlines():
            line = normalize_whitespace(raw_line)
            if not found_start:
                if line and AUSTRIAN_PERSON_REGISTRY_START.search(line):
                    found_start = True
                    section_active = True
                else:
                    before_lines.append(raw_line)
                continue
            if section_active:
                if line and (
                    AUSTRIAN_PERSON_REGISTRY_HISTORY_BOUNDARY.match(line)
                    or AUSTRIAN_PERSON_REGISTRY_STOP.match(line)
                ):
                    section_active = False
                    found_stop = True
                    after_lines.append(raw_line)
                continue
            after_lines.append(raw_line)
        if any(normalize_whitespace(line) for line in before_lines):
            prefix.append(_copy_segment_with_text(segment, "\n".join(before_lines)))
        if any(normalize_whitespace(line) for line in after_lines):
            suffix.append(_copy_segment_with_text(segment, "\n".join(after_lines)))
    if not found_start or not found_stop:
        return None
    return [*prefix, *replacement, *suffix]


def _contribution_signature(contributions: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Compare economic rows without retaining or logging their source text."""

    return [
        (
            normalize_whitespace(contribution.get("name") or "").casefold(),
            contribution.get("amount"),
            contribution.get("paid_amount"),
            contribution.get("ownership_percent"),
            contribution.get("currency"),
            contribution.get("page"),
            contribution.get("source_document_id"),
            contribution.get("source_file"),
        )
        for contribution in contributions
    ]


def _register_subject_signature(
    segments: list[DocumentSegment],
) -> tuple[Any, ...] | None:
    subject = parse_register_subject_entity(segments)
    if subject is None:
        return None
    return (
        normalize_whitespace(subject.name).casefold(),
        subject.registration_number,
        subject.jurisdiction,
        subject.page,
    )


def _register_role_signature(
    segments: list[DocumentSegment],
) -> list[tuple[Any, ...]]:
    return sorted(
        (
            normalize_whitespace(assignment.get("name") or "").casefold(),
            assignment.get("role") or "",
            assignment.get("page") if assignment.get("page") is not None else -1,
        )
        for assignment in parse_register_role_assignments(segments)
    )


def _person_registry_scope_matches(
    entry: dict[str, Any],
    contribution: dict[str, Any],
) -> bool:
    """Require one exact document scope before combining OCR observations."""

    contribution_document_id = contribution.get("source_document_id")
    entry_document_id = entry.get("source_document_id")
    if contribution_document_id or entry_document_id:
        return bool(
            contribution_document_id
            and entry_document_id
            and contribution_document_id == entry_document_id
        )
    contribution_file = contribution.get("source_file")
    entry_file = entry.get("source_file")
    return bool(
        contribution_file
        and entry_file
        and contribution_file == entry_file
    )


def _unique_unresolved_company_rows(
    contributions: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], str]]:
    """Select only unresolved company facts carrying a unique printed row key."""

    marked: list[tuple[dict[str, Any], str]] = []
    for contribution in contributions:
        if not detect_legal_form(contribution.get("name") or ""):
            continue
        row_label = _austrian_person_registry_row_label(
            contribution.get("evidence_text")
        )
        if row_label:
            marked.append((contribution, row_label))
    label_counts: dict[tuple[str | None, str | None, str], int] = defaultdict(int)
    for contribution, row_label in marked:
        label_counts[
            (
                contribution.get("source_document_id"),
                contribution.get("source_file"),
                row_label,
            )
        ] += 1
    return [
        (contribution, row_label)
        for contribution, row_label in marked
        if not contribution.get("registration_number")
        and label_counts[
            (
                contribution.get("source_document_id"),
                contribution.get("source_file"),
                row_label,
            )
        ]
        == 1
    ]


def _render_bounded_person_registry_variant(
    pdf_bytes: bytes,
    filename: str,
    source_segments: list[DocumentSegment],
    *,
    pages: list[int],
    dpi: int,
    method: str,
    lang: str,
) -> tuple[list[DocumentSegment], bool]:
    """OCR one bounded PERSONEN variant while retaining page/source metadata."""

    retry_segments: list[DocumentSegment] = []
    for page_number in pages:
        try:
            images = convert_from_bytes(
                pdf_bytes,
                dpi=dpi,
                first_page=page_number,
                last_page=page_number,
            )
            if not images:
                return [], False
            retry_text = pytesseract.image_to_string(
                images[0].convert("RGB"),
                lang=lang,
                config="--psm 6",
            )
        except Exception:
            log_event(
                logging.WARNING,
                "Bounded Austrian PERSONEN OCR retry failed",
                step="extract_ocr",
                status="fallback",
                error_type="OCRRetryError",
                exc_info=False,
            )
            return [], False
        normalized = normalize_layout_text(retry_text)
        if not normalized:
            continue
        source_document_ids = {
            segment.source_document_id
            for segment in source_segments
            if segment.page == page_number and segment.source_document_id
        }
        retry_segments.append(
            DocumentSegment(
                source_file=filename or None,
                source_document_id=(
                    next(iter(source_document_ids))
                    if len(source_document_ids) == 1
                    else None
                ),
                page=page_number,
                text=normalized,
                extraction_method=method,
            )
        )
    return _bounded_austrian_person_registry_segments(retry_segments)


def _merge_person_registry_variant_rows(
    primary_segments: list[DocumentSegment],
    alternate_segments: list[DocumentSegment],
    unresolved_rows: list[tuple[dict[str, Any], str]],
) -> tuple[list[DocumentSegment], int]:
    """Add only corroborating alternate rows; conflicting OCR stays unresolved."""

    primary_entries = parse_austrian_person_registry_entries(primary_segments)
    alternate_entries = parse_austrian_person_registry_entries(alternate_segments)
    all_entries = [*primary_entries, *alternate_entries]
    additions: list[DocumentSegment] = []
    used_registrations: set[str] = set()

    for contribution, row_label in unresolved_rows:
        source_legal_form = detect_legal_form(contribution.get("name") or "")
        if not source_legal_form:
            continue
        scoped_label_entries = [
            entry
            for entry in all_entries
            if entry.get("row_label") == row_label
            and _person_registry_scope_matches(entry, contribution)
            and (entry_legal_form := detect_legal_form(entry.get("name") or ""))
            and entry_legal_form.casefold() == source_legal_form.casefold()
        ]
        compatible_alternates = [
            entry
            for entry in alternate_entries
            if entry in scoped_label_entries
            and _company_names_are_close_ocr_variants(
                contribution.get("name") or "",
                entry.get("name") or "",
            )
        ]
        registrations = {
            entry.get("registration_number")
            for entry in scoped_label_entries
            if entry.get("registration_number")
        }
        if len(registrations) != 1 or not compatible_alternates:
            continue
        registration_number = next(iter(registrations))
        # One OCR number appearing under two printed row markers is not safe
        # evidence for either company, even when one name happens to be close.
        registration_labels = {
            entry.get("row_label")
            for entry in all_entries
            if entry.get("registration_number") == registration_number
            and _person_registry_scope_matches(entry, contribution)
        }
        if registration_labels != {row_label} or registration_number in used_registrations:
            continue
        selected = min(
            compatible_alternates,
            key=lambda entry: (
                entry.get("page") if entry.get("page") is not None else 10**9,
                len(entry.get("evidence_text") or ""),
            ),
        )
        additions.append(
            DocumentSegment(
                source_file=selected.get("source_file"),
                source_document_id=selected.get("source_document_id"),
                page=selected.get("page"),
                # Recreate the two structural OCR lines from already parsed
                # evidence. Flattened evidence text would join the row ordinal
                # onto the company name and defeat the strict name check.
                text=(
                    f"{row_label} {selected.get('name') or ''}\n"
                    f"{selected.get('registration_number') or ''}"
                ),
                extraction_method=_PERSON_REGISTRY_OCR_ALTERNATE_METHOD,
            )
        )
        used_registrations.add(registration_number)
    return [*primary_segments, *additions], len(additions)


def _validated_person_registry_replacement(
    base_segments: list[DocumentSegment],
    replacement: list[DocumentSegment],
    *,
    base_contributions: list[dict[str, Any]],
    base_subject_signature: tuple[Any, ...] | None,
    base_role_signature: list[tuple[Any, ...]],
) -> tuple[list[DocumentSegment], list[dict[str, Any]]] | None:
    """Accept identity OCR only when every non-identity fact is unchanged."""

    replaced_segments = _replace_austrian_person_registry_section(
        base_segments,
        replacement,
    )
    if replaced_segments is None:
        return None
    supplemented_contributions = extract_shareholder_contributions(replaced_segments)
    if _contribution_signature(supplemented_contributions) != _contribution_signature(
        base_contributions
    ):
        return None
    if _register_subject_signature(replaced_segments) != base_subject_signature:
        return None
    if _register_role_signature(replaced_segments) != base_role_signature:
        return None
    return replaced_segments, supplemented_contributions


def _supplement_austrian_person_registry_ocr(
    pdf_bytes: bytes,
    filename: str,
    segments: list[DocumentSegment],
    *,
    pages: list[int],
    lang: str = "deu+eng",
) -> list[DocumentSegment]:
    """Retry only an incomplete Austrian ``PERSONEN`` block with PSM 6.

    The ordinary OCR pass remains authoritative for economic rows. The retry
    replaces only a fully bounded identity section and is accepted only when
    it preserves every contribution while adding uniquely bound company FNs.
    """

    if not segments or not pages:
        return segments
    base_text = "\n".join(segment.text for segment in segments)
    if not _STRONG_AUSTRIAN_REGISTER_MARKER.search(base_text):
        return segments
    start_page = next(
        (
            segment.page
            for segment in segments
            if segment.page is not None
            and AUSTRIAN_PERSON_REGISTRY_START.search(segment.text)
        ),
        None,
    )
    if start_page is None:
        return segments

    base_contributions = extract_shareholder_contributions(segments)
    base_subject_signature = _register_subject_signature(segments)
    base_role_signature = _register_role_signature(segments)
    corporate_contributions = [
        contribution
        for contribution in base_contributions
        if detect_legal_form(contribution.get("name") or "")
    ]
    bound_before = sum(
        1
        for contribution in corporate_contributions
        if contribution.get("registration_number")
    )
    if not corporate_contributions or bound_before == len(corporate_contributions):
        return segments

    selected_pages = [
        page for page in sorted(set(pages)) if page >= start_page
    ][:_PERSON_REGISTRY_OCR_MAX_PAGES]
    if not selected_pages:
        return segments
    bounded_retry, complete_retry = _render_bounded_person_registry_variant(
        pdf_bytes,
        filename,
        segments,
        pages=selected_pages,
        dpi=_PERSON_REGISTRY_OCR_DPI,
        method=_PERSON_REGISTRY_OCR_METHOD,
        lang=lang,
    )
    if not complete_retry:
        return segments
    retry_entries = parse_austrian_person_registry_entries(bounded_retry)
    row_labels = [entry.get("row_label") for entry in retry_entries]
    registration_numbers = [
        entry.get("registration_number") for entry in retry_entries
    ]
    if (
        any(not row_label for row_label in row_labels)
        or any(not registration_number for registration_number in registration_numbers)
        or len(set(row_labels)) != len(row_labels)
        or len(set(registration_numbers)) != len(registration_numbers)
    ):
        return segments

    primary_replacement = _validated_person_registry_replacement(
        segments,
        bounded_retry,
        base_contributions=base_contributions,
        base_subject_signature=base_subject_signature,
        base_role_signature=base_role_signature,
    )
    if primary_replacement is None:
        return segments
    replaced_segments, supplemented_contributions = primary_replacement
    bound_after_primary = sum(
        1
        for contribution in supplemented_contributions
        if detect_legal_form(contribution.get("name") or "")
        and contribution.get("registration_number")
    )
    alternate_rows_added = 0
    unresolved_rows = _unique_unresolved_company_rows(supplemented_contributions)
    if unresolved_rows:
        alternate_retry, complete_alternate = _render_bounded_person_registry_variant(
            pdf_bytes,
            filename,
            segments,
            pages=selected_pages,
            dpi=_PERSON_REGISTRY_OCR_ALTERNATE_DPI,
            method=_PERSON_REGISTRY_OCR_ALTERNATE_METHOD,
            lang=lang,
        )
        if complete_alternate:
            merged_retry, alternate_rows_added = _merge_person_registry_variant_rows(
                bounded_retry,
                alternate_retry,
                unresolved_rows,
            )
            if alternate_rows_added:
                alternate_replacement = _validated_person_registry_replacement(
                    segments,
                    merged_retry,
                    base_contributions=base_contributions,
                    base_subject_signature=base_subject_signature,
                    base_role_signature=base_role_signature,
                )
                if alternate_replacement is not None:
                    candidate_segments, candidate_contributions = alternate_replacement
                    candidate_bound = sum(
                        1
                        for contribution in candidate_contributions
                        if detect_legal_form(contribution.get("name") or "")
                        and contribution.get("registration_number")
                    )
                    if candidate_bound > bound_after_primary:
                        replaced_segments = candidate_segments
                        supplemented_contributions = candidate_contributions
                        bound_after_primary = candidate_bound
                    else:
                        alternate_rows_added = 0
                else:
                    alternate_rows_added = 0

    if bound_after_primary <= bound_before:
        return segments

    log_event(
        logging.INFO,
        (
            "Accepted bounded Austrian PERSONEN OCR retry "
            f"(pages={len(selected_pages)}, variants={1 + int(alternate_rows_added > 0)}, "
            f"additional_company_ids={bound_after_primary - bound_before})"
        ),
        step="extract_ocr",
        status="ok",
    )
    return replaced_segments


def _extract_identity_anchor_text_from_image(image: Image.Image, *, lang: str) -> str:
    """Recover short visible holder-name anchors from difficult passport scans.

    OCR on passports often captures MRZ-like garbage more reliably than the
    human-readable name line. We therefore probe a small set of focused crops
    and OCR layouts and only keep short plausible visible-name candidates.
    """

    rgb = image.convert("RGB")
    width, height = rgb.size
    candidate_regions = [rgb]
    if width >= 32 and height >= 32:
        candidate_regions.append(rgb.crop((0, 0, width, max(1, int(height * 0.6)))))
        candidate_regions.append(rgb.crop((0, max(0, int(height * 0.12)), width, max(1, int(height * 0.5)))))

    candidate_names: list[str] = []
    seen: set[str] = set()
    for region in candidate_regions:
        for config in (None, "--psm 6", "--psm 11"):
            try:
                kwargs: dict[str, Any] = {"lang": lang}
                if config:
                    kwargs["config"] = config
                text = pytesseract.image_to_string(region, **kwargs)
            except Exception:
                continue
            for candidate in extract_identity_visible_name_candidates_from_text(text):
                if candidate not in seen:
                    seen.add(candidate)
                    candidate_names.append(candidate)
    if not candidate_names:
        return ""
    best = min(candidate_names, key=lambda value: (len(value.split()), len(value)))
    return normalize_whitespace(best)


def _extract_image_ocr_text(
    image: Image.Image,
    *,
    lang: str,
    identity_hint: bool = False,
) -> str:
    base_text = pytesseract.image_to_string(image.convert("RGB"), lang=lang)
    normalized = normalize_layout_text(base_text)
    if not identity_hint:
        return normalized
    anchor = _extract_identity_anchor_text_from_image(image, lang=lang)
    if anchor and anchor not in normalized:
        return normalize_layout_text(f"{anchor}\n{normalized}")
    return normalized or anchor


def _decode_visual_page_image(visual_page: VisualDocumentPage) -> Image.Image | None:
    try:
        _header, encoded = visual_page.data_url.split(",", 1)
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            return _flatten_image_to_rgb(ImageOps.exif_transpose(image))
    except Exception:
        return None


def _extract_chart_ocr_text_from_image(image: Image.Image, *, lang: str = "deu+eng") -> str:
    """Recover chart labels locally before falling back to expensive vision.

    Dense organigrams often contain plenty of readable box text, but general
    multimodal calls still time out because they must solve both OCR and graph
    reconstruction at once. This helper extracts only local OCR text from a
    small set of chart tiles so the downstream parser gets a deterministic
    evidence base first.
    """

    normalized = _flatten_image_to_rgb(image)
    candidate_regions = [normalized]
    width, height = normalized.size
    if width >= 48 and height >= 48:
        tile_width = max(1, width // 2)
        tile_height = max(1, height // 3)
        for row in range(3):
            for col in range(2):
                left = col * tile_width
                upper = row * tile_height
                right = width if col == 1 else min(width, (col + 1) * tile_width)
                lower = height if row == 2 else min(height, (row + 1) * tile_height)
                candidate_regions.append(normalized.crop((left, upper, right, lower)))

    seen_lines: set[str] = set()
    recovered_lines: list[str] = []
    for region in candidate_regions:
        for config in ("--psm 6", "--psm 11"):
            try:
                text = pytesseract.image_to_string(region, lang=lang, config=config)
            except Exception:
                continue
            for raw_line in text.splitlines():
                line = normalize_whitespace(raw_line)
                if len(line) < 3:
                    continue
                if not re.search(r"[A-Za-zÄÖÜäöü]", line):
                    continue
                if sum(char.isalpha() for char in line) < 3:
                    continue
                if line in seen_lines:
                    continue
                seen_lines.add(line)
                recovered_lines.append(line)
    return "\n".join(recovered_lines)


def extract_text_from_chart_visual_pages(
    visual_pages: list[VisualDocumentPage],
    filename: str,
    *,
    lang: str = "deu+eng",
) -> list[DocumentSegment]:
    """Derive OCR-first chart text from already prepared visual pages.

    This keeps chart hard-cases off the giant "understand the whole diagram"
    path. We only surface short local OCR text snippets per page and still keep
    all raw image data ephemeral.
    """

    recovered_by_page: defaultdict[int | None, list[str]] = defaultdict(list)
    for visual_page in visual_pages:
        image = _decode_visual_page_image(visual_page)
        if image is None:
            continue
        text = _extract_chart_ocr_text_from_image(image, lang=lang)
        normalized = normalize_whitespace(text)
        if normalized:
            recovered_by_page[visual_page.page].append(normalized)

    segments: list[DocumentSegment] = []
    for page, snippets in sorted(recovered_by_page.items(), key=lambda item: (item[0] is None, item[0] or 0)):
        merged = normalize_whitespace("\n".join(snippets))
        if not merged:
            continue
        segments.append(DocumentSegment(source_file=filename or None, page=page, text=merged))
    if segments:
        log_event(
            logging.INFO,
            f"Recovered chart OCR text for {len(segments)} visual pages",
            step="extract_chart_ocr",
            status="ok",
        )
    return segments


def extract_text_from_identity_image(raw: bytes, filename: str, *, lang: str = "deu+eng") -> list[DocumentSegment]:
    """Add a narrow OCR segment for image-based identity documents.

    Image uploads normally stay vision-first, but passports and IDs benefit
    from one short OCR segment so parser-first name/document recovery has a
    chance before a noisier multimodal holder name takes over.
    """

    try:
        with Image.open(io.BytesIO(raw)) as image:
            normalized = _extract_image_ocr_text(image, lang=lang, identity_hint=True)
    except Exception:
        log_event(
            logging.WARNING,
            "Identity image OCR anchor extraction failed",
            step="extract_image",
            status="fallback",
            error_type="ImageExtractionError",
            exc_info=False,
        )
        return []
    if not normalized:
        return []
    return [DocumentSegment(source_file=filename or None, page=1, text=normalized)]


def merge_pdf_text_segments(
    machine_segments: list[DocumentSegment],
    ocr_segments: list[DocumentSegment],
) -> list[DocumentSegment]:
    """Combine machine text and OCR text conservatively on a per-page basis.

    OCR should enrich sparse scanned pages, not overwrite good machine text.
    We therefore only append OCR text when it materially adds information for a
    page or when no machine-readable text existed at all.
    """

    merged_by_page: dict[int | None, DocumentSegment] = {
        segment.page: segment
        for segment in machine_segments
    }
    for ocr_segment in ocr_segments:
        current = merged_by_page.get(ocr_segment.page)
        if current is None:
            merged_by_page[ocr_segment.page] = ocr_segment
            continue
        current_text = normalize_layout_text(current.text)
        ocr_text = normalize_layout_text(ocr_segment.text)
        if not ocr_text:
            continue
        if not current_text:
            merged_by_page[ocr_segment.page] = ocr_segment
            continue
        if ocr_text in current_text:
            continue
        ocr_has_ownership_signal = has_register_ownership_markers(ocr_text) or bool(extract_ownership_row_hints(ocr_text))
        current_has_ownership_signal = has_register_ownership_markers(current_text) or bool(
            extract_ownership_row_hints(current_text)
        )
        if (
            current_text in ocr_text
            or len(ocr_text) > len(current_text) * 1.25
            or (ocr_has_ownership_signal and not current_has_ownership_signal)
        ):
            merged_by_page[ocr_segment.page] = DocumentSegment(
                source_file=current.source_file,
                page=current.page,
                text=normalize_layout_text(f"{current_text}\n{ocr_text}"),
            )
    return sorted(
        merged_by_page.values(),
        key=lambda segment: (segment.page is None, segment.page or 0),
    )


def extract_text_from_generic_bytes(raw: bytes, filename: str, content_type: str) -> str:
    ext = os.path.splitext((filename or "").lower())[1]
    content_type = (content_type or "").lower()

    if ext in {".txt", ".csv", ".json", ".md"} or content_type.startswith("text/"):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="ignore")

    if ext == ".docx" or content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        try:
            from docx import Document

            document = Document(io.BytesIO(raw))
            paragraphs = [normalize_whitespace(paragraph.text) for paragraph in document.paragraphs if normalize_whitespace(paragraph.text)]
            if paragraphs:
                return "\n".join(paragraphs)
        except Exception:
            log_event(
                logging.WARNING,
                "DOCX library extraction failed; attempting XML fallback",
                step="extract_docx",
                status="fallback",
                error_type="DocumentExtractionError",
                exc_info=False,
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
                    exc_info=False,
                )

    if ext == ".pptx" or content_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        try:
            from pptx import Presentation

            presentation = Presentation(io.BytesIO(raw))
            texts: list[str] = []
            for slide in presentation.slides:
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
                exc_info=False,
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
                exc_info=False,
            )

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="ignore")


def extract_text_from_text_file(raw: bytes, filename: str, content_type: str) -> list[DocumentSegment]:
    """Wrap plain-text extraction in the same segment structure used for PDFs."""

    text = extract_text_from_generic_bytes(raw, filename, content_type).strip()
    if not text:
        return []
    # A text upload is one logical page.  Recording that page keeps provenance
    # complete for deterministic fixtures and text exports without inventing a
    # physical PDF page boundary.
    return [DocumentSegment(source_file=filename or None, page=1, text=text)]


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
    """Serialize document images conservatively so multimodal requests stay under guardrails."""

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
            exc_info=False,
        )
        raise HTTPException(status_code=400, detail="Uploaded image is invalid or corrupted.") from exc
    return VisualDocumentPage(source_file=filename or None, page=1, mime_type=mime_type, data_url=data_url)


def build_visual_page_tiles(
    visual_page: VisualDocumentPage,
    *,
    rows: int = 2,
    cols: int = 2,
    overlap_ratio: float = 0.08,
) -> list[VisualDocumentPage]:
    """Split dense chart pages into overlapping tiles for safer vision calls.

    Large organigrams routinely time out or return noisy partial answers when
    sent as one giant page. Tiling keeps each multimodal call narrower while
    still covering the whole diagram with a small amount of overlap so labels
    near borders are not lost.
    """

    if rows <= 1 and cols <= 1:
        return [visual_page]
    try:
        header, encoded = visual_page.data_url.split(",", 1)
        mime_type = header.split(":", 1)[1].split(";", 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            normalized = _flatten_image_to_rgb(ImageOps.exif_transpose(image))
            width, height = normalized.size
            if width < 32 or height < 32:
                return [visual_page]

            tile_width = max(1, width // cols)
            tile_height = max(1, height // rows)
            overlap_x = int(tile_width * overlap_ratio)
            overlap_y = int(tile_height * overlap_ratio)
            tiled_pages: list[VisualDocumentPage] = []

            for row in range(rows):
                for col in range(cols):
                    left = max(0, col * tile_width - overlap_x)
                    upper = max(0, row * tile_height - overlap_y)
                    right = width if col == cols - 1 else min(width, (col + 1) * tile_width + overlap_x)
                    lower = height if row == rows - 1 else min(height, (row + 1) * tile_height + overlap_y)
                    cropped = normalized.crop((left, upper, right, lower))
                    cropped_mime_type, cropped_data_url = image_to_multimodal_data_url(cropped)
                    tiled_pages.append(
                        VisualDocumentPage(
                            source_file=visual_page.source_file,
                            page=visual_page.page,
                            mime_type=cropped_mime_type or mime_type,
                            data_url=cropped_data_url,
                        )
                    )
            return tiled_pages or [visual_page]
    except Exception:
        # Failing closed to the original page keeps extraction functional even
        # when a local tiling step cannot decode one image payload.
        return [visual_page]


def build_visual_page_region_crop(
    visual_page: VisualDocumentPage,
    *,
    line_start: int,
    line_end: int,
    total_lines: int,
    horizontal_padding_ratio: float = 0.04,
    vertical_padding_ratio: float = 0.05,
) -> VisualDocumentPage | None:
    """Approximate a chart region crop from OCR line positions.

    The chart builder only keeps short-lived line-index metadata, not full OCR
    layouts. We therefore map the unresolved snippet back onto a conservative
    vertical band of the already-rendered page image. This keeps the fallback
    visual payload small without pretending we have exact bounding boxes.
    """

    if total_lines <= 0:
        return None
    try:
        header, encoded = visual_page.data_url.split(",", 1)
        mime_type = header.split(":", 1)[1].split(";", 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            normalized = _flatten_image_to_rgb(ImageOps.exif_transpose(image))
            width, height = normalized.size
            if width < 32 or height < 32:
                return visual_page

            start_ratio = max(0.0, min(1.0, line_start / max(total_lines, 1)))
            end_ratio = max(start_ratio, min(1.0, (line_end + 1) / max(total_lines, 1)))
            left = max(0, int(width * horizontal_padding_ratio))
            right = min(width, int(width * (1.0 - horizontal_padding_ratio)))
            upper = max(0, int(height * max(0.0, start_ratio - vertical_padding_ratio)))
            lower = min(height, int(height * min(1.0, end_ratio + vertical_padding_ratio)))
            if lower - upper < max(40, height // 8):
                center = (upper + lower) // 2
                half_band = max(20, height // 10)
                upper = max(0, center - half_band)
                lower = min(height, center + half_band)
            cropped = normalized.crop((left, upper, right, lower))
            cropped_mime_type, cropped_data_url = image_to_multimodal_data_url(cropped)
            return VisualDocumentPage(
                source_file=visual_page.source_file,
                page=visual_page.page,
                mime_type=cropped_mime_type or mime_type,
                data_url=cropped_data_url,
            )
    except Exception:
        return None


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
    dpi: int | None = None,
    max_pages: int | None = None,
) -> list[VisualDocumentPage]:
    """Render selected PDF pages to images while enforcing hard safety limits."""

    dpi = dpi or PDF_RENDER_DPI
    max_pages = max_pages or MAX_VISUAL_PAGES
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
                exc_info=False,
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
    substantial_text_pages = [
        index + 1 for index, length in enumerate(page_lengths) if length >= PDF_SUBSTANTIAL_TEXT_PAGE_CHARS
    ]
    low_ratio = len(low_text_pages) / max(page_count, 1)
    substantial_ratio = len(substantial_text_pages) / max(page_count, 1)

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


def collect_document_subject_scope(segments: list[DocumentSegment], *, max_chars: int = 1800) -> str:
    """Return the document header scope used for current-subject classification.

    Historical transformations later in a register excerpt may mention entities
    with a different legal form.  Classification must follow the current
    document subject, so only the first physical page/header participates in
    legal-form routing.  The complete text remains available to fact parsers.
    """

    populated = [segment for segment in segments if segment.text and segment.text.strip()]
    if not populated:
        return ""
    first_page = next((segment.page for segment in populated if segment.page is not None), None)
    header_segments = [segment for segment in populated if first_page is None or segment.page == first_page]
    return "\n".join(segment.text for segment in header_segments)[:max_chars]


CURRENT_SUBJECT_PARTNERSHIP_PATTERN = re.compile(
    r"\b(?:gmbh\s*&\s*co\s*kg|kommanditgesellschaft|offene\s+gesellschaft|"
    r"offene\s+handelsgesellschaft|kg|og|ohg|limited\s+partnership)\b",
    re.I,
)
REGISTER_LEGAL_FORM_VALUE_STOP_PATTERN = re.compile(
    r"^(?:firma|sitz(?:\s+in)?|gesch[aä]ftsanschrift|gesch[aä]ftszweig|kapital|"
    r"gesellschafter|gesch[aä]ftsf[üu]hrer|vertretungsbefugnis|stichtag)\b",
    re.I,
)


def _explicit_subject_legal_form(subject_scope: str) -> str | None:
    """Read only the value directly bounded by the current RECHTSFORM field."""

    lines = [normalize_whitespace(line) for line in subject_scope.splitlines() if normalize_whitespace(line)]
    for index, line in enumerate(lines):
        stripped = re.sub(r"^\d{1,2}\s+", "", line)
        match = re.match(r"^rechtsform(?:\s*[:|]\s*)?(?P<tail>.*)$", stripped, re.I)
        if not match:
            continue
        tail = normalize_whitespace(match.group("tail"))
        if tail:
            return tail
        if index + 1 < len(lines):
            value = re.sub(r"^(?:\d{1,2}\s+|[A-Z]\s+)", "", lines[index + 1])
            if value and not REGISTER_LEGAL_FORM_VALUE_STOP_PATTERN.match(value):
                return normalize_whitespace(value)

    flattened = normalize_whitespace(subject_scope)
    match = re.search(
        r"\brechtsform\b\s*(?P<form>.{1,100}?)(?=\b(?:firma|sitz|gesch[aä]ftsanschrift|"
        r"gesch[aä]ftszweig|kapital|gesellschafter|gesch[aä]ftsf[üu]hrer|vertretungsbefugnis|stichtag)\b|$)",
        flattened,
        re.I,
    )
    return normalize_whitespace(match.group("form")) if match else None


def _current_subject_is_partnership(segments: list[DocumentSegment], subject_scope: str) -> bool:
    """Classify partnership form from the subject identity or its legal-form field."""

    subject = parse_register_subject_entity(segments)
    if subject is not None and CURRENT_SUBJECT_PARTNERSHIP_PATTERN.search(subject.name):
        return True
    legal_form = _explicit_subject_legal_form(subject_scope)
    return bool(legal_form and CURRENT_SUBJECT_PARTNERSHIP_PATTERN.search(legal_form))


def classify_document_structure(
    *,
    filename: str,
    pipeline: str,
    segments: list[DocumentSegment],
    visual_pages: list[VisualDocumentPage],
) -> tuple[str, list[str]]:
    """Classify the document into a deterministic extraction class."""

    full_text = collect_document_text(segments)
    normalized = normalize_whitespace(full_text).lower()
    normalized_filename = normalize_whitespace(filename).lower()
    reasons: list[str] = []
    register_markers = sum(
        1
        for pattern in (
            r"\bfirma\b",
            r"\brechtsform\b",
            r"\brechtsnatur\b",
            r"\bgesch[aä]ftsanschrift\b",
            r"\bsitz\b",
            r"\bstammkapital\b",
            r"\b(registration|firmenbuch|handelsregister)\b",
        )
        if re.search(pattern, normalized)
    )
    corporate_register_context = (
        register_markers >= 2
        or bool(
            re.search(
                r"\b(gmbh|gesmbh|ag|limited liability company|gesellschaft mit beschr[aä]nkter haftung|"
                r"stammkapital|gesellschafter|handelsregister-auszug|handelsregister auszug)\b",
                normalized,
            )
            and re.search(r"\b(handelsregister|firmenbuch|rechtsnatur|stammkapital|gesellschafter)\b", normalized)
        )
    )

    if re.search(r"\b(organigramm|organigram|structure chart|ownership chart|ownership structure|group structure|ubo)\b", normalized_filename):
        reasons.append("organigram terminology detected in filename")
        return "organigram_or_structure_chart", reasons

    if re.search(
        r"\b(reisepass|passport|pass[-\s]?nr|identity card|personalausweis|personal[a-z]*ausweis)\b",
        normalized_filename,
    ) and not corporate_register_context:
        reasons.append("identity document terminology detected in filename")
        return "identity_document", reasons

    if not normalized and visual_pages:
        reasons.append("no reliable text extracted; multimodal interpretation remains necessary")
        return "generic_unstructured_document", reasons

    identity_markers_present = bool(
        re.search(
            r"\b(pass[-\s]?nr|passport\s+no|reisepass|passport|identity card|personalausweis|personal[a-z]*ausweis)\b",
            normalized,
        )
        or re.search(r"\b[pif]<[a-z]{3}[a-z<]{10,}", normalized)
    )
    if identity_markers_present and not corporate_register_context:
        reasons.append("identity document markers or MRZ detected")
        return "identity_document", reasons

    if re.search(r"\b(organigramm|organigram|structure chart|ownership chart|legend|diagramm|ubo)\b", normalized):
        reasons.append("organigram or legend terminology detected")
        return "organigram_or_structure_chart", reasons

    if is_formation_document(segments, filename=filename, classification=True):
        # Formation instruments can contain register, shareholder and capital
        # terms, but they describe the incorporation state rather than a
        # current register excerpt.  Resolve that semantic class first while
        # leaving the operational corporate routing unchanged downstream.
        reasons.append("formation-deed terminology detected")
        return "formation_deed", reasons

    if _current_subject_is_partnership(segments, collect_document_subject_scope(segments)):
        reasons.append("partnership legal form detected for the current subject")
        return "partnership_register", reasons

    if corporate_register_context:
        # An official register excerpt does not become a shareholder list or
        # capital table merely because those sections occur inside it.  The
        # document-level class must describe the source as a whole so date and
        # freshness metadata remain truthful.
        reasons.append("commercial register headings detected")
        return "corporate_register_excerpt", reasons

    contribution_markers = has_register_ownership_markers(full_text) or bool(
        re.search(r"\b(stammeinlage|hierauf geleistet|kapitalanteil|share capital|capital contribution)\b", normalized)
    )
    contribution_lines = len(extract_ownership_row_hints(full_text))
    if contribution_markers and contribution_lines >= 2:
        reasons.append("shareholder contribution markers and repeated ownership rows detected")
        return "share_capital_table", reasons

    if re.search(r"\b(shareholder list|gesellschafterliste|gesellschafter/in|shareholder|owner list)\b", normalized):
        reasons.append("shareholder list markers detected")
        return "shareholder_list", reasons

    if re.search(r"\b(privatstiftung|stiftung|foundation|trust|treuhand|beneficiary|settlor|trustee)\b", normalized):
        reasons.append("foundation/trust terminology detected")
        return "foundation_or_trust_document", reasons

    reasons.append(f"no strong structured-class heuristic matched for pipeline={pipeline}")
    return "generic_unstructured_document", reasons


def route_uploaded_file(raw: bytes, filename: str, content_type: str) -> FileIngestionPlan:
    """Normalize one upload into a routing plan for the downstream pipeline."""

    from services.routing_service import filter_relevant_segments

    input_kind = detect_input_kind(filename, content_type)
    if input_kind == "image":
        visual_page = build_visual_page_from_image(raw, filename)
        document_class, decision_trace = classify_document_structure(
            filename=filename,
            pipeline="vision",
            segments=[],
            visual_pages=[visual_page],
        )
        if document_class == "identity_document":
            ocr_segments = extract_text_from_identity_image(raw, filename)
        elif document_class == "organigram_or_structure_chart":
            ocr_segments = extract_text_from_chart_visual_pages([visual_page], filename)
        else:
            ocr_segments = []
        log_event(logging.INFO, "Pipeline selected=vision for uploaded image", step="ingestion_route", status="ok")
        return FileIngestionPlan(
            pipeline="vision",
            segments=ocr_segments,
            visual_pages=[visual_page],
            relevant_segments=ocr_segments,
            strategy_hint="single_call",
            document_class=document_class,
            decision_trace=decision_trace,
        )

    if input_kind == "pdf":
        inspection = inspect_pdf_character(raw, filename)
        ocr_candidate_pages = inspection.low_text_pages[:MAX_VISUAL_PAGES]
        identity_filename_hint = bool(
            re.search(
                r"\b(reisepass|passport|pass[-\s]?nr|identity card|personalausweis|personal[a-z]*ausweis)\b",
                normalize_whitespace(filename).lower(),
            )
        )
        ocr_segments = (
            extract_text_with_ocr(
                raw,
                filename,
                pages=ocr_candidate_pages,
                identity_hint=identity_filename_hint,
            )
            if inspection.pipeline != "text" and ocr_candidate_pages
            else []
        )
        combined_segments = merge_pdf_text_segments(inspection.text_segments, ocr_segments)
        if inspection.pipeline != "text" and ocr_candidate_pages:
            combined_segments = _supplement_austrian_person_registry_ocr(
                raw,
                filename,
                combined_segments,
                pages=ocr_candidate_pages,
            )
        relevant_segments = filter_relevant_segments(combined_segments) if combined_segments else []
        chart_visual_hint = bool(
            re.search(r"\b(organigramm|organigram|structure chart|ownership chart|legend|diagramm|ubo)\b", normalize_whitespace(filename), re.I)
            or any(
                re.search(r"\b(organigramm|organigram|structure chart|ownership chart|legend|diagramm|ubo)\b", segment.text, re.I)
                for segment in combined_segments
                if segment.text
            )
        )
        pipeline_visual_limit = (
            MAX_VISUAL_PAGES_VISION
            if inspection.pipeline == "vision" or chart_visual_hint
            else MAX_VISUAL_PAGES_HYBRID
        )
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
            segments=combined_segments,
            visual_pages=visual_pages,
        )
        if document_class == "organigram_or_structure_chart" and visual_pages:
            chart_ocr_segments = extract_text_from_chart_visual_pages(visual_pages, filename)
            combined_segments = merge_pdf_text_segments(combined_segments, chart_ocr_segments)
            relevant_segments = filter_relevant_segments(combined_segments) if combined_segments else []
        return FileIngestionPlan(
            pipeline=inspection.pipeline,
            segments=combined_segments,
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
