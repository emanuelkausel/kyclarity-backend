"""Upload ingestion and document inspection helpers.

This module keeps file-type detection, PDF inspection, visual rendering, and
document-class routing outside the main orchestration module. The
implementation still resolves most dependencies through the backend-service
facade so test monkeypatching and existing behavior remain unchanged.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re

from fastapi import HTTPException
from pdf2image import convert_from_bytes
from PIL import Image


def _core():
    from services import backend_service as core

    return core


def detect_input_kind(filename: str, content_type: str) -> str:
    """Map an upload to the coarse ingestion family used by the routing layer."""

    ext = os.path.splitext((filename or "").lower())[1]
    content_type = (content_type or "").lower()
    if ext == ".pdf" or content_type == "application/pdf":
        return "pdf"
    if content_type.startswith("image/") or ext in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}:
        return "image"
    return "text"


def extract_text_from_text_file(raw: bytes, filename: str, content_type: str):
    """Wrap plain-text extraction in the same segment structure used for PDFs."""

    core = _core()
    text = core.extract_text_from_generic_bytes(raw, filename, content_type).strip()
    if not text:
        return []
    return [core.DocumentSegment(source_file=filename or None, page=None, text=text)]


def image_to_png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_visual_page_from_image(raw: bytes, filename: str):
    core = _core()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            data_url = image_to_png_data_url(image.convert("RGB"))
    except Exception as exc:
        core.log_event(
            logging.ERROR,
            "Image validation failed",
            step="image_validate",
            status="failed",
            error_type=type(exc).__name__,
            exc_info=True,
        )
        raise HTTPException(status_code=400, detail="Uploaded image is invalid or corrupted.") from exc
    return core.VisualDocumentPage(source_file=filename or None, page=1, mime_type="image/png", data_url=data_url)


def extract_text_from_pdf(raw: bytes, filename: str):
    """Extract machine-readable PDF text without invoking OCR or vision."""

    core = _core()
    pages = core.extract_text_with_pdfplumber(raw)
    return [
        core.DocumentSegment(source_file=filename or None, page=index + 1, text=page_text.strip())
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
):
    """Render selected PDF pages to images while enforcing hard safety limits."""

    core = _core()
    dpi = dpi or core.PDF_RENDER_DPI
    max_pages = max_pages or core.MAX_VISUAL_PAGES
    rendered_pages: list = []
    selected_pages = list(pages)
    total_pages = len(selected_pages)
    if total_pages > max_pages:
        selected_pages = selected_pages[:max_pages]
        core.log_event(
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
            core.log_event(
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
            core.VisualDocumentPage(
                source_file=filename or None,
                page=page_number,
                mime_type="image/png",
                data_url=image_to_png_data_url(images[0].convert("RGB")),
            )
        )
    return rendered_pages


def inspect_pdf_character(raw: bytes, filename: str):
    """Classify a PDF as text, vision, or hybrid using cheap deterministic signals."""

    core = _core()
    pages = core.extract_text_with_pdfplumber(raw)
    page_count = len(pages)
    text_segments = [
        core.DocumentSegment(source_file=filename or None, page=index + 1, text=page_text.strip())
        for index, page_text in enumerate(pages)
        if page_text.strip()
    ]
    page_lengths = [len(core.normalize_whitespace(page_text)) for page_text in pages]
    total_text_chars = sum(page_lengths)
    low_text_pages = [index + 1 for index, length in enumerate(page_lengths) if length <= core.PDF_LOW_TEXT_PAGE_CHARS]
    substantial_text_pages = [
        index + 1 for index, length in enumerate(page_lengths) if length >= core.PDF_SUBSTANTIAL_TEXT_PAGE_CHARS
    ]
    low_ratio = len(low_text_pages) / max(page_count, 1)
    substantial_ratio = len(substantial_text_pages) / max(page_count, 1)

    if total_text_chars < core.PDF_MIN_TEXT_CHARS_TOTAL or low_ratio >= 0.8:
        pipeline = "vision"
    elif substantial_ratio >= 0.7 and low_ratio <= 0.2:
        pipeline = "text"
    else:
        pipeline = "hybrid"

    return core.PdfInspectionResult(
        text_segments=text_segments,
        total_text_chars=total_text_chars,
        page_count=page_count,
        low_text_pages=low_text_pages,
        substantial_text_pages=substantial_text_pages,
        pipeline=pipeline,
    )


def collect_document_text(segments: list) -> str:
    return "\n".join(segment.text for segment in segments if segment.text).strip()


def classify_document_structure(
    *,
    filename: str,
    pipeline: str,
    segments: list,
    visual_pages: list,
) -> tuple[str, list[str]]:
    """Classify the document into a deterministic extraction class."""

    core = _core()
    full_text = collect_document_text(segments)
    normalized = core.normalize_whitespace(full_text).lower()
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
        core.has_register_ownership_markers(full_text)
        or bool(re.search(r"\b(stammeinlage|hierauf geleistet|kapitalanteil|share capital|capital contribution)\b", normalized))
    )
    contribution_lines = len(core.extract_ownership_row_hints(full_text))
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


def route_uploaded_file(raw: bytes, filename: str, content_type: str):
    """Normalize one upload into a routing plan for the downstream pipeline."""

    core = _core()
    input_kind = core.detect_input_kind(filename, content_type)
    if input_kind == "image":
        visual_page = core.build_visual_page_from_image(raw, filename)
        document_class, decision_trace = core.classify_document_structure(
            filename=filename,
            pipeline="vision",
            segments=[],
            visual_pages=[visual_page],
        )
        core.log_event(logging.INFO, "Pipeline selected=vision for uploaded image", step="ingestion_route", status="ok")
        return core.FileIngestionPlan(
            pipeline="vision",
            segments=[],
            visual_pages=[visual_page],
            relevant_segments=[],
            strategy_hint="single_call",
            document_class=document_class,
            decision_trace=decision_trace,
        )

    if input_kind == "pdf":
        inspection = core.inspect_pdf_character(raw, filename)
        relevant_segments = core.filter_relevant_segments(inspection.text_segments) if inspection.text_segments else []
        pipeline_visual_limit = core.MAX_VISUAL_PAGES_VISION if inspection.pipeline == "vision" else core.MAX_VISUAL_PAGES_HYBRID
        ownership_pages = [
            segment.page
            for segment in relevant_segments
            if segment.page is not None and core.has_register_ownership_markers(segment.text)
        ]
        visual_candidates = list(dict.fromkeys(ownership_pages + inspection.low_text_pages))
        if not visual_candidates:
            visual_candidates = list(range(1, inspection.page_count + 1))
        if len(visual_candidates) > pipeline_visual_limit:
            core.log_event(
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
            core.render_pdf_pages_to_images(raw, filename, visual_candidates, max_pages=pipeline_visual_limit)
            if inspection.pipeline != "text"
            else []
        )
        core.log_event(
            logging.INFO,
            (
                f"Pipeline selected={inspection.pipeline} for uploaded pdf "
                f"(pages={inspection.page_count}, total_text_chars={inspection.total_text_chars}, "
                f"visual_pages={len(visual_pages)})"
            ),
            step="ingestion_route",
            status="ok",
        )
        document_class, decision_trace = core.classify_document_structure(
            filename=filename,
            pipeline=inspection.pipeline,
            segments=inspection.text_segments,
            visual_pages=visual_pages,
        )
        return core.FileIngestionPlan(
            pipeline=inspection.pipeline,
            segments=inspection.text_segments,
            visual_pages=visual_pages,
            relevant_segments=relevant_segments,
            strategy_hint="single_call" if inspection.pipeline != "text" else None,
            document_class=document_class,
            decision_trace=decision_trace,
        )

    segments = core.extract_text_from_text_file(raw, filename, content_type)
    relevant_segments = core.filter_relevant_segments(segments) if segments else []
    document_class, decision_trace = core.classify_document_structure(
        filename=filename,
        pipeline="text",
        segments=segments,
        visual_pages=[],
    )
    core.log_event(logging.INFO, "Pipeline selected=text for uploaded document", step="ingestion_route", status="ok")
    return core.FileIngestionPlan(
        pipeline="text",
        segments=segments,
        visual_pages=[],
        relevant_segments=relevant_segments,
        document_class=document_class,
        decision_trace=decision_trace,
    )
