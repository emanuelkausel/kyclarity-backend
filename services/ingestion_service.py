"""Compatibility facade for upload ingestion and document inspection."""

from __future__ import annotations


def _core():
    from services import backend_service as core

    return core


def detect_input_kind(filename, content_type):
    return _core().detect_input_kind(filename, content_type)


def classify_document_structure(*, filename, pipeline, segments, visual_pages):
    return _core().classify_document_structure(
        filename=filename,
        pipeline=pipeline,
        segments=segments,
        visual_pages=visual_pages,
    )


def route_uploaded_file(raw, filename, content_type):
    return _core().route_uploaded_file(raw, filename, content_type)
