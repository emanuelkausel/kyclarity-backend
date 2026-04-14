"""Compatibility facade for extraction strategy helpers."""

from __future__ import annotations


def _core():
    from services import backend_service as core

    return core


def filter_relevant_segments(segments):
    return _core().filter_relevant_segments(segments)


def build_single_call_input(segments):
    return _core().build_single_call_input(segments)


def prepare_segments_for_llm(segments, *, document_class):
    return _core().prepare_segments_for_llm(segments, document_class=document_class)


def should_deescalate_hybrid_to_text(*, document_class, segments, visual_pages):
    return _core().should_deescalate_hybrid_to_text(
        document_class=document_class,
        segments=segments,
        visual_pages=visual_pages,
    )


def adaptive_chunk_segments(segments, *, target_chars, max_chars, overlap_chars):
    return _core().adaptive_chunk_segments(
        segments,
        target_chars=target_chars,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
