"""Operational endpoint handlers with explicit ownership.

These endpoints are intentionally separated from extraction orchestration so
health/debug behavior does not hide inside a broad backend facade.
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import HTTPException, UploadFile

from config.runtime import (
    HEALTH_DETAILS_ENABLED,
    UPSTREAM_CIRCUIT_OPEN_SECONDS,
    UPSTREAM_FAILURE_THRESHOLD,
    job_protocol_v2_readiness,
)
from schemas import FinalUBOResult
from services.auth_service import get_auth_observability_snapshot
from services.extraction_service import process_single_document_call
from services.ingestion_service import route_uploaded_file
from services.job_worker_readiness import (
    get_job_worker_housekeeping_snapshot,
    get_job_worker_readiness_snapshot,
)
from services.openai_service import upstream_health_state
from services.postprocess_service import build_response_payload, post_process_final_output
from services.routing_service import operational_class_for_document_class, split_plan_for_operational_classes
from services.upload_service import read_upload_bytes, validate_upload


def upstream_health() -> dict[str, Any]:
    """Report local upstream readiness without adding a live dependency probe."""

    openai_state = dict(upstream_health_state["openai"])
    import os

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
    job_protocol = job_protocol_v2_readiness()
    job_worker = get_job_worker_readiness_snapshot()
    job_housekeeping = get_job_worker_housekeeping_snapshot()
    worker_ready = not job_worker["configured"] or job_worker["active"]
    housekeeping_ready = not job_housekeeping["configured"] or (
        job_housekeeping["active"] and job_housekeeping["backlog"] is False
    )
    return {
        "status": (
            "ok"
            if (
                configured
                and not circuit_open
                and job_protocol["ready"]
                and worker_ready
                and housekeeping_ready
            )
            else "degraded"
        ),
        "upstreams": {"openai": public_state},
        "auth": get_auth_observability_snapshot(),
        "job_protocol": job_protocol,
        "job_worker": job_worker,
        "job_housekeeping": job_housekeeping,
    }


async def debug_pipeline(stage: str = "ingestion", files: list[UploadFile] | None = None):
    """Run a bounded debug view of the pipeline without widening normal retention."""

    files = files or []
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    uploaded_file = files[0]
    raw = await read_upload_bytes(uploaded_file)
    validate_upload(uploaded_file, raw)
    filename = uploaded_file.filename or ""
    content_type = (uploaded_file.content_type or "").lower()
    plan = route_uploaded_file(raw, filename, content_type)
    split_plans = split_plan_for_operational_classes(plan)
    filtered_segments = plan.relevant_segments or plan.segments
    if stage != "ingestion" and any(operational_class_for_document_class(split_plan.document_class) == "identity" for split_plan in split_plans):
        raise HTTPException(status_code=403, detail="Identity-document debug extraction stages are disabled.")

    if stage == "ingestion":
        return {
            "stage": "ingestion",
            "pipeline": plan.pipeline,
            "segment_count": len(plan.segments),
            "relevant_segment_count": len(filtered_segments),
            "visual_pages": len(plan.visual_pages),
            "split_document_classes": [split_plan.document_class for split_plan in split_plans],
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
            historical=plan.document_class == "formation_deed",
        )
        return {"stage": "post_processing", "payload": build_response_payload(final_output)}
    raise HTTPException(status_code=400, detail="Unsupported debug stage.")


def root() -> dict[str, str]:
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
