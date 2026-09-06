"""Durable async job state and retention helpers.

Jobs remain metadata-only in durable state, but queued job execution now relies
on a short-lived local spool. That lets the backend resume queued work after a
restart without storing extraction outputs or raw documents in the DB/runtime
store itself.
"""

from __future__ import annotations

import re
from collections.abc import MutableMapping
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Any, Iterator

from config.runtime import (
    CURRENT_EXTRACTOR_VERSION,
    CURRENT_GIT_SHA,
    CURRENT_PIPELINE_VERSION,
    CURRENT_POSTPROCESS_VERSION,
    CURRENT_RESPONSE_SCHEMA_VERSION,
    CURRENT_RESULT_VERSION,
    ExtractionJob,
    JOB_PROTOCOL_VERSION,
    RETENTION_INCLUDE_EVIDENCE_TEXT,
    RETENTION_INCLUDE_LEGACY_IDS,
    RETENTION_INCLUDE_SOURCE_FILE,
)
from domain.logging_utils import project_public_job_error
from schemas import ENTITY_TYPES, RELATIONSHIP_TYPES
from services.runtime_state_store import get_runtime_state_store
from services.runtime_state_store import JobReservationDecision

JOB_STATUS_RESERVING = "reserving"
JOB_STATUS_QUEUED = "queued"
JOB_STATUS_PROCESSING = "processing"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_FAILED = "failed"
JOB_STATUS_TIMED_OUT = "timed_out"
JOB_STATUS_INTERRUPTED = "interrupted"

TERMINAL_JOB_STATUSES = {
    JOB_STATUS_COMPLETED,
    JOB_STATUS_FAILED,
    JOB_STATUS_TIMED_OUT,
    JOB_STATUS_INTERRUPTED,
}
ACTIVE_JOB_STATUSES = {
    JOB_STATUS_RESERVING,
    JOB_STATUS_QUEUED,
    JOB_STATUS_PROCESSING,
}
ALLOWED_JOB_TRANSITIONS = {
    JOB_STATUS_RESERVING: {
        JOB_STATUS_QUEUED,
        JOB_STATUS_FAILED,
        JOB_STATUS_INTERRUPTED,
    },
    JOB_STATUS_QUEUED: {
        JOB_STATUS_PROCESSING,
        JOB_STATUS_COMPLETED,
        JOB_STATUS_FAILED,
        JOB_STATUS_TIMED_OUT,
        JOB_STATUS_INTERRUPTED,
    },
    JOB_STATUS_PROCESSING: {JOB_STATUS_COMPLETED, JOB_STATUS_FAILED, JOB_STATUS_TIMED_OUT, JOB_STATUS_INTERRUPTED},
    JOB_STATUS_COMPLETED: set(),
    JOB_STATUS_FAILED: set(),
    JOB_STATUS_TIMED_OUT: set(),
    JOB_STATUS_INTERRUPTED: set(),
}

# Persisted job results retain the shape of the public provenance contract
# without retaining source filenames or verbatim evidence.  Stable sentinels
# preserve tuple/reference equality and cannot reveal request-local content.
RETAINED_PROVENANCE_SOURCE_FILE = "[source file withheld by retention policy]"
RETAINED_PROVENANCE_EVIDENCE_TEXT = "[evidence withheld by retention policy]"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def purge_expired_jobs() -> None:
    get_runtime_state_store().purge_expired()


def _list_known_clients() -> list[str]:
    store = get_runtime_state_store()
    keys = store.get("__job_clients__") or []
    return list(keys)


def list_jobs_by_client(client_id: str, *, statuses: set[str] | None = None) -> list[ExtractionJob]:
    return [job_from_payload(row) for row in get_runtime_state_store().job_list_by_client(client_id, statuses=statuses)]


def iter_active_jobs() -> Iterator[ExtractionJob]:
    for client_id in _list_known_clients():
        yield from list_jobs_by_client(client_id, statuses=ACTIVE_JOB_STATUSES)


def validate_job_transition(current_status: str, next_status: str) -> None:
    if current_status == next_status:
        return
    allowed = ALLOWED_JOB_TRANSITIONS.get(current_status, set())
    if next_status not in allowed:
        raise ValueError(f"Invalid job state transition: {current_status} -> {next_status}")


def reconcile_incomplete_jobs() -> int:
    """Leave active records for the store's atomic reservation/claim paths.

    Startup can overlap a live API or worker process. Rewriting even a queued
    snapshot here could race a claim and revoke its owner or concurrency slot.
    Abandoned reservations are taken over by ``reserve_job`` after their lease;
    queued and stale-processing jobs are handled by ``claim_next_job``. A worker
    that finds no spool then records the terminal failure through owner CAS.
    """

    return 0


def sanitized_job_error_payload(error_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Project stored errors onto the privacy-safe public job error contract."""

    return project_public_job_error(error_payload) if error_payload else None


def _project_job_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return only fields admitted by the current public extraction DTO."""

    from api.response_schemas import project_public_extraction_result

    return project_public_extraction_result(result)


def _job_result_is_valid(result: dict[str, Any]) -> bool:
    """Validate a result without retaining validation details or private values."""

    try:
        _project_job_result(result)
    except (TypeError, ValueError):
        return False
    return True


def _incompatible_job_result_error() -> dict[str, Any]:
    """Return a stable marker for historical results that no longer validate."""

    return {
        "code": "incompatible_result",
        "message": "Stored extraction result is incompatible with the current response schema.",
        "stage": "response_serialization",
        "type": "result_validation_error",
        "retryable": False,
    }


def minimize_payload_for_retention(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip optional sensitive fields from stored job payloads by default."""

    if not payload:
        return payload

    def minimize(value: Any, *, path: tuple[str, ...] = ()) -> Any:
        if isinstance(value, dict):
            minimized: dict[str, Any] = {}
            for key, nested in value.items():
                if key == "identity_result" and isinstance(nested, dict):
                    minimized[key] = {
                        "holders": [
                            {
                                "id": holder.get("id"),
                                "name": holder.get("name"),
                                "canonical_name": holder.get("canonical_name"),
                                "jurisdiction": holder.get("jurisdiction"),
                                "page": holder.get("page"),
                            }
                            for holder in nested.get("holders", [])
                            if isinstance(holder, dict)
                        ],
                        "documents": [
                            {
                                "id": document.get("id"),
                                "name": document.get("name"),
                                "jurisdiction": document.get("jurisdiction"),
                                "page": document.get("page"),
                            }
                            for document in nested.get("documents", [])
                            if isinstance(document, dict)
                        ],
                        "notes": nested.get("notes", []),
                        "quality": minimize(
                            nested.get("quality"),
                            path=(*path, key, "quality"),
                        ),
                        "confidence": nested.get("confidence"),
                        "degraded_mode": nested.get("degraded_mode"),
                        "evidence_strength": nested.get("evidence_strength"),
                        "evidence_coverage": nested.get("evidence_coverage"),
                        "ambiguity_flags": nested.get("ambiguity_flags", []),
                    }
                    continue
                if key == "evidence_text" and not RETENTION_INCLUDE_EVIDENCE_TEXT:
                    minimized[key] = RETAINED_PROVENANCE_EVIDENCE_TEXT
                elif key == "source_file" and not RETENTION_INCLUDE_SOURCE_FILE:
                    minimized[key] = RETAINED_PROVENANCE_SOURCE_FILE
                elif (
                    key == "entity_id"
                    and not RETENTION_INCLUDE_LEGACY_IDS
                    and (not path or path[-1] != "target_candidates")
                ):
                    minimized[key] = None
                # Only target-candidate ``entity_id`` values are stable public
                # graph references. Other extractor IDs retain the historical
                # privacy-minimizing behavior.
                elif key in {"legacy_id", "relationship_id"} and not RETENTION_INCLUDE_LEGACY_IDS:
                    minimized[key] = None
                else:
                    minimized[key] = minimize(nested, path=(*path, key))
            return minimized
        if isinstance(value, list):
            return [minimize(item, path=path) for item in value]
        return value

    return minimize(payload)


def build_job_result_version_metadata() -> dict[str, Any]:
    """Expose one stable runtime compatibility fingerprint for async job reuse."""

    return {
        "result_version": CURRENT_RESULT_VERSION,
        "extractor_version": CURRENT_EXTRACTOR_VERSION,
        "response_schema_version": CURRENT_RESPONSE_SCHEMA_VERSION,
        "pipeline_version": CURRENT_PIPELINE_VERSION,
        "postprocess_version": CURRENT_POSTPROCESS_VERSION,
        "git_sha": CURRENT_GIT_SHA,
    }


def attach_job_result_version_metadata(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Persist compatibility metadata alongside every completed job result."""

    if payload is None:
        return None
    return {**payload, **build_job_result_version_metadata()}


def job_is_compatible_with_current_runtime(job: ExtractionJob | None) -> bool:
    """Allow reuse only when the stored completed job matches current semantics."""

    if job is None or job.status != JOB_STATUS_COMPLETED:
        return False
    result = job.result if isinstance(job.result, dict) else {}
    expected_versions = {
        "result_version": CURRENT_RESULT_VERSION,
        "extractor_version": CURRENT_EXTRACTOR_VERSION,
        "response_schema_version": CURRENT_RESPONSE_SCHEMA_VERSION,
        "pipeline_version": CURRENT_PIPELINE_VERSION,
        "postprocess_version": CURRENT_POSTPROCESS_VERSION,
    }
    for field_name, expected_value in expected_versions.items():
        observed_values = [
            value
            for value in (
                getattr(job, field_name),
                result.get(field_name),
            )
            if value is not None
        ]
        # Either persistence location may support a legacy migration, but every
        # duplicate that exists must agree.  A current row value must never
        # mask a stale embedded artifact (or vice versa).
        if not observed_values or any(value != expected_value for value in observed_values):
            return False
    return True


def _job_has_result_version_metadata(job: ExtractionJob) -> bool:
    """Detect versioned rows while retaining support for truly legacy DTOs."""

    result = job.result if isinstance(job.result, dict) else {}
    version_fields = (
        "result_version",
        "extractor_version",
        "response_schema_version",
        "pipeline_version",
        "postprocess_version",
    )
    return (
        any(
            value is not None
            for value in (
                job.result_version,
                job.extractor_version,
                job.response_schema_version,
                job.pipeline_version,
                job.postprocess_version,
            )
        )
        or any(field_name in result for field_name in version_fields)
    )


_ENTITY_ID_PATTERN = re.compile(
    rf"entity_(?:{'|'.join(re.escape(value) for value in ENTITY_TYPES)})_"
    r"[0-9a-f]{24}(?:_(?:[2-9]|[1-9][0-9]+))?"
)
_RELATIONSHIP_ID_PATTERN = re.compile(
    rf"relationship_(?:{'|'.join(re.escape(value) for value in RELATIONSHIP_TYPES)})_"
    r"[0-9a-f]{24}"
)
_DOSSIER_SCOPE_PATTERN = re.compile(
    r"document_(?:[0-9]{4}|[1-9][0-9]{4,})::(?P<local_id>.+)"
)


def _require_current_extraction_id(value: Any, *, relationship: bool = False) -> None:
    """Reject historical name-derived IDs that cannot be safely re-keyed.

    Current response IDs are HMAC-derived locally, with an optional document
    scope in dossier unions. Missing references remain valid for unresolved
    legacy facts, but a present value must have a current non-identifying shape.
    """

    if value is None:
        return
    if not isinstance(value, str):
        raise ValueError("Stored extraction result contains an invalid public identifier.")
    scoped_match = _DOSSIER_SCOPE_PATTERN.fullmatch(value)
    local_id = scoped_match.group("local_id") if scoped_match else value
    expected_pattern = _RELATIONSHIP_ID_PATTERN if relationship else _ENTITY_ID_PATTERN
    if expected_pattern.fullmatch(local_id) is None:
        raise ValueError("Stored extraction result contains an unsafe historical identifier.")


def _validate_graph_scope_public_ids(payload: Any) -> None:
    """Validate public IDs in one root, target, or component graph scope."""

    if not isinstance(payload, dict):
        return
    for entity in payload.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        _require_current_extraction_id(entity.get("id"))
        if entity.get("legacy_id") is not None:
            raise ValueError("Stored extraction result contains a legacy identifier.")
    for relationship_item in payload.get("relationships") or []:
        if not isinstance(relationship_item, dict):
            continue
        _require_current_extraction_id(
            relationship_item.get("id"),
            relationship=True,
        )
        _require_current_extraction_id(relationship_item.get("from_entity_id"))
        _require_current_extraction_id(relationship_item.get("to_entity_id"))
        if relationship_item.get("legacy_id") is not None:
            raise ValueError("Stored extraction result contains a legacy identifier.")

    graph = payload.get("graph")
    if isinstance(graph, dict):
        _require_current_extraction_id(graph.get("target_entity_id"))
        for candidate in graph.get("target_candidates") or []:
            if not isinstance(candidate, dict):
                continue
            for field_name in ("entity_id", "target_entity_id", "target_scope_id"):
                _require_current_extraction_id(candidate.get(field_name))

    ubo_analysis = payload.get("ubo_analysis")
    if isinstance(ubo_analysis, dict):
        _require_current_extraction_id(ubo_analysis.get("target_entity_id"))
        for list_name in (
            "ubo_list",
            "ownership_ubos",
            "foundation_ubos",
            "control_ubos",
            "fallback_ubos",
            "fallback_candidates",
        ):
            for item in ubo_analysis.get(list_name) or []:
                if isinstance(item, dict):
                    _require_current_extraction_id(item.get("ubo_entity_id"))


def _validate_corporate_public_ids(payload: Any) -> None:
    """Validate corporate references without inspecting provider-owned IDs."""

    if not isinstance(payload, dict):
        return
    _validate_graph_scope_public_ids(payload)
    for target in payload.get("targets") or []:
        if not isinstance(target, dict):
            continue
        _require_current_extraction_id(target.get("target_entity_id"))
        _require_current_extraction_id(target.get("target_scope_id"))
        _validate_graph_scope_public_ids(target)
    for document in payload.get("documents") or []:
        if not isinstance(document, dict):
            continue
        for field_name in ("target_entity_ids", "target_scope_ids"):
            for reference_id in document.get(field_name) or []:
                _require_current_extraction_id(reference_id)
    dossier = payload.get("dossier")
    if isinstance(dossier, dict):
        for field_name in ("target_entity_ids", "target_scope_ids"):
            for reference_id in dossier.get(field_name) or []:
                _require_current_extraction_id(reference_id)


def _validate_unversioned_job_result_public_ids(result: dict[str, Any]) -> None:
    """Fail closed on unsafe extraction references in fully legacy job rows.

    Provider-owned identifiers and client-supplied registry correlation IDs
    intentionally remain outside this walk: neither namespace is produced by
    the dossier-scoped public-ID mechanism.
    """

    _validate_corporate_public_ids(result)
    _validate_corporate_public_ids(result.get("corporate_result"))
    _validate_graph_scope_public_ids(result.get("other_result"))

    identity_result = result.get("identity_result")
    if not isinstance(identity_result, dict):
        return
    for field_name in ("holders", "documents"):
        for item in identity_result.get(field_name) or []:
            if isinstance(item, dict):
                _require_current_extraction_id(item.get("id"))
    graph = identity_result.get("graph")
    if isinstance(graph, dict):
        _require_current_extraction_id(graph.get("target_entity_id"))
        for candidate in graph.get("target_candidates") or []:
            if not isinstance(candidate, dict):
                continue
            for field_name in ("entity_id", "target_entity_id", "target_scope_id"):
                _require_current_extraction_id(candidate.get(field_name))


def serialize_job(
    job: ExtractionJob,
    *,
    protocol_version: str | None = None,
) -> dict[str, Any]:
    """Serialize through either the unchanged legacy DTO or the explicit v2 DTO."""

    from api.response_schemas import JobStatusResponse, JobStatusV2Response

    if protocol_version is not None and (
        protocol_version != JOB_PROTOCOL_VERSION
        or job.protocol_version != JOB_PROTOCOL_VERSION
    ):
        raise ValueError("Job protocol version mismatch.")

    payload = {
        "job_id": job.job_id,
        "request_id": job.request_id,
        "status": JOB_STATUS_QUEUED if job.status == JOB_STATUS_RESERVING else job.status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "files": job.files,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "failed_at": job.failed_at,
        "retry_count": job.retry_count,
        "result_version": job.result_version,
        "extractor_version": job.extractor_version,
        "response_schema_version": job.response_schema_version,
        "pipeline_version": job.pipeline_version,
        "postprocess_version": job.postprocess_version,
        "git_sha": job.git_sha,
    }
    if protocol_version is not None:
        payload["protocol_version"] = protocol_version
    projected_result: dict[str, Any] | None = None
    incompatible_result = False
    has_result_version_metadata = _job_has_result_version_metadata(job)
    version_incompatible = (
        job.status == JOB_STATUS_COMPLETED
        and job.result is not None
        and has_result_version_metadata
        and not job_is_compatible_with_current_runtime(job)
    )
    if job.result is not None and not version_incompatible:
        try:
            projected_result = _project_job_result(job.result)
            if (
                job.status == JOB_STATUS_COMPLETED
                and not has_result_version_metadata
            ):
                # A closed DTO projection removes unknown fields, but cannot
                # prove that historical identifier strings were generated by
                # the current privacy-preserving mechanism.
                _validate_unversioned_job_result_public_ids(projected_result)
        except (TypeError, ValueError):
            projected_result = None
            incompatible_result = True
    elif version_incompatible:
        # Name-bearing IDs and older UBO semantics cannot be safely adapted
        # without the original request-scoped key. Treat a versioned stale
        # artifact like any other incompatible result instead of re-exposing it.
        incompatible_result = True

    # Results are final artifacts and may only appear on completed jobs. Old
    # contradictory rows are projected into a safe public state rather than
    # leaking stale data or violating the current response contract.
    if job.status == JOB_STATUS_COMPLETED and projected_result is not None:
        payload["result"] = projected_result
    elif job.status == JOB_STATUS_COMPLETED:
        payload["status"] = JOB_STATUS_FAILED
        incompatible_result = True

    if job.last_error is not None or incompatible_result or (
        payload["status"] == JOB_STATUS_FAILED and job.last_error is None
    ):
        sanitized_error = sanitized_job_error_payload(
            _incompatible_job_result_error()
            if incompatible_result
            else job.last_error
            or {
                "code": "processing_error",
                "stage": "pipeline",
                "type": "processing_failure",
                "retryable": False,
            }
        )
        payload["error"] = sanitized_error
        payload["last_error"] = sanitized_error
    response_model = JobStatusV2Response if protocol_version is not None else JobStatusResponse
    # Keep the established omission of absent job metadata without recursively
    # deleting explicit JSON nulls inside the already validated result DTO.
    # Required nullable result fields use null to distinguish an unknown fact
    # from an incomplete contract shape.
    payload = {key: value for key, value in payload.items() if value is not None}
    return response_model.model_validate(payload).model_dump(
        mode="json",
        by_alias=True,
        exclude_unset=True,
    )


def job_from_payload(payload: dict[str, Any]) -> ExtractionJob:
    result = payload.get("result")
    embedded_result = result if isinstance(result, dict) else {}

    def load_version_field(field_name: str) -> Any:
        # Persisted row metadata is authoritative whenever it is non-null.
        # In particular, an empty value must survive loading so compatibility
        # validation can reject it instead of falling back to embedded metadata.
        row_value = payload.get(field_name)
        return row_value if row_value is not None else embedded_result.get(field_name)

    return ExtractionJob(
        job_id=str(payload["job_id"]),
        client_id=str(payload["client_id"]),
        request_id=str(payload["request_id"]),
        status=str(payload["status"]),
        created_at=str(payload["created_at"]),
        updated_at=str(payload["updated_at"]),
        files=list(payload.get("files") or []),
        started_at=payload.get("started_at"),
        completed_at=payload.get("completed_at"),
        failed_at=payload.get("failed_at"),
        retry_count=int(payload.get("retry_count") or 0),
        result=result,
        result_version=load_version_field("result_version"),
        extractor_version=load_version_field("extractor_version"),
        response_schema_version=load_version_field("response_schema_version"),
        pipeline_version=load_version_field("pipeline_version"),
        postprocess_version=load_version_field("postprocess_version"),
        git_sha=load_version_field("git_sha"),
        last_error=payload.get("last_error"),
        concurrency_token=payload.get("concurrency_token"),
        spool_path=payload.get("spool_path"),
        claimed_by=payload.get("claimed_by"),
        claim_expires_at=payload.get("claim_expires_at"),
        intent_digest=payload.get("intent_digest"),
        reservation_token=payload.get("reservation_token"),
        reservation_expires_at=payload.get("reservation_expires_at"),
        protocol_version=payload.get("protocol_version"),
    )


def _remember_job_client(client_id: str) -> None:
    store = get_runtime_state_store()
    known_clients = list(store.get("__job_clients__") or [])
    if client_id in known_clients:
        return
    known_clients.append(client_id)
    store.set_with_ttl("__job_clients__", known_clients, 365 * 24 * 3600)


def persist_job(job: ExtractionJob) -> ExtractionJob:
    _remember_job_client(job.client_id)
    get_runtime_state_store().job_update(asdict(job))
    return job


def get_job(job_id: str) -> ExtractionJob | None:
    payload = get_runtime_state_store().job_get(job_id)
    return job_from_payload(payload) if payload else None


def get_job_by_request(client_id: str, request_id: str) -> ExtractionJob | None:
    payload = get_runtime_state_store().job_get_by_request_id(client_id, request_id)
    return job_from_payload(payload) if payload else None


def create_job(job: ExtractionJob) -> ExtractionJob:
    _remember_job_client(job.client_id)
    get_runtime_state_store().job_create(asdict(job))
    return job


def reserve_job(job: ExtractionJob, *, lease_seconds: float) -> JobReservationDecision:
    """Atomically bind one caller job UUID and digest before upload handling."""

    _remember_job_client(job.client_id)
    return get_runtime_state_store().reserve_job(asdict(job), lease_seconds=lease_seconds)


def activate_job_reservation(job: ExtractionJob, *, reservation_token: str) -> bool:
    return get_runtime_state_store().activate_job_reservation(
        asdict(job), reservation_token=reservation_token
    )


def release_job_reservation(*, job_id: str, reservation_token: str) -> None:
    get_runtime_state_store().release_job_reservation(
        job_id=job_id, reservation_token=reservation_token
    )


def get_job_tombstone(job_id: str) -> dict[str, Any] | None:
    return get_runtime_state_store().job_get_tombstone(job_id)


def delete_job(job_id: str) -> None:
    get_runtime_state_store().job_delete(job_id)


def claim_next_job(*, worker_id: str, claim_ttl_seconds: float) -> ExtractionJob | None:
    payload = get_runtime_state_store().claim_next_job(worker_id=worker_id, claim_ttl_seconds=claim_ttl_seconds)
    return job_from_payload(payload) if payload else None


def extend_job_claim(*, job_id: str, worker_id: str, claim_ttl_seconds: float) -> bool:
    return get_runtime_state_store().extend_job_claim(job_id=job_id, worker_id=worker_id, claim_ttl_seconds=claim_ttl_seconds)


def release_job_claim(*, job_id: str, worker_id: str) -> None:
    get_runtime_state_store().release_job_claim(job_id=job_id, worker_id=worker_id)


def update_job(
    job: ExtractionJob,
    *,
    status: str | None = None,
    result: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
    last_error: dict[str, Any] | None = None,
    retry_count: int | None = None,
    expected_claimed_by: str | None = None,
) -> ExtractionJob | None:
    # Validate and allowlist-project before mutating the in-memory job state.
    # This makes persistence itself a public DTO boundary rather than relying
    # on response serialization to remove unknown fields later.
    projected_result: dict[str, Any] | None = None
    if result is not None:
        try:
            projected_result = _project_job_result(result)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid extraction job result payload.") from exc
    prospective_status = status or job.status
    effective_error = error if error is not None else last_error
    if prospective_status == JOB_STATUS_COMPLETED and projected_result is None:
        raise ValueError("Completed extraction jobs require a valid result payload.")
    if prospective_status in ACTIVE_JOB_STATUSES and projected_result is not None:
        raise ValueError("Active extraction jobs cannot store a final result payload.")
    if (
        prospective_status == JOB_STATUS_FAILED
        and effective_error is None
        and job.last_error is None
    ):
        raise ValueError("Failed extraction jobs require a safe error payload.")
    if expected_claimed_by is not None:
        if prospective_status not in TERMINAL_JOB_STATUSES:
            raise ValueError("Claim-owner persistence requires a terminal job status.")
        # A worker that lost its lease must not mutate even its local snapshot to
        # a terminal state. Keeping a copy also prevents a failed store CAS from
        # being misclassified as a subsequent extraction failure.
        job = replace(job)
    now_iso = utc_now_iso()
    if status:
        validate_job_transition(job.status, status)
        job.status = status
    job.updated_at = now_iso
    if projected_result is not None:
        versioned_result = attach_job_result_version_metadata(projected_result)
        minimized_result = minimize_payload_for_retention(versioned_result)
        # Store the validated dump, never the caller-owned/raw payload.
        job.result = _project_job_result(minimized_result or {})
        metadata = build_job_result_version_metadata()
        job.result_version = metadata["result_version"]
        job.extractor_version = metadata["extractor_version"]
        job.response_schema_version = metadata["response_schema_version"]
        job.pipeline_version = metadata["pipeline_version"]
        job.postprocess_version = metadata["postprocess_version"]
        job.git_sha = metadata["git_sha"]
    if effective_error is not None:
        job.last_error = sanitized_job_error_payload(effective_error)
    if retry_count is not None:
        job.retry_count = retry_count
    if job.status == JOB_STATUS_PROCESSING and job.started_at is None:
        job.started_at = now_iso
    if job.status == JOB_STATUS_COMPLETED and job.completed_at is None:
        job.completed_at = now_iso
    elif (
        job.status in {JOB_STATUS_FAILED, JOB_STATUS_TIMED_OUT, JOB_STATUS_INTERRUPTED}
        and job.failed_at is None
    ):
        job.failed_at = now_iso
    if expected_claimed_by is not None:
        _remember_job_client(job.client_id)
        persisted = get_runtime_state_store().job_update_terminal_if_claim_owner(
            asdict(job),
            worker_id=expected_claimed_by,
        )
        return job if persisted else None
    return persist_job(job)


class _JobStateView(MutableMapping[str, ExtractionJob]):
    """Compatibility view for older tests and tooling that still patch mappings."""

    def __getitem__(self, key: str) -> ExtractionJob:
        job = get_job(key)
        if job is None:
            raise KeyError(key)
        return job

    def __setitem__(self, key: str, value: ExtractionJob) -> None:
        if key != value.job_id:
            value.job_id = key
        create_job(value)

    def __delitem__(self, key: str) -> None:
        if get_job(key) is None:
            raise KeyError(key)
        delete_job(key)

    def __iter__(self) -> Iterator[str]:
        for job in self.values():
            yield job.job_id

    def __len__(self) -> int:
        return len(list(self.values()))

    def get(self, key: str, default: ExtractionJob | None = None) -> ExtractionJob | None:
        return get_job(key) or default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and get_job(key) is not None

    def pop(self, key: str, default: ExtractionJob | None = None) -> ExtractionJob | None:
        job = get_job(key)
        if job is None:
            return default
        delete_job(key)
        return job

    def clear(self) -> None:
        get_runtime_state_store().clear_all()

    def values(self):
        rows = []
        for client_id in self._list_known_clients():
            rows.extend(get_runtime_state_store().job_list_by_client(client_id))
        return [job_from_payload(row) for row in rows]

    def items(self):
        return [(job.job_id, job) for job in self.values()]

    def _list_known_clients(self) -> list[str]:
        return _list_known_clients()


class _RequestIdIndexView(MutableMapping[tuple[str, str], str]):
    def __getitem__(self, key: tuple[str, str]) -> str:
        client_id, request_id = key
        job_id = get_runtime_state_store().get_request_job_index(client_id, request_id)
        if job_id is None:
            raise KeyError(key)
        return job_id

    def __setitem__(self, key: tuple[str, str], value: str) -> None:
        client_id, request_id = key
        get_runtime_state_store().set_request_job_index(client_id, request_id, value)

    def __delitem__(self, key: tuple[str, str]) -> None:
        client_id, request_id = key
        get_runtime_state_store().delete_request_job_index(client_id, request_id)

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(())

    def __len__(self) -> int:
        return 0

    def get(self, key: tuple[str, str], default: str | None = None) -> str | None:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        client_id, request_id = key
        return get_runtime_state_store().get_request_job_index(str(client_id), str(request_id)) is not None

    def clear(self) -> None:
        # Job deletion clears the index; this keeps old tests deterministic.
        get_runtime_state_store().clear_all()


extraction_jobs: MutableMapping[str, ExtractionJob] = _JobStateView()
request_id_job_index: MutableMapping[tuple[str, str], str] = _RequestIdIndexView()
