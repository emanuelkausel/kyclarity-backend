"""Shared, privacy-safe liveness signal for external job workers."""

from __future__ import annotations

import math
import os
import time
from typing import Any

from config.runtime import (
    JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS,
    JOB_WORKER_HEARTBEAT_TTL_SECONDS,
    JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS,
    JOB_WORKER_HOUSEKEEPING_TTL_SECONDS,
)
from services.runtime_state_store import (
    RuntimeStateUnavailableError,
    get_runtime_state_store,
)


_WORKER_HEARTBEAT_KEY = "job_worker:heartbeat:v1"
_WORKER_HOUSEKEEPING_KEY = "job_worker:housekeeping:v1"


def _finite_numeric_timestamp(value: Any) -> float | None:
    """Normalize a genuine finite numeric timestamp, rejecting coercible types."""

    # Readiness data crosses a storage boundary.  Reject booleans and numeric
    # strings before conversion so malformed state cannot become a live signal.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return normalized if math.isfinite(normalized) else None


def _external_worker_configured() -> bool:
    enabled = os.getenv("JOB_WORKER_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    mode = os.getenv("JOB_WORKER_MODE", "embedded").strip().lower() or "embedded"
    return enabled and mode == "external"


def record_job_worker_heartbeat(*, now: float | None = None) -> None:
    """Publish one aggregate heartbeat without worker, job, or client IDs."""

    observed_at = time.time() if now is None else float(now)
    get_runtime_state_store().set_with_ttl(
        _WORKER_HEARTBEAT_KEY,
        {"observed_at": observed_at, "status": "ready"},
        JOB_WORKER_HEARTBEAT_TTL_SECONDS,
    )


def record_job_worker_housekeeping(
    *,
    scanned: int,
    removed: int,
    completed_cycle: bool,
    now: float | None = None,
) -> None:
    """Publish bounded-cleanup counters without any record identifiers."""

    observed_at = time.time() if now is None else float(now)
    get_runtime_state_store().set_with_ttl(
        _WORKER_HOUSEKEEPING_KEY,
        {
            "observed_at": observed_at,
            "status": "ready",
            "scanned": max(0, int(scanned)),
            "removed": max(0, int(removed)),
            "completed_cycle": bool(completed_cycle),
        },
        JOB_WORKER_HOUSEKEEPING_TTL_SECONDS,
    )


def get_job_worker_readiness_snapshot(*, now: float | None = None) -> dict[str, Any]:
    """Return the closed readiness shape consumed by operational endpoints."""

    configured = _external_worker_configured()
    if not configured:
        return {
            "configured": False,
            "active": False,
            "age_seconds": None,
            "status": "not_configured",
        }
    try:
        payload = get_runtime_state_store().get(_WORKER_HEARTBEAT_KEY)
    except RuntimeStateUnavailableError:
        return {
            "configured": True,
            "active": False,
            "age_seconds": None,
            "status": "unavailable",
        }
    if not isinstance(payload, dict):
        return {
            "configured": True,
            "active": False,
            "age_seconds": None,
            "status": "stale",
        }
    observed_at = _finite_numeric_timestamp(payload.get("observed_at"))
    if observed_at is None:
        return {
            "configured": True,
            "active": False,
            "age_seconds": None,
            "status": "stale",
        }
    effective_now = time.time() if now is None else float(now)
    age_seconds = max(0.0, effective_now - observed_at)
    active = (
        payload.get("status") == "ready"
        and age_seconds <= JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS
    )
    return {
        "configured": True,
        "active": active,
        "age_seconds": round(age_seconds, 3),
        "status": "ready" if active else "stale",
    }


def get_job_worker_housekeeping_snapshot(*, now: float | None = None) -> dict[str, Any]:
    """Return aggregate cleanup readiness without exposing spool/job keys."""

    configured = _external_worker_configured()
    empty = {
        "configured": configured,
        "active": False,
        "last_success_age_seconds": None,
        "last_completed_cycle": None,
        "last_scanned": None,
        "last_removed": None,
        "backlog": None,
        "status": "stale" if configured else "not_configured",
    }
    if not configured:
        return empty
    try:
        payload = get_runtime_state_store().get(_WORKER_HOUSEKEEPING_KEY)
    except RuntimeStateUnavailableError:
        return {**empty, "status": "unavailable"}
    if not isinstance(payload, dict) or payload.get("status") != "ready":
        return empty
    try:
        effective_now = time.time() if now is None else float(now)
        observed_at_raw = payload["observed_at"]
        completed_cycle = payload["completed_cycle"]
        scanned = payload["scanned"]
        removed = payload["removed"]
        if (
            isinstance(observed_at_raw, bool)
            or not isinstance(observed_at_raw, (int, float))
            or not math.isfinite(float(observed_at_raw))
            or not math.isfinite(effective_now)
            or not isinstance(completed_cycle, bool)
            or isinstance(scanned, bool)
            or not isinstance(scanned, int)
            or scanned < 0
            or isinstance(removed, bool)
            or not isinstance(removed, int)
            or removed < 0
        ):
            raise ValueError("Invalid aggregate housekeeping observation.")
        age_seconds = max(0.0, effective_now - float(observed_at_raw))
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty
    active = age_seconds <= JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS
    # ``active`` is deliberately only the recency/liveness signal.  A bounded
    # sweep can publish a fresh observation while still having deferred work,
    # which must remain distinguishable from a completed ready cycle.
    if not active:
        status = "stale"
    elif completed_cycle:
        status = "ready"
    else:
        status = "backlog"
    return {
        "configured": True,
        "active": active,
        "last_success_age_seconds": round(age_seconds, 3),
        "last_completed_cycle": completed_cycle,
        "last_scanned": scanned,
        "last_removed": removed,
        "backlog": not completed_cycle,
        "status": status,
    }


__all__ = [
    "get_job_worker_housekeeping_snapshot",
    "get_job_worker_readiness_snapshot",
    "record_job_worker_heartbeat",
    "record_job_worker_housekeeping",
]
