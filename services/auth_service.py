"""Scoped service authentication, authorization, and request controls."""

from __future__ import annotations

import json
import os
import secrets
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Header, HTTPException, Request

from config.runtime import (
    AUTH_CREDENTIALS_FILE,
    AUTH_CREDENTIALS_JSON,
    AUTH_DEFAULT_BURST_LIMIT,
    AUTH_DEFAULT_DAILY_QUOTA,
    AUTH_DEFAULT_MAX_CONCURRENT_JOBS,
    AUTH_DEFAULT_RATE_LIMIT_PER_MINUTE,
    AUTH_ALLOW_LEGACY_IN_PRODUCTION,
    AUTH_LEGACY_SHARED_KEY_ENABLED,
    AUTH_RATE_LIMIT_WINDOW_SECONDS,
    DEBUG_ENDPOINTS_ENABLED,
    DEBUG_ENDPOINTS_TOKEN,
    auth_client_ctx,
)
from domain.logging_utils import log_event
from services.runtime_state_store import (
    RUNTIME_STATE_CONCURRENCY_TTL_SECONDS,
    RuntimeStateUnavailableError,
    get_runtime_state_store,
)

AUTH_SCOPE_EXTRACT_RUN = "extract:run"
AUTH_SCOPE_JOBS_CREATE = "jobs:create"
AUTH_SCOPE_JOBS_READ = "jobs:read"
AUTH_SCOPE_DEBUG_READ = "debug:read"
AUTH_SCOPE_ADMIN_OPS = "admin:ops"


@dataclass(frozen=True)
class ServiceCredential:
    client_id: str
    api_key: str
    scopes: frozenset[str]
    enabled: bool = True
    rate_limit_per_minute: int = AUTH_DEFAULT_RATE_LIMIT_PER_MINUTE
    burst_limit: int = AUTH_DEFAULT_BURST_LIMIT
    daily_quota: int = AUTH_DEFAULT_DAILY_QUOTA
    max_concurrent_jobs: int = AUTH_DEFAULT_MAX_CONCURRENT_JOBS
    description: str | None = None
    created_at: str | None = None
    rotated_at: str | None = None
    auth_mode: str = "scoped_api_key"


@dataclass(frozen=True)
class AuthPrincipal:
    client_id: str
    scopes: frozenset[str]
    rate_limit_per_minute: int
    burst_limit: int
    daily_quota: int
    max_concurrent_jobs: int
    auth_mode: str


_credential_cache: list[ServiceCredential] | None = None
auth_observability_counters: Counter[str] = Counter()


def reset_auth_runtime_state() -> None:
    """Reset cached credentials and in-memory request control state."""

    global _credential_cache
    _credential_cache = None
    auth_observability_counters.clear()


def _is_production_like_runtime() -> bool:
    env_name = (os.getenv("ENV") or "").strip().lower()
    if os.getenv("RENDER", "").strip().lower() == "true":
        return True
    return env_name in {"production", "prod", "staging"}


def _credential_payloads_from_environment() -> list[dict[str, Any]]:
    raw_json = os.getenv("KYCLARITY_SERVICE_CREDENTIALS_JSON", AUTH_CREDENTIALS_JSON).strip()
    raw_file = os.getenv("KYCLARITY_SERVICE_CREDENTIALS_FILE", AUTH_CREDENTIALS_FILE).strip()
    if raw_json and raw_file:
        raise RuntimeError("Configure either KYCLARITY_SERVICE_CREDENTIALS_JSON or KYCLARITY_SERVICE_CREDENTIALS_FILE, not both.")
    if raw_file:
        raw_json = Path(raw_file).read_text(encoding="utf-8")
    if raw_json:
        payload = json.loads(raw_json)
        if isinstance(payload, dict):
            payload = payload.get("credentials", [])
        if not isinstance(payload, list):
            raise RuntimeError("Service credential config must be a JSON list or an object containing 'credentials'.")
        return payload
    return []


def _runtime_override(name: str, default: Any) -> Any:
    """Honor test/runtime monkeypatches on `main` without hard-coding env-only behavior."""

    main_module = sys.modules.get("main")
    return getattr(main_module, name, default)


def _legacy_shared_key_enabled() -> bool:
    raw = os.getenv("AUTH_LEGACY_SHARED_KEY_ENABLED")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(_runtime_override("AUTH_LEGACY_SHARED_KEY_ENABLED", AUTH_LEGACY_SHARED_KEY_ENABLED))


def _allow_legacy_in_production() -> bool:
    raw = os.getenv("AUTH_ALLOW_LEGACY_IN_PRODUCTION")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(_runtime_override("AUTH_ALLOW_LEGACY_IN_PRODUCTION", AUTH_ALLOW_LEGACY_IN_PRODUCTION))


def _debug_endpoints_enabled() -> bool:
    raw = os.getenv("DEBUG_ENDPOINTS_ENABLED")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(_runtime_override("DEBUG_ENDPOINTS_ENABLED", DEBUG_ENDPOINTS_ENABLED))


def _debug_endpoints_token() -> str:
    raw = os.getenv("KYCLARITY_DEBUG_TOKEN")
    if raw is not None:
        return raw.strip()
    return str(_runtime_override("DEBUG_ENDPOINTS_TOKEN", DEBUG_ENDPOINTS_TOKEN) or "").strip()


def _build_legacy_credential() -> ServiceCredential | None:
    if not _legacy_shared_key_enabled():
        return None
    if _is_production_like_runtime() and not _allow_legacy_in_production():
        raise RuntimeError(
            "Legacy shared-key auth is disabled in production-like environments. Configure scoped credentials instead."
        )
    api_key = os.getenv("KYCLARITY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("AUTH_LEGACY_SHARED_KEY_ENABLED requires KYCLARITY_API_KEY to be set.")
    return ServiceCredential(
        client_id="legacy-shared-key",
        api_key=api_key,
        scopes=frozenset({AUTH_SCOPE_EXTRACT_RUN, AUTH_SCOPE_JOBS_CREATE, AUTH_SCOPE_JOBS_READ}),
        auth_mode="legacy_shared_key",
    )


def _normalize_credential(payload: dict[str, Any]) -> ServiceCredential:
    client_id = str(payload.get("client_id") or "").strip()
    api_key = str(payload.get("api_key") or "").strip()
    scopes = payload.get("scopes") or []
    if not client_id:
        raise RuntimeError("Each service credential requires client_id.")
    if not api_key:
        raise RuntimeError(f"Credential '{client_id}' is missing api_key.")
    if not isinstance(scopes, list) or not all(isinstance(scope, str) and scope.strip() for scope in scopes):
        raise RuntimeError(f"Credential '{client_id}' must define a non-empty list of scopes.")
    return ServiceCredential(
        client_id=client_id,
        api_key=api_key,
        scopes=frozenset(scope.strip() for scope in scopes),
        enabled=bool(payload.get("enabled", True)),
        rate_limit_per_minute=max(1, int(payload.get("rate_limit_per_minute", AUTH_DEFAULT_RATE_LIMIT_PER_MINUTE))),
        burst_limit=max(1, int(payload.get("burst_limit", payload.get("rate_limit_burst", AUTH_DEFAULT_BURST_LIMIT)))),
        daily_quota=max(0, int(payload.get("daily_quota", AUTH_DEFAULT_DAILY_QUOTA))),
        max_concurrent_jobs=max(1, int(payload.get("max_concurrent_jobs", AUTH_DEFAULT_MAX_CONCURRENT_JOBS))),
        description=str(payload.get("description") or "").strip() or None,
        created_at=str(payload.get("created_at") or "").strip() or None,
        rotated_at=str(payload.get("rotated_at") or "").strip() or None,
    )


def load_service_credentials() -> list[ServiceCredential]:
    global _credential_cache
    if _credential_cache is not None:
        return _credential_cache

    credential_payloads = _credential_payloads_from_environment()
    credentials = [_normalize_credential(payload) for payload in credential_payloads]
    if _is_production_like_runtime() and not credentials:
        raise RuntimeError(
            "Production-like environments require scoped credentials via KYCLARITY_SERVICE_CREDENTIALS_JSON or KYCLARITY_SERVICE_CREDENTIALS_FILE."
        )
    legacy = _build_legacy_credential()
    if legacy is not None:
        credentials.append(legacy)
    if not credentials:
        raise RuntimeError(
            "No service credentials configured. Set KYCLARITY_SERVICE_CREDENTIALS_JSON/FILE or explicitly enable AUTH_LEGACY_SHARED_KEY_ENABLED."
        )

    client_ids = [credential.client_id for credential in credentials]
    if len(client_ids) != len(set(client_ids)):
        raise RuntimeError("Service credential client_id values must be unique.")
    _credential_cache = credentials
    return credentials


def validate_auth_configuration() -> None:
    credentials = load_service_credentials()
    legacy_enabled = any(credential.auth_mode == "legacy_shared_key" for credential in credentials)
    log_event(
        20,
        f"Scoped service auth active for {len(credentials)} credential(s)",
        step="startup",
        status="ready",
        details={
            "client_ids": [credential.client_id for credential in credentials],
            "auth_modes": sorted({credential.auth_mode for credential in credentials}),
            "legacy_enabled": legacy_enabled,
            "production_like_runtime": _is_production_like_runtime(),
        },
    )
    if legacy_enabled:
        log_event(
            30,
            "Legacy shared-key auth enabled in transitional mode",
            step="startup",
            status="degraded",
            details={"production_like_runtime": _is_production_like_runtime()},
        )


def _extract_presented_token(
    x_api_key: str | None,
    authorization: str | None,
) -> tuple[str | None, str | None]:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip(), "x_api_key"
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(None, 1)[1].strip()
        if token:
            return token, "bearer"
    return None, None


def _match_credential(token: str) -> ServiceCredential | None:
    for credential in load_service_credentials():
        if secrets.compare_digest(token, credential.api_key):
            return credential
    return None


def _record_auth_event(
    *,
    level: int,
    message: str,
    request: Request,
    status: str,
    client_id: str | None = None,
    response_status: int | None = None,
    details: Any = None,
) -> None:
    auth_mode = details.get("auth_mode") if isinstance(details, dict) else None
    auth_observability_counters[f"{auth_mode or 'unknown'}.{status}"] += 1
    log_event(
        level,
        message,
        step="auth",
        status=status,
        request=request,
        response_status=response_status,
        details={**({"client_id": client_id} if client_id else {}), **(details or {})} if (client_id or details) else None,
    )


def enforce_rate_limits(principal: AuthPrincipal, *, route: str, request: Request) -> None:
    try:
        store = get_runtime_state_store()
        decision = store.check_rate_limit(
            client_id=principal.client_id,
            route=route,
            rate_limit_per_minute=principal.rate_limit_per_minute,
            burst_limit=principal.burst_limit,
            window_seconds=AUTH_RATE_LIMIT_WINDOW_SECONDS,
        )
    except RuntimeStateUnavailableError as exc:
        _record_auth_event(
            level=40,
            message="Runtime state backend unavailable during rate-limit enforcement",
            request=request,
            status="failed",
            client_id=principal.client_id,
            response_status=503,
            details={"control": "rate_limit", "backend_error": str(exc)},
        )
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc

    if not decision.allowed:
        _record_auth_event(
            level=30,
            message="Rate limit exceeded",
            request=request,
            status="failed",
            client_id=principal.client_id,
            response_status=429,
            details={
                "route_key": route,
                "control": "rate_limit",
                "current_count": decision.current_count,
                "retry_after_seconds": round(decision.retry_after_seconds, 3),
            },
        )
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")

    if principal.daily_quota > 0:
        try:
            quota_decision = store.increment_daily_quota(
                client_id=principal.client_id,
                daily_quota=principal.daily_quota,
            )
        except RuntimeStateUnavailableError as exc:
            _record_auth_event(
                level=40,
                message="Runtime state backend unavailable during quota enforcement",
                request=request,
                status="failed",
                client_id=principal.client_id,
                response_status=503,
                details={"route_key": route, "control": "daily_quota", "backend_error": str(exc)},
            )
            raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
        if not quota_decision.allowed:
            _record_auth_event(
                level=30,
                message="Daily quota exceeded",
                request=request,
                status="failed",
                client_id=principal.client_id,
                response_status=429,
                details={
                    "route_key": route,
                    "control": "daily_quota",
                    "current_count": quota_decision.current_count,
                    "limit": quota_decision.limit,
                },
            )
            raise HTTPException(status_code=429, detail="Daily quota exceeded.")


def acquire_concurrent_job_slot(principal: AuthPrincipal, *, request: Request) -> str:
    try:
        token = get_runtime_state_store().acquire_concurrency_slot(
            client_id=principal.client_id,
            max_concurrent_jobs=principal.max_concurrent_jobs,
            ttl_seconds=RUNTIME_STATE_CONCURRENCY_TTL_SECONDS,
        )
    except RuntimeStateUnavailableError as exc:
        _record_auth_event(
            level=40,
            message="Runtime state backend unavailable during concurrency enforcement",
            request=request,
            status="failed",
            client_id=principal.client_id,
            response_status=503,
            details={"control": "concurrent_jobs", "backend_error": str(exc)},
        )
        raise HTTPException(status_code=503, detail="Runtime state backend unavailable.") from exc
    if token is None:
        _record_auth_event(
            level=30,
            message="Concurrent job limit exceeded",
            request=request,
            status="failed",
            client_id=principal.client_id,
            response_status=429,
            details={"control": "concurrent_jobs"},
        )
        raise HTTPException(status_code=429, detail="Too many concurrent jobs for this client.")
    return token


def release_concurrent_job_slot(*, client_id: str | None, token: str | None) -> None:
    if not client_id or not token:
        return
    try:
        get_runtime_state_store().release_concurrency_slot(client_id=client_id, token=token)
    except RuntimeStateUnavailableError:
        # Releasing a slot after the terminal job state was already stored must
        # never crash the request/worker path. Operators can still see the store
        # error in the structured auth/runtime logs.
        return


def authenticate_request(
    request: Request,
    *,
    required_scopes: set[str],
    x_api_key: str | None,
    authorization: str | None,
) -> AuthPrincipal:
    try:
        credentials_ready = load_service_credentials()
    except RuntimeError as exc:
        _record_auth_event(
            level=40,
            message="Auth configuration invalid",
            request=request,
            status="failed",
            response_status=500,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    # Warm the cache via `credentials_ready` before matching so runtime config
    # issues fail once here instead of surfacing later in the credential loop.
    _ = credentials_ready
    token, presented_via = _extract_presented_token(x_api_key, authorization)
    if not token:
        _record_auth_event(level=30, message="Missing credential", request=request, status="failed", response_status=401)
        raise HTTPException(status_code=401, detail="Invalid or missing credential.")

    credential = _match_credential(token)
    if credential is None:
        _record_auth_event(
            level=30,
            message="Credential rejected",
            request=request,
            status="failed",
            response_status=401,
            details={"presented_via": presented_via},
        )
        raise HTTPException(status_code=401, detail="Invalid or missing credential.")

    if not credential.enabled:
        _record_auth_event(
            level=30,
            message="Disabled credential rejected",
            request=request,
            status="failed",
            client_id=credential.client_id,
            response_status=403,
            details={"auth_mode": credential.auth_mode},
        )
        raise HTTPException(status_code=403, detail="Credential disabled.")

    principal = AuthPrincipal(
        client_id=credential.client_id,
        scopes=credential.scopes,
        rate_limit_per_minute=credential.rate_limit_per_minute,
        burst_limit=credential.burst_limit,
        daily_quota=credential.daily_quota,
        max_concurrent_jobs=credential.max_concurrent_jobs,
        auth_mode=credential.auth_mode,
    )
    missing_scopes = required_scopes - principal.scopes
    if missing_scopes:
        _record_auth_event(
            level=30,
            message="Forbidden scope access",
            request=request,
            status="failed",
            client_id=principal.client_id,
            response_status=403,
            details={
                "required_scopes": sorted(required_scopes),
                "granted_scopes": sorted(principal.scopes),
                "auth_mode": principal.auth_mode,
            },
        )
        raise HTTPException(status_code=403, detail="Forbidden: insufficient scope.")

    auth_client_ctx.set(principal.client_id)
    request.state.auth_principal = principal
    _record_auth_event(
        level=30 if principal.auth_mode == "legacy_shared_key" else 20,
        message="Authenticated request via legacy shared key" if principal.auth_mode == "legacy_shared_key" else "Authenticated request",
        request=request,
        status="ok",
        client_id=principal.client_id,
        response_status=200,
        details={"auth_mode": principal.auth_mode, "presented_via": presented_via},
    )
    return principal


def require_scoped_auth(*required_scopes: str):
    """Create a FastAPI dependency that authenticates and authorizes a request."""

    required_scope_set = {scope for scope in required_scopes if scope}

    def dependency(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> AuthPrincipal:
        principal = authenticate_request(
            request,
            required_scopes=required_scope_set,
            x_api_key=x_api_key,
            authorization=authorization,
        )
        enforce_rate_limits(principal, route=request.url.path, request=request)
        return principal

    return dependency


def require_debug_token_if_enabled(x_debug_token: str | None = Header(default=None, alias="X-Debug-Token")) -> None:
    """Keep explicit operator intent for debug endpoints even with scoped auth."""

    if not _debug_endpoints_enabled():
        raise HTTPException(status_code=404, detail="Not found.")
    debug_token = _debug_endpoints_token()
    if debug_token and not (x_debug_token and secrets.compare_digest(x_debug_token.strip(), debug_token)):
        raise HTTPException(status_code=403, detail="Invalid or missing debug token.")


def get_auth_observability_snapshot() -> dict[str, Any]:
    credentials = load_service_credentials()
    runtime_backend = "unknown"
    try:
        runtime_backend = get_runtime_state_store().backend_name()
    except RuntimeStateUnavailableError:
        runtime_backend = "unavailable"
    return {
        "production_like_runtime": _is_production_like_runtime(),
        "legacy_enabled": any(credential.auth_mode == "legacy_shared_key" for credential in credentials),
        "legacy_allowed_in_production": _allow_legacy_in_production(),
        "configured_client_ids": [credential.client_id for credential in credentials],
        "configured_auth_modes": sorted({credential.auth_mode for credential in credentials}),
        "runtime_state_backend": runtime_backend,
        "counters": dict(sorted(auth_observability_counters.items())),
    }
