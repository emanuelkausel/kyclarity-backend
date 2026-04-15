"""Centralized FastAPI auth dependencies with explicit scope boundaries."""

from services.auth_service import (
    AUTH_SCOPE_ADMIN_OPS,
    AUTH_SCOPE_DEBUG_READ,
    AUTH_SCOPE_EXTRACT_RUN,
    AUTH_SCOPE_JOBS_CREATE,
    AUTH_SCOPE_JOBS_READ,
    require_debug_token_if_enabled,
    require_scoped_auth,
)

# Keep dependency creation centralized so route modules stay declarative and all
# protected endpoints share the same scoped-auth implementation.
require_extract_access = require_scoped_auth(AUTH_SCOPE_EXTRACT_RUN)
require_job_create_access = require_scoped_auth(AUTH_SCOPE_JOBS_CREATE)
require_job_read_access = require_scoped_auth(AUTH_SCOPE_JOBS_READ)
require_debug_scope_access = require_scoped_auth(AUTH_SCOPE_DEBUG_READ)
require_admin_ops_access = require_scoped_auth(AUTH_SCOPE_ADMIN_OPS)

__all__ = [
    "require_admin_ops_access",
    "require_debug_scope_access",
    "require_debug_token_if_enabled",
    "require_extract_access",
    "require_job_create_access",
    "require_job_read_access",
]
