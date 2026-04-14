"""Shared FastAPI dependencies."""

from services.backend_service import require_api_key, require_debug_access

__all__ = ["require_api_key", "require_debug_access"]
