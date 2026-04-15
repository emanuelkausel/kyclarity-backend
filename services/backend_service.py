"""Minimal compatibility shim for legacy imports.

The concrete implementation now lives in explicit API and service modules.
This file remains only to avoid breaking older imports while the rest of the
codebase migrates away from ``services.backend_service``.
"""

from api.error_handlers import http_exception_handler, unhandled_exception_handler, validation_exception_handler
from api.runtime import RequestContextMiddleware, startup_event, validate_runtime_configuration
from services.extraction_service import extract
from services.job_handlers import build_job_error_payload, create_job, get_job, process_extraction_job
from services.operations_service import debug_pipeline, root, upstream_health

__all__ = [
    "RequestContextMiddleware",
    "build_job_error_payload",
    "create_job",
    "debug_pipeline",
    "extract",
    "get_job",
    "http_exception_handler",
    "process_extraction_job",
    "root",
    "startup_event",
    "unhandled_exception_handler",
    "upstream_health",
    "validate_runtime_configuration",
    "validation_exception_handler",
]
