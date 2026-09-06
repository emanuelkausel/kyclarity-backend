"""FastAPI application factory.

This module keeps framework wiring separate from the extraction and graph
processing code so the runtime entrypoint stays thin and easy to reason about.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.error_handlers import register_error_handlers
from api.job_upload_limits import JobUploadLimitsMiddleware
from api.runtime import RequestContextMiddleware, startup_event
from api.routes_extract import router as extract_router
from api.routes_health import router as health_router
from api.routes_jobs import router as jobs_router
from api.routes_registry import router as registry_router
from config.runtime import (
    ALLOWED_CORS_ORIGINS,
    AT_REGISTRY_PROVIDER,
    CORS_ALLOW_ALL,
    ENABLE_AT_REGISTRY_CHECK,
    ENABLE_FIRMENAKTE_PROVIDER,
    JOB_WORKER_ENABLED,
    JOB_WORKER_MODE,
)
from domain.logging_utils import log_event
from services.job_worker import start_job_worker, stop_job_worker
from services.registry.firmenakte_client import FirmenakteClient, FirmenakteConfigurationError


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    """Run startup hooks in a version-compatible way.

    Render may resolve a different FastAPI minor version than local development.
    Using lifespan avoids depending on `add_event_handler`, which is not
    consistently available across all installed versions.
    """

    await startup_event()
    app.state.firmenakte_client = None
    if ENABLE_AT_REGISTRY_CHECK and ENABLE_FIRMENAKTE_PROVIDER and AT_REGISTRY_PROVIDER == "firmenakte":
        try:
            # Credential access happens only during lifespan startup and failure
            # remains a controlled unavailable result when the route is invoked.
            app.state.firmenakte_client = FirmenakteClient.from_environment()
        except FirmenakteConfigurationError:
            pass
    if JOB_WORKER_ENABLED and JOB_WORKER_MODE == "embedded":
        start_job_worker()
    elif JOB_WORKER_ENABLED and JOB_WORKER_MODE == "external":
        log_event(
            20,
            "API running in external job-worker mode",
            step="startup",
            status="ready",
            details={"job_worker_mode": "external"},
        )
    yield
    firmenakte_client = getattr(app.state, "firmenakte_client", None)
    if firmenakte_client is not None:
        await firmenakte_client.aclose()
    if JOB_WORKER_ENABLED and JOB_WORKER_MODE == "embedded":
        await stop_job_worker()


def create_app() -> FastAPI:
    """Create the FastAPI app with middleware, routes, and handlers."""

    app = FastAPI(title="KYClarity Ultra-Fast KYC Backend", lifespan=app_lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(JobUploadLimitsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if CORS_ALLOW_ALL else ALLOWED_CORS_ORIGINS,
        allow_credentials=not CORS_ALLOW_ALL,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    register_error_handlers(app)
    app.include_router(extract_router)
    app.include_router(jobs_router)
    app.include_router(health_router)
    app.include_router(registry_router)
    return app
