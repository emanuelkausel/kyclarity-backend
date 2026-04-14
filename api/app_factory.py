"""FastAPI application factory.

This module keeps framework wiring separate from the extraction and graph
processing code so the runtime entrypoint stays thin and easy to reason about.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.error_handlers import register_error_handlers
from api.routes_extract import router as extract_router
from api.routes_health import router as health_router
from api.routes_jobs import router as jobs_router
from services.backend_service import (
    ALLOWED_CORS_ORIGINS,
    CORS_ALLOW_ALL,
    RequestContextMiddleware,
    startup_event,
)


def create_app() -> FastAPI:
    """Create the FastAPI app with middleware, routes, and handlers."""

    app = FastAPI(title="KYClarity Ultra-Fast KYC Backend")
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if CORS_ALLOW_ALL else ALLOWED_CORS_ORIGINS,
        allow_credentials=not CORS_ALLOW_ALL,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_event_handler("startup", startup_event)
    register_error_handlers(app)
    app.include_router(extract_router)
    app.include_router(jobs_router)
    app.include_router(health_router)
    return app
