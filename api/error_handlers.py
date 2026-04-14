"""Exception handler registration for the FastAPI app."""

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from services.backend_service import (
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)


def register_error_handlers(app: FastAPI) -> None:
    """Register the backend's privacy-safe exception handlers on the app."""

    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    # HTTPException is registered last so the more specific handler wins.
    from fastapi import HTTPException

    app.add_exception_handler(HTTPException, http_exception_handler)
