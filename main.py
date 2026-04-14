"""Thin compatibility entrypoint for the KYClarity backend.

The real implementation lives in `services.backend_service`. This module adds
the FastAPI app created by the application factory and then exposes the core
module itself as `main` so existing imports and test patches continue to target
the live implementation object.
"""

import sys

from api.app_factory import create_app
from services import backend_service as _backend_service

_backend_service.app = create_app()
sys.modules[__name__] = _backend_service

