"""Structure regression tests for explicit backend module ownership."""

from __future__ import annotations

import unittest
from pathlib import Path

from api.app_factory import create_app
from services import backend_service
from services.extraction_service import extract
from services.job_handlers import create_job, get_job
from services.operations_service import debug_pipeline, root, upstream_health


class ModuleStructureTests(unittest.TestCase):
    def test_app_factory_registers_expected_routes(self):
        app = create_app()
        route_paths = {route.path for route in app.routes}
        self.assertTrue(
            {"/", "/extract", "/jobs", "/jobs/{job_id}", "/health", "/health/upstreams", "/debug/pipeline", "/registry/at/check"}.issubset(route_paths)
        )
        root_methods = next(route.methods for route in app.routes if route.path == "/")
        self.assertTrue({"GET", "HEAD"}.issubset(root_methods))

    def test_backend_service_is_explicit_compatibility_shim(self):
        backend_source = Path("services/backend_service.py").read_text(encoding="utf-8")
        self.assertNotIn("import *", backend_source)
        self.assertIs(backend_service.extract, extract)
        self.assertIs(backend_service.create_job, create_job)
        self.assertIs(backend_service.get_job, get_job)
        self.assertIs(backend_service.debug_pipeline, debug_pipeline)
        self.assertIs(backend_service.upstream_health, upstream_health)
        self.assertIs(backend_service.root, root)


if __name__ == "__main__":
    unittest.main()
