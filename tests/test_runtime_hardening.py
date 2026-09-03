from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
from config.runtime import ExtractionJob, UploadedFilePayload
from services.job_service import create_job, get_job
from services.job_handlers import process_extraction_job


class RuntimeHardeningTests(unittest.TestCase):
    def setUp(self):
        main.reset_job_worker_state()
        main.reset_job_spool_store()
        main.reset_runtime_state_store()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        main.reset_job_worker_state()
        main.reset_job_spool_store()
        main.reset_runtime_state_store()

    def test_health_route_skips_job_purge_housekeeping(self):
        with patch("api.runtime.purge_expired_jobs", side_effect=AssertionError("purge should not run for health")):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_process_extraction_job_uses_threaded_execution_helper(self):
        job = ExtractionJob(
            job_id="job-1",
            client_id="client-1",
            request_id="req-1",
            status="queued",
            created_at="2026-04-16T17:00:00+00:00",
            updated_at="2026-04-16T17:00:00+00:00",
            files=["chart.pdf"],
        )
        create_job(job)
        payload = UploadedFilePayload(filename="chart.pdf", content_type="application/pdf", raw=b"fake")

        with patch(
            "services.job_handlers.execute_job_extraction",
            new=AsyncMock(
                return_value={
                    "document_result_type": "corporate",
                    "corporate_result": {
                        "graph": {"target_resolution_status": "unresolved"},
                    },
                }
            ),
        ) as execute_mock:
            asyncio.run(process_extraction_job("job-1", [payload], "req-1"))

        stored = get_job("job-1")
        self.assertIsNotNone(stored)
        self.assertEqual(stored.status, "completed")
        self.assertTrue(execute_mock.await_count, 1)


if __name__ == "__main__":
    unittest.main()
