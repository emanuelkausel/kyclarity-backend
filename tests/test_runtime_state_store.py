from __future__ import annotations

import os
import sqlite3
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from config.runtime import CURRENT_RESULT_VERSION, ExtractionJob, UploadedFilePayload
from services import job_spool_service as spool_module
from services import runtime_state_store as runtime_state_module
from services.auth_service import AuthPrincipal, enforce_rate_limits
from services.job_service import create_job, get_job, get_job_by_request, reconcile_incomplete_jobs, update_job
from services.runtime_state_store import SQLiteRuntimeStateStore, RuntimeStateUnavailableError


class RuntimeStateStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "runtime-state.sqlite3")
        self.spool_db_path = str(Path(self.tmp_dir.name) / "job-spool.sqlite3")
        runtime_state_module.reset_runtime_state_store()
        spool_module.reset_job_spool_store()

    def tearDown(self):
        runtime_state_module.reset_runtime_state_store()
        spool_module.reset_job_spool_store()
        self.tmp_dir.cleanup()

    def _install_store(self) -> SQLiteRuntimeStateStore:
        store = SQLiteRuntimeStateStore(self.db_path)
        runtime_state_module._runtime_state_store = store
        return store

    def _request(self, path: str = "/extract") -> Request:
        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                "client": ("127.0.0.1", 12345),
            }
        )

    def test_job_metadata_survives_restart_and_request_id_lookup(self):
        self._install_store()
        job = ExtractionJob(
            job_id="job-1",
            client_id="client-a",
            request_id="req-1",
            status="queued",
            created_at="2026-04-15T10:00:00+00:00",
            updated_at="2026-04-15T10:00:00+00:00",
            files=["scan.pdf"],
        )
        create_job(job)
        retained_entity = {
            "id": "entity-1",
            "type": "company",
            "name": "Example GmbH",
            "evidence_text": "SECRET OCR LINE",
            "source_file": "scan.pdf",
            "source_document_id": "document_0001",
            "page": 1,
            "extraction_method": "deterministic_parser",
            "evidence_references": [
                {
                    "source_document_id": "document_0001",
                    "source_file": "scan.pdf",
                    "page": 1,
                    "evidence_text": "SECRET OCR LINE",
                    "extraction_method": "deterministic_parser",
                }
            ],
        }
        update_job(
            job,
            status="completed",
            result={
                "document_result_type": "corporate",
                "entities": [retained_entity],
                "relationships": [],
                "corporate_result": {
                    "entities": [retained_entity],
                    "relationships": [],
                },
            },
        )

        runtime_state_module.reset_runtime_state_store()
        self._install_store()

        reloaded_job = get_job("job-1")
        self.assertIsNotNone(reloaded_job)
        self.assertEqual(reloaded_job.status, "completed")
        self.assertEqual(get_job_by_request("client-a", "req-1").job_id, "job-1")
        self.assertEqual(
            reloaded_job.result["entities"][0]["evidence_text"],
            "[evidence withheld by retention policy]",
        )
        self.assertEqual(
            reloaded_job.result["entities"][0]["source_file"],
            "[source file withheld by retention policy]",
        )
        self.assertEqual(reloaded_job.result_version, CURRENT_RESULT_VERSION)
        self.assertEqual(reloaded_job.result["result_version"], CURRENT_RESULT_VERSION)

        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", ("job-1",)).fetchone()
        self.assertIsNotNone(row)
        self.assertNotIn("SECRET OCR LINE", row[0])

    def test_rate_limit_persists_across_store_reload(self):
        store = SQLiteRuntimeStateStore(self.db_path)
        first = store.check_rate_limit(
            client_id="client-a",
            route="/extract",
            rate_limit_per_minute=1,
            burst_limit=1,
        )
        self.assertTrue(first.allowed)

        reloaded_store = SQLiteRuntimeStateStore(self.db_path)
        second = reloaded_store.check_rate_limit(
            client_id="client-a",
            route="/extract",
            rate_limit_per_minute=1,
            burst_limit=1,
        )
        self.assertFalse(second.allowed)
        self.assertGreater(second.retry_after_seconds, 0.0)

    def test_daily_quota_persists_across_store_reload(self):
        store = SQLiteRuntimeStateStore(self.db_path)
        first = store.increment_daily_quota(client_id="client-a", daily_quota=1)
        self.assertTrue(first.allowed)

        reloaded_store = SQLiteRuntimeStateStore(self.db_path)
        second = reloaded_store.increment_daily_quota(client_id="client-a", daily_quota=1)
        self.assertFalse(second.allowed)
        self.assertEqual(second.current_count, 1)
        self.assertGreater(second.retry_after_seconds, 0.0)

    def test_concurrency_slots_are_client_scoped_and_enforced(self):
        store = SQLiteRuntimeStateStore(self.db_path)
        token_a = store.acquire_concurrency_slot(client_id="client-a", max_concurrent_jobs=1, ttl_seconds=60.0)
        self.assertIsNotNone(token_a)
        self.assertIsNone(store.acquire_concurrency_slot(client_id="client-a", max_concurrent_jobs=1, ttl_seconds=60.0))

        token_b = store.acquire_concurrency_slot(client_id="client-b", max_concurrent_jobs=1, ttl_seconds=60.0)
        self.assertIsNotNone(token_b)
        self.assertEqual(store.list_concurrency_tokens("client-a"), [token_a])
        self.assertEqual(store.list_concurrency_tokens("client-b"), [token_b])

        store.release_concurrency_slot(client_id="client-a", token=token_a)
        replacement = store.acquire_concurrency_slot(client_id="client-a", max_concurrent_jobs=1, ttl_seconds=60.0)
        self.assertIsNotNone(replacement)

    def test_upstream_health_survives_store_reload(self):
        store = SQLiteRuntimeStateStore(self.db_path)
        record = runtime_state_module.UpstreamHealthRecord(
            reachable=False,
            consecutive_failures=3,
            last_error_type="timeout",
            last_status_code=504,
            last_failure_at=1713171600.0,
        )
        store.set_upstream_health("openai", record, ttl_seconds=3600.0)

        reloaded_store = SQLiteRuntimeStateStore(self.db_path)
        reloaded = reloaded_store.get_upstream_health("openai")
        self.assertFalse(reloaded.reachable)
        self.assertEqual(reloaded.consecutive_failures, 3)
        self.assertEqual(reloaded.last_error_type, "timeout")

    def test_claim_next_job_and_extend_claim(self):
        store = self._install_store()
        create_job(
            ExtractionJob(
                job_id="job-claim",
                client_id="client-a",
                request_id="req-claim",
                status="queued",
                created_at="2026-04-15T10:00:00+00:00",
                updated_at="2026-04-15T10:00:00+00:00",
                files=["scan.pdf"],
                spool_path="/tmp/spool/job-claim",
            )
        )

        claimed = store.claim_next_job(worker_id="worker-1", claim_ttl_seconds=60.0)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["status"], "processing")
        self.assertEqual(claimed["claimed_by"], "worker-1")
        self.assertTrue(store.extend_job_claim(job_id="job-claim", worker_id="worker-1", claim_ttl_seconds=60.0))
        store.release_job_claim(job_id="job-claim", worker_id="worker-1")
        released = get_job("job-claim")
        self.assertIsNotNone(released)
        self.assertIsNone(released.claimed_by)

    def test_reconcile_leaves_processing_for_atomic_worker_reclaim(self):
        store = self._install_store()
        with patch.dict(
            os.environ,
            {
                "JOB_SPOOL_BACKEND": "sqlite",
                "JOB_SPOOL_SQLITE_PATH": self.spool_db_path,
            },
            clear=False,
        ):
            spool_module.reset_job_spool_store()
            spool_ref = spool_module.create_job_spool(
                "job-requeue",
                [UploadedFilePayload(filename="scan.pdf", content_type="application/pdf", raw=b"pdf-bytes")],
            )
            create_job(
                ExtractionJob(
                    job_id="job-requeue",
                    client_id="client-a",
                    request_id="req-requeue",
                    status="processing",
                    created_at="2026-04-15T10:00:00+00:00",
                    updated_at="2026-04-15T10:00:00+00:00",
                    files=["scan.pdf"],
                    spool_path=spool_ref,
                    concurrency_token="slot-1",
                    claimed_by="worker-1",
                    claim_expires_at="2026-04-15T10:05:00+00:00",
                )
            )

            reconciled = reconcile_incomplete_jobs()
            self.assertEqual(reconciled, 0)
            reloaded_job = get_job("job-requeue")
            self.assertIsNotNone(reloaded_job)
            self.assertEqual(reloaded_job.status, "processing")
            self.assertEqual(reloaded_job.claimed_by, "worker-1")
            self.assertTrue(spool_module.job_spool_exists(spool_ref))

            reclaimed = store.claim_next_job(
                worker_id="worker-after-restart",
                claim_ttl_seconds=60,
            )
            self.assertEqual(reclaimed["claimed_by"], "worker-after-restart")

    def test_sqlite_job_spool_roundtrip(self):
        with patch.dict(
            os.environ,
            {
                "JOB_SPOOL_BACKEND": "sqlite",
                "JOB_SPOOL_SQLITE_PATH": self.spool_db_path,
            },
            clear=False,
        ):
            spool_module.reset_job_spool_store()
            spool_ref = spool_module.create_job_spool(
                "job-spool",
                [UploadedFilePayload(filename="doc.txt", content_type="text/plain", raw=b"hello world")],
            )
            self.assertTrue(spool_ref.startswith("sqlite:"))
            self.assertTrue(spool_module.job_spool_exists(spool_ref))
            payloads = spool_module.load_job_spool(spool_ref)
            self.assertEqual(len(payloads), 1)
            self.assertEqual(payloads[0].filename, "doc.txt")
            self.assertEqual(payloads[0].raw, b"hello world")
            spool_module.purge_job_spool(spool_ref)
            self.assertFalse(spool_module.job_spool_exists(spool_ref))

    def test_auth_enforcement_fails_closed_when_state_store_unavailable(self):
        principal = AuthPrincipal(
            client_id="client-a",
            scopes=frozenset({"extract:run"}),
            rate_limit_per_minute=10,
            burst_limit=5,
            daily_quota=100,
            max_concurrent_jobs=2,
            auth_mode="scoped_api_key",
        )
        request = self._request()

        with patch("services.auth_service.get_runtime_state_store", side_effect=RuntimeStateUnavailableError("store down")):
            with self.assertRaises(HTTPException) as exc_info:
                enforce_rate_limits(principal, route="/extract", request=request)

        self.assertEqual(exc_info.exception.status_code, 503)
        self.assertEqual(exc_info.exception.detail, "Runtime state backend unavailable.")

    def test_reconcile_leaves_queued_job_and_concurrency_slot_for_atomic_worker(self):
        self._install_store()
        create_job(
            ExtractionJob(
                job_id="job-active",
                client_id="client-a",
                request_id="req-active",
                status="queued",
                created_at="2026-04-15T10:00:00+00:00",
                updated_at="2026-04-15T10:00:00+00:00",
                files=["scan.pdf"],
                concurrency_token="slot-1",
            )
        )

        runtime_state_module.reset_runtime_state_store()
        self._install_store()

        reconciled = reconcile_incomplete_jobs()
        self.assertEqual(reconciled, 0)
        reloaded_job = get_job("job-active")
        self.assertIsNotNone(reloaded_job)
        self.assertEqual(reloaded_job.status, "queued")
        self.assertEqual(reloaded_job.concurrency_token, "slot-1")
