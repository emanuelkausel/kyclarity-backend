"""Focused persistence tests for the caller-owned async job identity contract."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile
from starlette.requests import Request
from api.app_factory import create_app
from config.runtime import (
    JOB_CLIENT_REPLAY_WINDOW_SECONDS,
    JOB_PROTOCOL_VERSION,
    JOB_TOMBSTONE_OPERATIONAL_RESERVE_SECONDS,
    JOB_TOMBSTONE_TTL_SECONDS,
    JOB_V2_RETENTION_COMPLETED_SECONDS,
    JOB_V2_RETENTION_FAILED_SECONDS,
    JOB_V2_RETENTION_TIMED_OUT_SECONDS,
    ExtractionJob,
    UploadedFilePayload,
    job_protocol_v2_readiness,
    validate_job_protocol_v2_configuration,
)
from services import runtime_state_store as runtime_state_module
from services.job_handlers import (
    _compute_upload_intent_digest,
    _materialize_validated_job_uploads,
    _tombstone_response,
    create_job_v2 as create_job_handler,
    get_job_v2 as get_job_handler,
)
from services.job_service import reconcile_incomplete_jobs, reserve_job, update_job
from services.runtime_state_store import JobProtocolConflictError, SQLiteRuntimeStateStore


JOB_ID = "11111111-1111-4111-8111-111111111111"
DIGEST = "ab" * 32


def _candidate(
    *,
    digest: str = DIGEST,
    client_id: str = "client-a",
    job_id: str = JOB_ID,
    request_id: str | None = None,
) -> ExtractionJob:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return ExtractionJob(
        job_id=job_id,
        client_id=client_id,
        request_id=request_id or job_id,
        status="reserving",
        created_at=now,
        updated_at=now,
        files=[],
        intent_digest=digest,
        protocol_version=JOB_PROTOCOL_VERSION,
    )


class JobUploadMaterializationTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _request(*, deadline: float) -> Request:
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v2/jobs",
                "headers": [],
                "query_string": b"",
                "scheme": "https",
                "server": ("testserver", 443),
                "client": ("127.0.0.1", 1),
            }
        )
        request.state.job_upload_deadline_monotonic = deadline
        return request

    @staticmethod
    def _file(name: str) -> UploadFile:
        return UploadFile(
            file=BytesIO(b"synthetic"),
            filename=name,
            headers=Headers({"content-type": "text/plain"}),
        )

    async def test_shared_deadline_and_remaining_total_bound_reach_every_read(self) -> None:
        files = [self._file("first.txt"), self._file("second.txt")]
        bounded_read = AsyncMock(side_effect=[b"12345", b"1234567"])
        with patch("services.job_handlers.MAX_UPLOAD_SIZE_BYTES", 10), patch(
            "services.job_handlers.MAX_JOB_UPLOAD_TOTAL_BYTES", 12
        ), patch(
            "services.job_handlers.read_upload_bytes", new=bounded_read
        ), patch(
            "services.job_handlers.validate_upload"
        ):
            filenames, payloads = await _materialize_validated_job_uploads(
                self._request(deadline=42.5),
                files,
            )

        self.assertEqual(filenames, ["first.txt", "second.txt"])
        self.assertEqual([len(payload.raw) for payload in payloads], [5, 7])
        self.assertEqual(bounded_read.await_args_list[0].kwargs["max_bytes"], 10)
        self.assertEqual(bounded_read.await_args_list[1].kwargs["max_bytes"], 7)
        self.assertTrue(
            all(call.kwargs["deadline_at"] == 42.5 for call in bounded_read.await_args_list)
        )
        self.assertTrue(all(upload.file.closed for upload in files))

    async def test_file_count_rejection_closes_every_upload_handle(self) -> None:
        files = [self._file("first.txt"), self._file("second.txt")]
        with patch("services.job_handlers.MAX_JOB_UPLOAD_FILES", 1):
            with self.assertRaises(HTTPException) as raised:
                await _materialize_validated_job_uploads(
                    self._request(deadline=42.5),
                    files,
                )

        self.assertEqual(raised.exception.status_code, 413)
        self.assertTrue(all(upload.file.closed for upload in files))


class JobIdempotencyPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "runtime.sqlite3")
        runtime_state_module.reset_runtime_state_store()

    def tearDown(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        self.tmp_dir.cleanup()

    def _install_store(self) -> SQLiteRuntimeStateStore:
        store = SQLiteRuntimeStateStore(self.db_path)
        runtime_state_module._runtime_state_store = store
        return store

    def test_v2_protocol_constants_validate_and_readiness_is_closed(self) -> None:
        validate_job_protocol_v2_configuration()
        readiness = job_protocol_v2_readiness()
        self.assertEqual(
            set(readiness),
            {
                "ready",
                "protocol_version",
                "timing",
                "result_retention_seconds",
                "tombstone_retention_seconds",
            },
        )
        self.assertTrue(readiness["ready"])
        self.assertEqual(readiness["protocol_version"], "v2")
        self.assertEqual(readiness["timing"]["max_processing_seconds"], 900)
        self.assertEqual(readiness["timing"]["minimum_spool_validity_seconds"], 1800)

    def test_v2_protocol_validation_fails_closed_on_upload_limit_drift(self) -> None:
        with patch("config.runtime.MAX_UPLOAD_SIZE_BYTES", 11 * 1024 * 1024):
            with self.assertRaisesRegex(RuntimeError, "protocol v2 configuration"):
                validate_job_protocol_v2_configuration()
            self.assertFalse(job_protocol_v2_readiness()["ready"])

    def test_v2_protocol_readiness_fails_closed_on_timing_drift(self) -> None:
        for field, value in (
            ("JOB_PROCESSING_TIMEOUT_SECONDS", 901.0),
            ("JOB_SPOOL_TTL_SECONDS", 1799.0),
        ):
            with self.subTest(field=field), patch(f"config.runtime.{field}", value):
                with self.assertRaisesRegex(RuntimeError, "protocol v2 configuration"):
                    validate_job_protocol_v2_configuration()
                self.assertFalse(job_protocol_v2_readiness()["ready"])

    def test_openapi_declares_sanitized_idempotency_protocol_responses(self) -> None:
        schema = create_app().openapi()
        legacy_post = schema["paths"]["/jobs"]["post"]
        legacy_headers = {
            parameter["name"]
            for parameter in legacy_post.get("parameters", [])
            if parameter["in"] == "header"
        }
        self.assertNotIn("X-Job-ID", legacy_headers)
        self.assertNotIn("X-Upload-Intent-Digest", legacy_headers)
        self.assertNotIn("410", legacy_post["responses"])

        post = schema["paths"]["/v2/jobs"]["post"]
        headers = {
            parameter["name"]: parameter
            for parameter in post["parameters"]
            if parameter["in"] == "header"
        }
        self.assertIn("X-Job-ID", headers)
        self.assertIn("X-Upload-Intent-Digest", headers)
        # They intentionally enter the allowlisted handler as optional strings
        # so framework validation can never echo a malformed private value.
        self.assertFalse(headers["X-Job-ID"]["required"])
        self.assertFalse(headers["X-Upload-Intent-Digest"]["required"])
        self.assertTrue({"200", "400", "409", "410", "503"}.issubset(post["responses"]))
        self.assertEqual(
            post["responses"]["200"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/JobStatusV2Response",
        )
        get_responses = schema["paths"]["/v2/jobs/{job_id}"]["get"]["responses"]
        self.assertTrue({"410", "503"}.issubset(get_responses))

    def test_parallel_identical_reservations_create_exactly_one_job(self) -> None:
        payload = asdict(_candidate())

        def reserve_once(_index: int) -> str:
            store = SQLiteRuntimeStateStore(self.db_path)
            try:
                return store.reserve_job(payload, lease_seconds=30).outcome
            finally:
                store._conn.close()

        with ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(executor.map(reserve_once, range(16)))

        self.assertEqual(outcomes.count("owned"), 1)
        self.assertEqual(outcomes.count("pending"), 15)
        with sqlite3.connect(self.db_path) as connection:
            count = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        self.assertEqual(count, 1)

    def test_sqlite_missing_secondary_index_blocks_conflict_and_repairs_exact_replay(self) -> None:
        store = self._install_store()
        original = _candidate(request_id="correlation-original")
        first = store.reserve_job(asdict(original), lease_seconds=30)
        self.assertTrue(
            store.activate_job_reservation(
                dict(first.job_payload or {}),
                reservation_token=str(first.reservation_token),
            )
        )
        index_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        with store._lock:
            store._conn.execute("DELETE FROM kv WHERE key = ?", (index_key,))
            store._conn.commit()

        conflict = store.reserve_job(
            asdict(
                _candidate(
                    job_id="22222222-2222-4222-8222-222222222222",
                    request_id="correlation-original",
                )
            ),
            lease_seconds=30,
        )
        self.assertEqual(conflict.outcome, "conflict")
        self.assertIsNone(store.get_request_job_index("client-a", "correlation-original"))

        replay = store.reserve_job(asdict(original), lease_seconds=30)
        self.assertEqual(replay.outcome, "replay")
        self.assertEqual(
            store.get_request_job_index("client-a", "correlation-original"),
            JOB_ID,
        )
        with sqlite3.connect(self.db_path) as connection:
            live_jobs = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        self.assertEqual(live_jobs, 1)

    def test_two_sqlite_connections_cannot_claim_the_same_queued_job(self) -> None:
        store = self._install_store()
        first = store.reserve_job(asdict(_candidate()), lease_seconds=30)
        self.assertTrue(
            store.activate_job_reservation(
                dict(first.job_payload or {}),
                reservation_token=str(first.reservation_token),
            )
        )
        start = threading.Barrier(2)

        def claim_once(index: int) -> dict | None:
            contender = SQLiteRuntimeStateStore(self.db_path)
            try:
                start.wait(timeout=2)
                return contender.claim_next_job(
                    worker_id=f"worker-{index}",
                    claim_ttl_seconds=60,
                )
            finally:
                contender._conn.close()

        with ThreadPoolExecutor(max_workers=2) as executor:
            claims = list(executor.map(claim_once, range(2)))

        claimed = [claim for claim in claims if claim is not None]
        self.assertEqual(len(claimed), 1)
        self.assertEqual(claimed[0]["status"], "processing")
        self.assertIn(claimed[0]["claimed_by"], {"worker-0", "worker-1"})

    def test_stale_sqlite_owner_cannot_extend_or_release_successor_claim(self) -> None:
        old_store = self._install_store()
        old_store.job_create({**asdict(_candidate()), "status": "queued"})
        old_claim = old_store.claim_next_job(
            worker_id="worker-old",
            claim_ttl_seconds=60,
        )
        expired_claim = dict(old_claim or {})
        expired_claim["claim_expires_at"] = (
            datetime.fromtimestamp(time.time() - 1, tz=timezone.utc)
            .replace(microsecond=0)
            .isoformat()
        )
        old_store.job_update(expired_claim)

        new_store = SQLiteRuntimeStateStore(self.db_path)
        try:
            successor = new_store.claim_next_job(
                worker_id="worker-new",
                claim_ttl_seconds=60,
            )
            self.assertEqual(successor["claimed_by"], "worker-new")
            self.assertFalse(
                old_store.extend_job_claim(
                    job_id=JOB_ID,
                    worker_id="worker-old",
                    claim_ttl_seconds=60,
                )
            )
            old_store.release_job_claim(job_id=JOB_ID, worker_id="worker-old")
            retained = new_store.job_get(JOB_ID)
            self.assertEqual(retained["claimed_by"], "worker-new")
            self.assertIsNotNone(retained["claim_expires_at"])
        finally:
            new_store._conn.close()

    def test_reservation_record_allowlist_drops_filename_and_payload_fields(self) -> None:
        store = self._install_store()
        payload = asdict(_candidate())
        payload["files"] = ["PRIVATE-FILENAME-CANARY.pdf"]
        payload["result"] = {"raw": "PRIVATE-PAYLOAD-CANARY"}
        payload["last_error"] = {"raw": "PRIVATE-ERROR-CANARY"}

        decision = store.reserve_job(payload, lease_seconds=30)
        serialized = json.dumps(decision.job_payload)

        self.assertEqual(decision.job_payload["files"], [])
        self.assertNotIn("PRIVATE-", serialized)
        self.assertEqual(
            set(decision.job_payload),
            {
                "job_id",
                "client_id",
                "request_id",
                "status",
                "created_at",
                "updated_at",
                "files",
                "retry_count",
                "intent_digest",
                "protocol_version",
                "reservation_token",
                "reservation_expires_at",
            },
        )

    def test_lost_202_and_restart_replay_the_same_activated_job(self) -> None:
        store = self._install_store()
        candidate = _candidate()
        first = reserve_job(candidate, lease_seconds=30)
        activated_payload = dict(first.job_payload or {})
        activated_payload["files"] = ["synthetic.txt"]
        activated_payload["spool_path"] = "synthetic:opaque"
        self.assertTrue(
            store.activate_job_reservation(
                activated_payload,
                reservation_token=str(first.reservation_token),
            )
        )

        runtime_state_module.reset_runtime_state_store()
        restarted = self._install_store()
        replay = restarted.reserve_job(asdict(candidate), lease_seconds=30)

        self.assertEqual(replay.outcome, "replay")
        self.assertEqual(replay.job_payload["job_id"], JOB_ID)
        self.assertEqual(replay.job_payload["status"], "queued")

    def test_changed_request_correlation_replays_but_reuse_for_another_job_conflicts(self) -> None:
        store = self._install_store()
        original = _candidate(request_id="correlation-original")
        first = store.reserve_job(asdict(original), lease_seconds=30)
        self.assertTrue(
            store.activate_job_reservation(
                dict(first.job_payload or {}),
                reservation_token=str(first.reservation_token),
            )
        )

        replay = store.reserve_job(
            asdict(_candidate(request_id="correlation-retry")),
            lease_seconds=30,
        )
        self.assertEqual(replay.outcome, "replay")
        self.assertEqual(replay.job_payload["request_id"], "correlation-original")

        conflicting_job = store.reserve_job(
            asdict(
                _candidate(
                    job_id="22222222-2222-4222-8222-222222222222",
                    request_id="correlation-original",
                )
            ),
            lease_seconds=30,
        )
        self.assertEqual(conflicting_job.outcome, "conflict")

        second_job = store.reserve_job(
            asdict(
                _candidate(
                    job_id="33333333-3333-4333-8333-333333333333",
                    request_id="correlation-second-job",
                )
            ),
            lease_seconds=30,
        )
        self.assertEqual(second_job.outcome, "owned")
        cross_index_replay = store.reserve_job(
            asdict(_candidate(request_id="correlation-second-job")),
            lease_seconds=30,
        )
        self.assertEqual(cross_index_replay.outcome, "conflict")

    def test_restart_releases_an_unfinished_reservation_for_same_identity(self) -> None:
        store = self._install_store()
        first = reserve_job(_candidate(), lease_seconds=300)
        self.assertEqual(first.outcome, "owned")
        stale = dict(first.job_payload or {})
        stale["reservation_expires_at"] = time.time() - 1
        store.job_update(stale)

        runtime_state_module.reset_runtime_state_store()
        self._install_store()
        self.assertEqual(reconcile_incomplete_jobs(), 0)
        resumed = reserve_job(_candidate(), lease_seconds=30)

        self.assertEqual(resumed.outcome, "owned")
        self.assertNotEqual(resumed.reservation_token, first.reservation_token)

    def test_process_startup_does_not_revoke_another_workers_live_reservation(self) -> None:
        store = self._install_store()
        first = reserve_job(_candidate(), lease_seconds=300)

        self.assertEqual(reconcile_incomplete_jobs(), 0)
        retained = store.job_get(JOB_ID)
        self.assertEqual(retained["reservation_token"], first.reservation_token)
        self.assertEqual(
            store.reserve_job(asdict(_candidate()), lease_seconds=30).outcome,
            "pending",
        )

    def test_process_startup_does_not_revoke_live_processing_claim_after_restart(self) -> None:
        store = self._install_store()
        live_expiry = (
            datetime.fromtimestamp(time.time() + 300, tz=timezone.utc)
            .replace(microsecond=0)
            .isoformat()
        )
        store.job_create(
            {
                **asdict(_candidate()),
                "status": "processing",
                "claimed_by": "worker-other-process",
                "claim_expires_at": live_expiry,
                "concurrency_token": "live-concurrency-slot",
            }
        )

        runtime_state_module.reset_runtime_state_store()
        restarted = self._install_store()
        self.assertEqual(reconcile_incomplete_jobs(), 0)

        retained = restarted.job_get(JOB_ID)
        self.assertEqual(retained["status"], "processing")
        self.assertEqual(retained["claimed_by"], "worker-other-process")
        self.assertEqual(retained["claim_expires_at"], live_expiry)
        self.assertEqual(retained["concurrency_token"], "live-concurrency-slot")

    def test_unfinished_reservation_is_never_reported_as_an_accepted_job(self) -> None:
        store = self._install_store()
        first = store.reserve_job(asdict(_candidate()), lease_seconds=300)
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": f"/v2/jobs/{JOB_ID}",
                "headers": [],
                "query_string": b"",
                "scheme": "https",
                "server": ("testserver", 443),
                "client": ("127.0.0.1", 1),
            }
        )
        request.state.auth_principal = SimpleNamespace(
            client_id="client-a", scopes=frozenset({"jobs:read"})
        )
        request.state.request_id = JOB_ID

        in_progress = asyncio.run(get_job_handler(request, JOB_ID))
        self.assertEqual(in_progress.status_code, 503)
        self.assertEqual(
            json.loads(in_progress.body)["error"]["code"],
            "job_reservation_in_progress",
        )

        store.release_job_reservation(
            job_id=JOB_ID,
            reservation_token=str(first.reservation_token),
        )
        with self.assertRaises(HTTPException) as unfinished:
            asyncio.run(get_job_handler(request, JOB_ID))
        self.assertEqual(unfinished.exception.status_code, 404)

        resumed = store.reserve_job(asdict(_candidate()), lease_seconds=30)
        self.assertEqual(resumed.outcome, "owned")
        self.assertEqual(resumed.job_payload["job_id"], JOB_ID)

    def test_same_uuid_with_different_intent_or_owner_fails_closed(self) -> None:
        store = self._install_store()
        first = store.reserve_job(asdict(_candidate()), lease_seconds=30)
        self.assertEqual(first.outcome, "owned")

        self.assertEqual(
            store.reserve_job(asdict(_candidate(digest="cd" * 32)), lease_seconds=30).outcome,
            "conflict",
        )
        self.assertEqual(
            store.reserve_job(asdict(_candidate(client_id="client-b")), lease_seconds=30).outcome,
            "conflict",
        )

    def test_terminal_result_purge_leaves_only_minimal_tombstone_and_blocks_recreation(self) -> None:
        store = self._install_store()
        candidate = _candidate()
        first = store.reserve_job(asdict(candidate), lease_seconds=30)
        terminal = dict(first.job_payload or {})
        terminal.update(
            {
                "status": "completed",
                "files": ["SENSITIVE-NAME.pdf"],
                "result": {"raw_ocr_text": "SENSITIVE OCR"},
                "completed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "reservation_token": None,
                "reservation_expires_at": None,
            }
        )
        store.job_update(terminal)

        tombstone_before_purge = store.job_get_tombstone(JOB_ID)
        self.assertIsNotNone(tombstone_before_purge)
        self.assertEqual(
            set(tombstone_before_purge),
            {
                "job_id",
                "client_id",
                "request_id",
                "intent_digest",
                "status",
                "created_at",
                "terminal_at",
                "result_expires_at",
                "tombstone_expires_at",
                "protocol_version",
            },
        )
        self.assertNotIn("SENSITIVE", json.dumps(tombstone_before_purge))

        with sqlite3.connect(self.db_path) as connection:
            connection.execute("UPDATE jobs SET expires_at = ? WHERE job_id = ?", (time.time() - 1, JOB_ID))
            connection.commit()
        store.purge_expired()

        self.assertIsNone(store.job_get(JOB_ID))
        tombstone = store.job_get_tombstone(JOB_ID)
        self.assertEqual(tombstone["status"], "completed")
        replay = store.reserve_job(asdict(candidate), lease_seconds=30)
        self.assertEqual(replay.outcome, "expired")
        self.assertEqual(replay.tombstone["job_id"], JOB_ID)
        conflict = store.reserve_job(asdict(_candidate(digest="cd" * 32)), lease_seconds=30)
        self.assertEqual(conflict.outcome, "conflict")

    def test_identity_can_be_reserved_once_again_after_result_and_tombstone_purge(self) -> None:
        store = self._install_store()
        candidate = _candidate()
        first = store.reserve_job(asdict(candidate), lease_seconds=30)
        terminal = dict(first.job_payload or {})
        terminal.update(
            {
                "status": "failed",
                "failed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
        )
        store.job_update(terminal)

        expired_at = time.time() - 1
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("UPDATE jobs SET expires_at = ?", (expired_at,))
            connection.execute("UPDATE job_tombstones SET expires_at = ?", (expired_at,))
            connection.execute("UPDATE kv SET expires_at = ?", (expired_at,))
            connection.commit()
        store.purge_expired()
        self.assertIsNone(store.job_get(JOB_ID))
        self.assertIsNone(store.job_get_tombstone(JOB_ID))

        def reserve_once(_index: int) -> str:
            contender = SQLiteRuntimeStateStore(self.db_path)
            try:
                return contender.reserve_job(asdict(candidate), lease_seconds=30).outcome
            finally:
                contender._conn.close()

        with ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(executor.map(reserve_once, range(12)))

        self.assertEqual(outcomes.count("owned"), 1)
        self.assertEqual(outcomes.count("pending"), 11)

    def test_terminal_owner_cas_rejects_stale_worker_and_accepts_current_owner(self) -> None:
        store = self._install_store()
        store.job_create({**asdict(_candidate()), "status": "queued"})
        claimed = store.claim_next_job(worker_id="worker-current", claim_ttl_seconds=60)
        self.assertIsNotNone(claimed)
        terminal = {
            **dict(claimed or {}),
            "status": "failed",
            "failed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "files": ["PRIVATE-FILENAME-CANARY.pdf"],
        }

        self.assertFalse(
            store.job_update_terminal_if_claim_owner(
                terminal,
                worker_id="worker-stale",
            )
        )
        self.assertEqual(store.job_get(JOB_ID)["status"], "processing")
        self.assertTrue(
            store.job_update_terminal_if_claim_owner(
                terminal,
                worker_id="worker-current",
            )
        )
        self.assertEqual(store.job_get(JOB_ID)["status"], "failed")
        self.assertNotIn("PRIVATE-FILENAME-CANARY", json.dumps(store.job_get_tombstone(JOB_ID)))

    def test_repeated_terminal_update_keeps_original_terminal_and_tombstone_expiry(self) -> None:
        store = self._install_store()
        job = _candidate()
        job.status = "queued"
        store.job_create(asdict(job))
        result = {
            "document_result_type": "identity",
            "identity_result": {"holders": [{"name": "Synthetic Holder"}]},
        }
        first_terminal = datetime.now(timezone.utc).replace(microsecond=0)
        first_terminal_at = first_terminal.isoformat()
        later_update_at = (first_terminal + timedelta(minutes=5)).isoformat()
        with patch("services.job_service.utc_now_iso", return_value=first_terminal_at):
            update_job(job, status="completed", result=result)
        first_tombstone = store.job_get_tombstone(JOB_ID)

        with patch("services.job_service.utc_now_iso", return_value=later_update_at):
            update_job(job, status="completed", result=result)
        repeated_tombstone = store.job_get_tombstone(JOB_ID)

        self.assertEqual(job.completed_at, first_terminal_at)
        self.assertEqual(repeated_tombstone["terminal_at"], first_tombstone["terminal_at"])
        self.assertEqual(
            repeated_tombstone["result_expires_at"],
            first_tombstone["result_expires_at"],
        )
        self.assertEqual(
            repeated_tombstone["tombstone_expires_at"],
            first_tombstone["tombstone_expires_at"],
        )

    def test_legacy_terminal_row_never_gains_a_v2_tombstone_during_write_or_backfill(self) -> None:
        store = self._install_store()
        terminal_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        legacy = {
            **asdict(_candidate()),
            "protocol_version": None,
            "intent_digest": None,
            "status": "failed",
            "failed_at": terminal_at,
        }

        store.job_create(legacy)
        self.assertIsNone(store.job_get_tombstone(JOB_ID))

        runtime_state_module.reset_runtime_state_store()
        restarted = self._install_store()
        self.assertEqual(restarted.job_get(JOB_ID)["protocol_version"], None)
        self.assertIsNone(restarted.job_get_tombstone(JOB_ID))

    def test_job_delete_rejects_v2_without_mutating_rows_ttls_or_leaving_a_lock(self) -> None:
        store = self._install_store()
        terminal = {
            **asdict(_candidate()),
            "status": "completed",
            "completed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "result": {"synthetic": True},
        }
        store.job_create(terminal)
        index_key = store._ns(
            store._request_index_key(terminal["client_id"], terminal["request_id"])
        )

        def stored_rows() -> tuple[tuple | None, tuple | None, tuple | None]:
            with sqlite3.connect(self.db_path) as connection:
                return (
                    connection.execute(
                        "SELECT payload_json, expires_at FROM jobs WHERE job_id = ?",
                        (JOB_ID,),
                    ).fetchone(),
                    connection.execute(
                        "SELECT value_json, expires_at FROM kv WHERE key = ?",
                        (index_key,),
                    ).fetchone(),
                    connection.execute(
                        "SELECT payload_json, expires_at FROM job_tombstones WHERE job_id = ?",
                        (JOB_ID,),
                    ).fetchone(),
                )

        before = stored_rows()
        self.assertTrue(all(row is not None for row in before))
        with self.assertRaises(JobProtocolConflictError):
            store.job_delete(JOB_ID)

        self.assertFalse(store._conn.in_transaction)
        self.assertEqual(stored_rows(), before)
        with sqlite3.connect(self.db_path, timeout=0.1) as second_connection:
            second_connection.execute("BEGIN IMMEDIATE")
            second_connection.rollback()

    def test_job_delete_preserves_normal_legacy_refresh_semantics(self) -> None:
        store = self._install_store()
        legacy = {
            **asdict(_candidate()),
            "protocol_version": None,
            "intent_digest": None,
            "status": "completed",
            "completed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
        store.job_create(legacy)
        index_key = store._ns(
            store._request_index_key(legacy["client_id"], legacy["request_id"])
        )

        store.job_delete(JOB_ID)

        with sqlite3.connect(self.db_path) as connection:
            self.assertIsNone(
                connection.execute(
                    "SELECT 1 FROM jobs WHERE job_id = ?", (JOB_ID,)
                ).fetchone()
            )
            self.assertIsNone(
                connection.execute(
                    "SELECT 1 FROM kv WHERE key = ?", (index_key,)
                ).fetchone()
            )
        self.assertIsNone(store.job_get_tombstone(JOB_ID))

    def test_tombstone_window_exceeds_full_client_replay_window_and_result_ttls_stay_fixed(self) -> None:
        self.assertGreaterEqual(
            JOB_TOMBSTONE_TTL_SECONDS,
            JOB_CLIENT_REPLAY_WINDOW_SECONDS + JOB_TOMBSTONE_OPERATIONAL_RESERVE_SECONDS,
        )
        self.assertEqual(JOB_V2_RETENTION_COMPLETED_SECONDS, 900)
        self.assertEqual(JOB_V2_RETENTION_FAILED_SECONDS, 300)
        self.assertEqual(JOB_V2_RETENTION_TIMED_OUT_SECONDS, 300)

    def test_each_terminal_status_uses_unchanged_result_ttl_and_two_hour_tombstone(self) -> None:
        store = self._install_store()
        cases = (
            ("completed", JOB_V2_RETENTION_COMPLETED_SECONDS),
            ("failed", JOB_V2_RETENTION_FAILED_SECONDS),
            ("timed_out", JOB_V2_RETENTION_TIMED_OUT_SECONDS),
            ("interrupted", JOB_V2_RETENTION_FAILED_SECONDS),
        )
        for index, (status, result_ttl) in enumerate(cases, start=1):
            with self.subTest(status=status):
                job_id = f"11111111-1111-4111-8111-{index:012d}"
                first = store.reserve_job(
                    asdict(_candidate(job_id=job_id)),
                    lease_seconds=30,
                )
                terminal_at = datetime.now(timezone.utc).replace(microsecond=0)
                terminal = dict(first.job_payload or {})
                terminal["status"] = status
                terminal["completed_at" if status == "completed" else "failed_at"] = (
                    terminal_at.isoformat()
                )
                store.job_update(terminal)

                with sqlite3.connect(self.db_path) as connection:
                    live_expiry = connection.execute(
                        "SELECT expires_at FROM jobs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()[0]
                tombstone = store.job_get_tombstone(job_id)
                self.assertAlmostEqual(
                    live_expiry - terminal_at.timestamp(),
                    result_ttl,
                    delta=0.01,
                )
                self.assertEqual(tombstone["status"], status)
                self.assertAlmostEqual(
                    datetime.fromisoformat(tombstone["tombstone_expires_at"]).timestamp()
                    - terminal_at.timestamp(),
                    JOB_TOMBSTONE_TTL_SECONDS,
                    delta=0.01,
                )

    def test_malformed_tombstone_never_invents_a_terminal_status(self) -> None:
        with self.assertRaises(HTTPException) as malformed:
            _tombstone_response(
                {
                    "job_id": JOB_ID,
                    "request_id": JOB_ID,
                    "status": "corrupt",
                },
                JOB_ID,
            )
        self.assertEqual(malformed.exception.status_code, 503)

    def test_410_contract_uses_original_identity_and_exact_v2_lifetimes(self) -> None:
        terminal_at = datetime(2026, 9, 5, 10, 0, tzinfo=timezone.utc)
        response = _tombstone_response(
            {
                "job_id": JOB_ID,
                "client_id": "client-a",
                "request_id": "original-correlation",
                "intent_digest": DIGEST,
                "status": "completed",
                "created_at": "2026-09-05T09:00:00+00:00",
                "terminal_at": terminal_at.isoformat(),
                "result_expires_at": (
                    terminal_at + timedelta(seconds=JOB_V2_RETENTION_COMPLETED_SECONDS)
                ).isoformat(),
                "tombstone_expires_at": (
                    terminal_at + timedelta(seconds=JOB_TOMBSTONE_TTL_SECONDS)
                ).isoformat(),
                "protocol_version": "v2",
            },
            "current-get-correlation",
        )

        payload = json.loads(response.body)
        self.assertEqual(response.status_code, 410)
        self.assertEqual(
            set(payload),
            {
                "job_id",
                "request_id",
                "status",
                "terminal_at",
                "result_expires_at",
                "tombstone_expires_at",
                "protocol_version",
                "error",
            },
        )
        self.assertEqual(payload["request_id"], "original-correlation")
        self.assertEqual(
            set(payload["error"]),
            {"code", "message", "request_id", "retryable"},
        )
        self.assertEqual(payload["error"]["request_id"], "original-correlation")
        self.assertEqual(response.headers["x-request-id"], "current-get-correlation")
        self.assertNotIn("client_id", payload)
        self.assertNotIn("intent_digest", payload)

    def test_backend_recomputes_the_exact_ordered_v1_intent_digest(self) -> None:
        payloads = [
            UploadedFilePayload("a.txt", "text/plain", b"alpha"),
            UploadedFilePayload("b.json", "application/json", b"{}"),
        ]
        manifest = {
            "version": 1,
            "files": [
                {
                    "index": index,
                    "name": payload.filename,
                    "size": len(payload.raw),
                    "type": payload.content_type,
                    "sha256": hashlib.sha256(payload.raw).hexdigest(),
                }
                for index, payload in enumerate(payloads)
            ],
        }
        expected = hashlib.sha256(
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(_compute_upload_intent_digest(payloads), expected)

    def test_get_distinguishes_never_created_from_owned_expired_result(self) -> None:
        store = self._install_store()
        candidate = _candidate()
        first = store.reserve_job(asdict(candidate), lease_seconds=30)
        terminal = dict(first.job_payload or {})
        terminal.update(
            {
                "status": "failed",
                "files": ["private.pdf"],
                "last_error": {"details": "private"},
                "failed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
        )
        store.job_update(terminal)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("UPDATE jobs SET expires_at = ? WHERE job_id = ?", (time.time() - 1, JOB_ID))
            connection.commit()
        store.purge_expired()

        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": f"/v2/jobs/{JOB_ID}",
                "headers": [],
                "query_string": b"",
                "scheme": "https",
                "server": ("testserver", 443),
                "client": ("127.0.0.1", 1),
            }
        )
        request.state.auth_principal = SimpleNamespace(
            client_id="client-a", scopes=frozenset({"jobs:read"})
        )
        request.state.request_id = "correlation-1"
        expired = asyncio.run(get_job_handler(request, JOB_ID))
        self.assertEqual(expired.status_code, 410)
        body = json.loads(expired.body)
        self.assertEqual(
            set(body),
            {
                "job_id",
                "request_id",
                "status",
                "terminal_at",
                "result_expires_at",
                "tombstone_expires_at",
                "protocol_version",
                "error",
            },
        )
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["protocol_version"], "v2")
        self.assertEqual(body["request_id"], candidate.request_id)
        self.assertEqual(body["error"]["request_id"], candidate.request_id)
        self.assertEqual(body["error"]["code"], "job_result_expired")
        self.assertNotIn("private", json.dumps(body).lower())

        foreign_request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": f"/v2/jobs/{JOB_ID}",
                "headers": [],
                "query_string": b"",
                "scheme": "https",
                "server": ("testserver", 443),
                "client": ("127.0.0.1", 2),
            }
        )
        foreign_request.state.auth_principal = SimpleNamespace(
            client_id="client-b", scopes=frozenset({"jobs:read"})
        )
        foreign_request.state.request_id = "correlation-2"
        with self.assertRaises(HTTPException) as forbidden:
            asyncio.run(get_job_handler(foreign_request, JOB_ID))
        self.assertEqual(forbidden.exception.status_code, 403)

        with self.assertRaises(HTTPException) as never_created:
            asyncio.run(
                get_job_handler(request, "22222222-2222-4222-8222-222222222222")
            )
        self.assertEqual(never_created.exception.status_code, 404)

    def test_identical_post_after_result_purge_returns_the_terminal_tombstone(self) -> None:
        store = self._install_store()
        replay_raw = b"synthetic replay body"
        replay_filename = "replay.txt"
        replay_content_type = "text/plain"
        replay_digest = _compute_upload_intent_digest(
            [
                UploadedFilePayload(
                    replay_filename,
                    replay_content_type,
                    replay_raw,
                )
            ]
        )
        candidate = _candidate(digest=replay_digest)
        first = store.reserve_job(asdict(candidate), lease_seconds=30)
        terminal = dict(first.job_payload or {})
        terminal.update(
            {
                "status": "interrupted",
                "failed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
        )
        store.job_update(terminal)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "UPDATE jobs SET expires_at = ? WHERE job_id = ?",
                (time.time() - 1, JOB_ID),
            )
            connection.commit()
        store.purge_expired()

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v2/jobs",
                "headers": [],
                "query_string": b"",
                "scheme": "https",
                "server": ("testserver", 443),
                "client": ("127.0.0.1", 1),
            }
        )
        request.state.auth_principal = SimpleNamespace(
            client_id="client-a", scopes=frozenset({"jobs:create"})
        )
        request.state.request_id = JOB_ID
        mismatch = asyncio.run(
            create_job_handler(
                request,
                [
                    UploadFile(
                        file=BytesIO(b"different replay body"),
                        filename=replay_filename,
                        headers=Headers({"content-type": replay_content_type}),
                    )
                ],
                job_id=JOB_ID,
                intent_digest=replay_digest,
            )
        )
        self.assertEqual(mismatch.status_code, 409)
        self.assertEqual(json.loads(mismatch.body)["error"]["code"], "idempotency_conflict")
        self.assertNotIn("different replay body", mismatch.body.decode("utf-8"))

        replay = asyncio.run(
            create_job_handler(
                request,
                [
                    UploadFile(
                        file=BytesIO(replay_raw),
                        filename=replay_filename,
                        headers=Headers({"content-type": replay_content_type}),
                    )
                ],
                job_id=JOB_ID,
                intent_digest=replay_digest,
            )
        )
        body = json.loads(replay.body)
        self.assertEqual(replay.status_code, 410)
        self.assertEqual(body["job_id"], JOB_ID)
        self.assertEqual(body["status"], "interrupted")
        self.assertEqual(body["error"]["code"], "job_result_expired")
        self.assertNotIn(replay_filename, replay.body.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
