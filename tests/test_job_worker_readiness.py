"""Executable readiness and traffic-independent worker housekeeping tests."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import multiprocessing
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import time
from typing import Any
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from api.app_factory import create_app
from config.runtime import (
    JOB_PROCESSING_TIMEOUT_SECONDS,
    JOB_SPOOL_SWEEP_INTERVAL_SECONDS,
    JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS,
    UploadedFilePayload,
    auth_client_ctx,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
    registry_job_id_ctx,
    validate_job_runtime_configuration,
)
from api.runtime import validate_runtime_configuration
from domain import logging_utils
from services import job_spool_service as spool_module
from services import job_worker_readiness as readiness_module
from services import operations_service as operations_module
from services import runtime_state_store as runtime_state_module
from services.auth_service import reset_auth_runtime_state
from services.job_service import claim_next_job
from services.job_worker import (
    _job_worker_loop,
    _log_worker_heartbeat,
    _process_claimed_job,
    _run_worker_housekeeping_sync,
)
from services.job_worker_readiness import (
    get_job_worker_readiness_snapshot,
    record_job_worker_heartbeat,
    record_job_worker_housekeeping,
)
from services.runtime_state_store import SQLiteRuntimeStateStore


REPO_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_MARKER = "SYNTHETIC-PRIVATE-WORKER-CANARY"


def _spawn_ignoring_worker_extractor(payloads):
    marker_root = Path(payloads[0].filename)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (marker_root / "worker-child-pid").write_text(str(os.getpid()), encoding="ascii")
    time.sleep(30)
    (marker_root / "worker-child-late-write").write_text(
        PRIVATE_MARKER,
        encoding="utf-8",
    )
    return {"unexpected": True}


def _synthetic_v2_extractor(_payloads):
    provenance = {
        "source_document_id": "document_0001",
        "source_file": "synthetic.txt",
        "page": 1,
        "evidence_text": "synthetic source assertion",
        "extraction_method": "deterministic_parser",
    }
    corporate_result = {
        "entities": [
            {
                "id": "entity-1",
                "type": "company",
                "name": "Synthetic GmbH",
                "canonical_name": "synthetic gmbh",
                **provenance,
                "evidence_references": [dict(provenance)],
            }
        ],
        "relationships": [],
        "ubo_analysis": {
            "target_entity": None,
            "ubo_list": [],
            "ownership_ubos": [],
            "foundation_ubos": [],
            "control_ubos": [],
            "fallback_ubos": [],
            "chains": [],
            "notes": [],
            "unresolved_ambiguities": [],
        },
    }
    return {
        **corporate_result,
        "document_result_type": "corporate",
        "corporate_result": corporate_result,
    }


def _v2_headers(*, request_id: str, job_id: str, raw: bytes) -> dict[str, str]:
    manifest = {
        "version": 1,
        "files": [
            {
                "index": 0,
                "name": "synthetic.txt",
                "size": len(raw),
                "type": "text/plain",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        ],
    }
    digest = hashlib.sha256(
        json.dumps(
            manifest,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "X-API-Key": "synthetic-test-secret",
        "X-Request-ID": request_id,
        "X-Job-ID": job_id,
        "X-Upload-Intent-Digest": digest,
    }


class WorkerReadinessTests(unittest.TestCase):
    def test_import_graph_is_neutral_in_both_orders(self) -> None:
        for source in (
            "import services.job_worker; import services.job_handlers",
            "import services.job_handlers; import services.job_worker",
        ):
            completed = subprocess.run(
                [sys.executable, "-c", source],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

    @unittest.skipUnless(hasattr(signal, "SIGTERM"), "requires POSIX signals")
    def test_real_forever_entrypoint_heartbeats_offline_and_sigterm_exits_zero(self) -> None:
        with TemporaryDirectory() as temporary_root:
            root = Path(temporary_root)
            bootstrap_root = root / "network-guard"
            bootstrap_root.mkdir()
            network_audit = root / "network-attempts"
            (bootstrap_root / "sitecustomize.py").write_text(
                "import socket\n"
                f"_AUDIT_PATH = {str(network_audit)!r}\n"
                "def _blocked(*_args, **_kwargs):\n"
                "    with open(_AUDIT_PATH, 'a', encoding='ascii') as audit:\n"
                "        audit.write('blocked\\n')\n"
                "    raise OSError('network disabled by worker entrypoint test')\n"
                "class _BlockedSocket(socket.socket):\n"
                "    def connect(self, *_args, **_kwargs): return _blocked()\n"
                "    def connect_ex(self, *_args, **_kwargs): return _blocked()\n"
                "    def sendto(self, *_args, **_kwargs): return _blocked()\n"
                "socket.socket = _BlockedSocket\n"
                "socket.create_connection = _blocked\n"
                "socket.getaddrinfo = _blocked\n",
                encoding="utf-8",
            )
            runtime_path = root / "runtime.sqlite3"
            runtime_namespace = "kyclarity-worker-entry-test"
            environment = dict(os.environ)
            environment.update(
                {
                    "ENV": "local",
                    "RENDER": "false",
                    "JOB_WORKER_MODE": "external",
                    "JOB_WORKER_POLL_SECONDS": "0.05",
                    "JOB_WORKER_HEARTBEAT_SECONDS": "1",
                    "RUNTIME_STATE_BACKEND": "sqlite",
                    "RUNTIME_STATE_NAMESPACE": runtime_namespace,
                    "RUNTIME_STATE_SQLITE_PATH": str(runtime_path),
                    "RUNTIME_STATE_REDIS_URL": "",
                    "JOB_SPOOL_BACKEND": "sqlite",
                    "JOB_SPOOL_SQLITE_PATH": str(root / "spool.sqlite3"),
                    "JOB_SPOOL_REDIS_URL": "",
                    "REDIS_URL": "",
                    "OPENAI_API_KEY": "synthetic-network-disabled",
                    "PYTHONPYCACHEPREFIX": str(root / "pycache"),
                    "PYTHONPATH": os.pathsep.join(
                        filter(
                            None,
                            (str(bootstrap_root), environment.get("PYTHONPATH", "")),
                        )
                    ),
                }
            )
            process = subprocess.Popen(
                [sys.executable, "scripts/run_job_worker.py"],
                cwd=REPO_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                heartbeat_seen = False
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline and process.poll() is None:
                    if runtime_path.exists():
                        try:
                            with sqlite3.connect(runtime_path) as connection:
                                heartbeat_seen = connection.execute(
                                    "SELECT COUNT(*) FROM kv WHERE key = ?",
                                    (f"{runtime_namespace}:job_worker:heartbeat:v1",),
                                ).fetchone()[0] == 1
                        except sqlite3.Error:
                            heartbeat_seen = False
                    if heartbeat_seen:
                        break
                    time.sleep(0.05)
                self.assertTrue(heartbeat_seen, "external worker never published readiness")
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)

            self.assertEqual(process.returncode, 0, stderr)
            self.assertIn("Started dedicated job worker", stderr)
            self.assertIn("Stopped dedicated job worker", stderr)
            self.assertFalse(network_audit.exists(), "worker attempted live network access")
            self.assertNotIn(PRIVATE_MARKER, stdout + stderr)

    def test_production_requires_external_worker_and_explicit_shared_redis(self) -> None:
        unsafe = {
            "ENV": "production",
            "RENDER": "false",
            "JOB_WORKER_ENABLED": "true",
            "JOB_WORKER_MODE": "embedded",
            "RUNTIME_STATE_BACKEND": "sqlite",
            "RUNTIME_STATE_REDIS_URL": "",
            "JOB_SPOOL_BACKEND": "filesystem",
            "JOB_SPOOL_REDIS_URL": "",
            "REDIS_URL": "",
        }
        with patch.dict(os.environ, unsafe, clear=False), self.assertRaises(RuntimeError):
            validate_job_runtime_configuration()

        safe = {
            **unsafe,
            "JOB_WORKER_MODE": "external",
            "RUNTIME_STATE_BACKEND": "redis",
            "RUNTIME_STATE_REDIS_URL": "redis://runtime.invalid/0",
            "JOB_SPOOL_BACKEND": "redis",
            "JOB_SPOOL_REDIS_URL": "redis://spool.invalid/1",
            "JOB_PROCESSING_TIMEOUT_SECONDS": "100",
            "JOB_CLAIM_EXPIRY_RESERVE_SECONDS": "20",
            "JOB_CLAIM_TTL_SECONDS": "130",
            "JOB_CLAIM_HEARTBEAT_SECONDS": "10",
            "JOB_SPOOL_EXPIRY_RESERVE_SECONDS": "60",
            "JOB_SPOOL_TTL_SECONDS": "1800",
            "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS": "2",
            "REDIS_SOCKET_TIMEOUT_SECONDS": "5",
            "JOB_WORKER_STORE_IO_TIMEOUT_SECONDS": "10",
        }
        with patch.dict(os.environ, safe, clear=False):
            validate_job_runtime_configuration(worker_process=True)

        invalid_cases = (
            {"JOB_CLAIM_HEARTBEAT_SECONDS": "130"},
            {"JOB_CLAIM_TTL_SECONDS": "119"},
            {"JOB_SPOOL_TTL_SECONDS": "160"},
            {"JOB_CLAIM_HEARTBEAT_SECONDS": "nan"},
            {
                "JOB_PROCESSING_TIMEOUT_SECONDS": "901",
                "JOB_CLAIM_TTL_SECONDS": "950",
                "JOB_SPOOL_TTL_SECONDS": "1800",
            },
            {"JOB_SPOOL_TTL_SECONDS": "1799"},
            {"REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS": "0"},
            {"REDIS_SOCKET_TIMEOUT_SECONDS": "inf"},
            {
                "REDIS_SOCKET_TIMEOUT_SECONDS": "11",
                "JOB_WORKER_STORE_IO_TIMEOUT_SECONDS": "10",
            },
            {
                "JOB_CLAIM_TTL_SECONDS": "130",
                "JOB_CLAIM_HEARTBEAT_SECONDS": "125",
                "JOB_WORKER_STORE_IO_TIMEOUT_SECONDS": "10",
            },
        )
        for invalid in invalid_cases:
            with self.subTest(invalid=invalid), patch.dict(
                os.environ,
                {**safe, **invalid},
                clear=False,
            ), self.assertRaises(RuntimeError):
                validate_job_runtime_configuration(worker_process=True)

        self.assertGreaterEqual(
            JOB_WORKER_HOUSEKEEPING_MAX_AGE_SECONDS,
            JOB_PROCESSING_TIMEOUT_SECONDS + (2 * JOB_SPOOL_SWEEP_INTERVAL_SECONDS),
        )

    def test_api_startup_fails_closed_on_production_v2_timing_mismatch(self) -> None:
        production = {
            "ENV": "production",
            "RENDER": "false",
            "JOB_WORKER_ENABLED": "true",
            "JOB_WORKER_MODE": "external",
            "RUNTIME_STATE_BACKEND": "redis",
            "RUNTIME_STATE_REDIS_URL": "redis://runtime.invalid/0",
            "JOB_SPOOL_BACKEND": "redis",
            "JOB_SPOOL_REDIS_URL": "redis://spool.invalid/1",
            "JOB_PROCESSING_TIMEOUT_SECONDS": "901",
            "JOB_CLAIM_EXPIRY_RESERVE_SECONDS": "20",
            "JOB_CLAIM_TTL_SECONDS": "950",
            "JOB_CLAIM_HEARTBEAT_SECONDS": "10",
            "JOB_SPOOL_EXPIRY_RESERVE_SECONDS": "60",
            "JOB_SPOOL_TTL_SECONDS": "1800",
        }
        with patch.dict(os.environ, production, clear=False), self.assertRaisesRegex(
            RuntimeError,
            "protocol v2 configuration",
        ):
            # Job validation is the first startup gate, before any Redis or
            # provider is contacted.
            validate_runtime_configuration()

    def test_shared_heartbeat_snapshot_is_closed_and_ages_to_stale(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_WORKER_ENABLED": "true", "JOB_WORKER_MODE": "external"},
            clear=False,
        ):
            store = SQLiteRuntimeStateStore(str(Path(temporary_root) / "runtime.sqlite3"))
            runtime_state_module._runtime_state_store = store
            try:
                record_job_worker_heartbeat(now=100.0)

                ready = get_job_worker_readiness_snapshot(now=101.0)
                stale = get_job_worker_readiness_snapshot(
                    now=100.0 + readiness_module.JOB_WORKER_HEARTBEAT_MAX_AGE_SECONDS + 1.0
                )

                self.assertEqual(
                    set(ready),
                    {"configured", "active", "age_seconds", "status"},
                )
                self.assertEqual(ready, {
                    "configured": True,
                    "active": True,
                    "age_seconds": 1.0,
                    "status": "ready",
                })
                self.assertFalse(stale["active"])
                self.assertEqual(stale["status"], "stale")
                self.assertNotIn(PRIVATE_MARKER, json.dumps(ready))
            finally:
                runtime_state_module.reset_runtime_state_store()

    def test_worker_heartbeat_clears_inherited_sensitive_context(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging_utils.JsonFormatter())
        tokens = (
            request_id_ctx.set(PRIVATE_MARKER),
            request_method_ctx.set(PRIVATE_MARKER),
            request_path_ctx.set(PRIVATE_MARKER),
            registry_job_id_ctx.set(PRIVATE_MARKER),
            auth_client_ctx.set(PRIVATE_MARKER),
        )
        try:
            with patch.object(logging_utils.logger, "handlers", [handler]):
                _log_worker_heartbeat(mode="external")
        finally:
            auth_client_ctx.reset(tokens[4])
            registry_job_id_ctx.reset(tokens[3])
            request_path_ctx.reset(tokens[2])
            request_method_ctx.reset(tokens[1])
            request_id_ctx.reset(tokens[0])

        serialized = stream.getvalue()
        self.assertNotIn(PRIVATE_MARKER, serialized)
        record = json.loads(serialized)
        self.assertEqual(record["request_id"], "-")
        self.assertEqual(record["client_id"], "-")
        self.assertEqual(record["message"], "Job worker heartbeat")

    def test_json_log_boundary_never_serializes_request_client_or_job_uuid(self) -> None:
        request_uuid = "1f825132-9096-4f1a-9f5f-60fbcc33e557"
        client_uuid = "24e88f80-5c78-4f2a-a4bf-eb0d9d483caf"
        job_uuid = "ca3cb6e6-5b66-40d2-9e3d-0244dafbce85"
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging_utils.JsonFormatter())
        tokens = (
            request_id_ctx.set(request_uuid),
            request_method_ctx.set("GET"),
            request_path_ctx.set(f"/v2/jobs/{job_uuid}"),
            registry_job_id_ctx.set(job_uuid),
            auth_client_ctx.set(client_uuid),
        )
        try:
            with patch.object(logging_utils.logger, "handlers", [handler]):
                logging_utils.log_event(
                    logging.WARNING,
                    f"Rejected job {job_uuid} for client {client_uuid}",
                    step="authz",
                    status="failed",
                    details={
                        "job_id": job_uuid,
                        "request_id": request_uuid,
                        "client_id": client_uuid,
                        "nested": {"worker_id": job_uuid},
                    },
                )
        finally:
            auth_client_ctx.reset(tokens[4])
            registry_job_id_ctx.reset(tokens[3])
            request_path_ctx.reset(tokens[2])
            request_method_ctx.reset(tokens[1])
            request_id_ctx.reset(tokens[0])

        serialized = stream.getvalue()
        for identifier in (request_uuid, client_uuid, job_uuid):
            self.assertNotIn(identifier, serialized)
        record = json.loads(serialized)
        self.assertEqual(record["request_id"], "-")
        self.assertEqual(record["client_id"], "-")
        self.assertEqual(record["route"], "/v2/jobs/{job_id}")
        self.assertEqual(record["details"]["job_id"], "[redacted]")
        self.assertEqual(record["details"]["nested"]["worker_id"], "[redacted]")


class WorkerHousekeepingTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        spool_module.reset_job_spool_store()

    def tearDown(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        spool_module.reset_job_spool_store()

    def test_housekeeping_physically_purges_sqlite_without_api_request(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {
                "JOB_SPOOL_BACKEND": "sqlite",
                "JOB_SPOOL_SQLITE_PATH": str(Path(temporary_root) / "spool.sqlite3"),
                "JOB_SPOOL_TTL_SECONDS": "1",
            },
            clear=False,
        ):
            runtime_path = str(Path(temporary_root) / "runtime.sqlite3")
            store = SQLiteRuntimeStateStore(runtime_path)
            runtime_state_module._runtime_state_store = store
            expired_payload = json.dumps(
                {
                    "job_id": "expired-job",
                    "client_id": "synthetic-client",
                    "request_id": "synthetic-request",
                    "intent_digest": "ab" * 32,
                    "status": "completed",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "completed_at": "2026-01-01T00:00:00+00:00",
                    "files": [],
                }
            )
            with store._lock:
                store._conn.execute(
                    "INSERT INTO jobs (job_id, client_id, request_id, status, payload_json, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        "expired-job",
                        "synthetic-client",
                        "synthetic-request",
                        "completed",
                        expired_payload,
                        1.0,
                    ),
                )
                store._conn.execute(
                    "INSERT INTO job_tombstones (job_id, client_id, request_id, payload_json, expires_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        "expired-job",
                        "synthetic-client",
                        "synthetic-request",
                        expired_payload,
                        1.0,
                    ),
                )
                store._conn.commit()

            with patch("services.job_spool_service.time.time", return_value=1.0):
                spool_module.create_job_spool(
                    "expired-spool",
                    [],
                )
            _run_worker_housekeeping_sync()

            with sqlite3.connect(runtime_path) as connection:
                job_count = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                tombstone_count = connection.execute(
                    "SELECT COUNT(*) FROM job_tombstones"
                ).fetchone()[0]
            spool_store = spool_module.get_job_spool_store()
            spool_count = spool_store._conn.execute(
                "SELECT COUNT(*) FROM job_spool"
            ).fetchone()[0]
            self.assertEqual((job_count, tombstone_count, spool_count), (0, 0, 0))


class WorkerReadinessAggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        self.temporary_root = TemporaryDirectory()
        runtime_state_module._runtime_state_store = SQLiteRuntimeStateStore(
            str(Path(self.temporary_root.name) / "runtime.sqlite3")
        )

    def tearDown(self) -> None:
        runtime_state_module.reset_runtime_state_store()
        self.temporary_root.cleanup()

    def _worker_at(self, now: float) -> dict[str, Any]:
        with patch.dict(
            os.environ,
            {"JOB_WORKER_ENABLED": "true", "JOB_WORKER_MODE": "external"},
            clear=False,
        ):
            return get_job_worker_readiness_snapshot(now=now)

    def _health_at(self, now: float) -> dict[str, Any]:
        with patch.dict(
            os.environ,
            {
                "JOB_WORKER_ENABLED": "true",
                "JOB_WORKER_MODE": "external",
                "OPENAI_API_KEY": "synthetic-readiness-key",
            },
            clear=False,
        ), patch.object(
            readiness_module.time,
            "time",
            return_value=now,
        ), patch.object(
            operations_module,
            "upstream_health_state",
            {"openai": {"reachable": True, "consecutive_failures": 0}},
        ), patch.object(
            operations_module,
            "job_protocol_v2_readiness",
            return_value={"ready": True},
        ), patch.object(
            operations_module,
            "get_auth_observability_snapshot",
            return_value={},
        ):
            return operations_module.upstream_health()

    def test_active_worker_and_completed_housekeeping_are_ready(self) -> None:
        record_job_worker_heartbeat(now=100.0)
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=True,
            now=100.0,
        )

        health = self._health_at(101.0)

        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["job_worker"]["active"])
        self.assertEqual(
            health["job_housekeeping"],
            {
                "configured": True,
                "active": True,
                "last_success_age_seconds": 1.0,
                "last_completed_cycle": True,
                "last_scanned": 4,
                "last_removed": 1,
                "backlog": False,
                "status": "ready",
            },
        )

    def test_malformed_worker_observed_at_fails_closed(self) -> None:
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=True,
            now=100.0,
        )
        store = runtime_state_module.get_runtime_state_store()
        malformed_values = (
            ("nan", float("nan")),
            ("positive_infinity", float("inf")),
            ("negative_infinity", float("-inf")),
            ("numeric_string", "100.0"),
            ("boolean", True),
            ("none", None),
        )
        expected_worker = {
            "configured": True,
            "active": False,
            "age_seconds": None,
            "status": "stale",
        }

        for label, observed_at in malformed_values:
            with self.subTest(observed_at=label):
                store.set_with_ttl(
                    readiness_module._WORKER_HEARTBEAT_KEY,
                    {"observed_at": observed_at, "status": "ready"},
                    60.0,
                )

                worker = self._worker_at(101.0)
                health = self._health_at(101.0)

                self.assertEqual(worker, expected_worker)
                self.assertEqual(health["job_worker"], expected_worker)
                self.assertEqual(health["status"], "degraded")
                # Strict serialization proves no non-finite/raw timestamp leaks
                # through the public readiness response.
                json.dumps(health, allow_nan=False)

    def test_finite_integer_and_float_worker_observed_at_remain_ready(self) -> None:
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=True,
            now=100.0,
        )
        store = runtime_state_module.get_runtime_state_store()

        for label, observed_at, expected_age in (
            ("integer", 100, 1.0),
            ("float", 100.25, 0.75),
        ):
            with self.subTest(observed_at=label):
                store.set_with_ttl(
                    readiness_module._WORKER_HEARTBEAT_KEY,
                    {"observed_at": observed_at, "status": "ready"},
                    60.0,
                )

                worker = self._worker_at(101.0)
                health = self._health_at(101.0)

                self.assertEqual(
                    worker,
                    {
                        "configured": True,
                        "active": True,
                        "age_seconds": expected_age,
                        "status": "ready",
                    },
                )
                self.assertEqual(health["job_worker"], worker)
                self.assertEqual(health["status"], "ok")

    def test_active_worker_with_fresh_incomplete_sweep_is_not_ready(self) -> None:
        record_job_worker_heartbeat(now=100.0)
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=False,
            now=100.0,
        )

        health = self._health_at(101.0)

        self.assertEqual(health["status"], "degraded")
        self.assertTrue(health["job_worker"]["active"])
        self.assertTrue(health["job_housekeeping"]["active"])
        self.assertTrue(health["job_housekeeping"]["backlog"])
        self.assertEqual(health["job_housekeeping"]["status"], "backlog")
        self.assertNotIn(PRIVATE_MARKER, json.dumps(health))

    def test_inactive_worker_is_not_ready(self) -> None:
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=True,
            now=100.0,
        )

        health = self._health_at(101.0)

        self.assertEqual(health["status"], "degraded")
        self.assertFalse(health["job_worker"]["active"])
        self.assertTrue(health["job_housekeeping"]["active"])
        self.assertFalse(health["job_housekeeping"]["backlog"])

    def test_completed_sweep_clears_backlog_and_restores_readiness(self) -> None:
        record_job_worker_heartbeat(now=100.0)
        record_job_worker_housekeeping(
            scanned=4,
            removed=1,
            completed_cycle=False,
            now=100.0,
        )
        degraded = self._health_at(101.0)

        record_job_worker_housekeeping(
            scanned=2,
            removed=0,
            completed_cycle=True,
            now=102.0,
        )
        restored = self._health_at(103.0)

        self.assertEqual(degraded["status"], "degraded")
        self.assertTrue(degraded["job_housekeeping"]["backlog"])
        self.assertEqual(restored["status"], "ok")
        self.assertFalse(restored["job_housekeeping"]["backlog"])
        self.assertEqual(restored["job_housekeeping"]["status"], "ready")

    def test_malformed_housekeeping_observations_fail_closed(self) -> None:
        record_job_worker_heartbeat(now=100.0)
        store = runtime_state_module.get_runtime_state_store()
        malformed_payloads = (
            {
                "observed_at": float("nan"),
                "status": "ready",
                "scanned": 4,
                "removed": 1,
                "completed_cycle": True,
            },
            {
                "observed_at": 100.0,
                "status": "ready",
                "scanned": 4,
                "removed": 1,
                "completed_cycle": "false",
            },
        )

        for payload in malformed_payloads:
            with self.subTest(payload_type=type(payload["completed_cycle"]).__name__):
                store.set_with_ttl(
                    readiness_module._WORKER_HOUSEKEEPING_KEY,
                    payload,
                    60.0,
                )
                health = self._health_at(101.0)

                self.assertEqual(health["status"], "degraded")
                self.assertEqual(
                    health["job_housekeeping"],
                    {
                        "configured": True,
                        "active": False,
                        "last_success_age_seconds": None,
                        "last_completed_cycle": None,
                        "last_scanned": None,
                        "last_removed": None,
                        "backlog": None,
                        "status": "stale",
                    },
                )


@unittest.skipUnless("spawn" in multiprocessing.get_all_start_methods(), "requires spawn")
class WorkerV2EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_asgi_post_sqlite_claim_spawn_worker_and_get_result(self) -> None:
        with TemporaryDirectory(
            prefix="kyclarity-v2-worker-e2e-",
            dir="/private/tmp",
        ) as temporary_root:
            root = Path(temporary_root)
            network_guard = root / "network-guard"
            network_guard.mkdir()
            network_audit = root / "network-attempts"
            (network_guard / "sitecustomize.py").write_text(
                "import socket\n"
                f"_AUDIT_PATH = {str(network_audit)!r}\n"
                "def _blocked(*_args, **_kwargs):\n"
                "    with open(_AUDIT_PATH, 'a', encoding='ascii') as audit:\n"
                "        audit.write('blocked\\n')\n"
                "    raise OSError('network disabled by synthetic v2 worker test')\n"
                "class _BlockedSocket(socket.socket):\n"
                "    def connect(self, *_args, **_kwargs): return _blocked()\n"
                "    def connect_ex(self, *_args, **_kwargs): return _blocked()\n"
                "    def sendto(self, *_args, **_kwargs): return _blocked()\n"
                "socket.socket = _BlockedSocket\n"
                "socket.create_connection = _blocked\n"
                "socket.getaddrinfo = _blocked\n",
                encoding="utf-8",
            )
            environment = {
                "ENV": "local",
                "RENDER": "false",
                "JOB_WORKER_ENABLED": "true",
                "JOB_WORKER_MODE": "external",
                "RUNTIME_STATE_BACKEND": "sqlite",
                "RUNTIME_STATE_NAMESPACE": "kyclarity-v2-worker-e2e",
                "RUNTIME_STATE_SQLITE_PATH": str(root / "runtime.sqlite3"),
                "RUNTIME_STATE_REDIS_URL": "",
                "JOB_SPOOL_BACKEND": "sqlite",
                "JOB_SPOOL_SQLITE_PATH": str(root / "spool.sqlite3"),
                "JOB_SPOOL_REDIS_URL": "",
                "REDIS_URL": "",
                "KYCLARITY_SERVICE_CREDENTIALS_JSON": json.dumps(
                    {
                        "credentials": [
                            {
                                "client_id": "synthetic-e2e-client",
                                "api_key": "synthetic-test-secret",
                                "scopes": ["jobs:create", "jobs:read"],
                                "rate_limit_per_minute": 100,
                                "burst_limit": 100,
                                "max_concurrent_jobs": 2,
                            }
                        ]
                    }
                ),
                "PYTHONPATH": os.pathsep.join(
                    filter(
                        None,
                        (str(network_guard), os.environ.get("PYTHONPATH", "")),
                    )
                ),
                "PYTHONPYCACHEPREFIX": str(root / "pycache"),
            }
            raw = b"synthetic queued document"
            request_id = str(uuid.uuid4())
            job_id = str(uuid.uuid4())

            runtime_state_module.reset_runtime_state_store()
            spool_module.reset_job_spool_store()
            reset_auth_runtime_state()
            client = None
            try:
                with patch.dict(os.environ, environment, clear=False), patch(
                    "services.job_handlers.JOB_WORKER_MODE",
                    "external",
                ), patch(
                    "services.job_worker.JOB_WORKER_MODE",
                    "external",
                ), patch.object(
                    runtime_state_module,
                    "RUNTIME_STATE_BACKEND",
                    "sqlite",
                ), patch.object(
                    runtime_state_module,
                    "RUNTIME_STATE_SQLITE_PATH",
                    str(root / "runtime.sqlite3"),
                ), patch.object(
                    runtime_state_module,
                    "RUNTIME_STATE_NAMESPACE",
                    "kyclarity-v2-worker-e2e",
                ), patch.object(
                    runtime_state_module,
                    "RUNTIME_STATE_REDIS_URL",
                    "",
                ):
                    client = TestClient(create_app(), raise_server_exceptions=True)
                    accepted = await asyncio.to_thread(
                        client.post,
                        "/v2/jobs",
                        headers=_v2_headers(
                            request_id=request_id,
                            job_id=job_id,
                            raw=raw,
                        ),
                        files={
                            "files": (
                                "synthetic.txt",
                                io.BytesIO(raw),
                                "text/plain",
                            )
                        },
                    )
                    self.assertEqual(accepted.status_code, 202, accepted.text)
                    self.assertEqual(accepted.json()["job_id"], job_id)
                    self.assertEqual(accepted.json()["protocol_version"], "v2")

                    claimed = await asyncio.to_thread(
                        claim_next_job,
                        worker_id="synthetic-e2e-worker",
                        claim_ttl_seconds=30.0,
                    )
                    self.assertIsNotNone(claimed)
                    self.assertEqual(claimed.job_id, job_id)
                    self.assertEqual(claimed.status, "processing")

                    await asyncio.wait_for(
                        _process_claimed_job(
                            job_id,
                            "synthetic-e2e-worker",
                            extractor=_synthetic_v2_extractor,
                            process_context=multiprocessing.get_context("spawn"),
                        ),
                        timeout=15.0,
                    )

                    completed = await asyncio.to_thread(
                        client.get,
                        f"/v2/jobs/{job_id}",
                        headers={"X-API-Key": "synthetic-test-secret"},
                    )
                    self.assertEqual(completed.status_code, 200, completed.text)
                    body = completed.json()
                    self.assertEqual(body["job_id"], job_id)
                    self.assertEqual(body["status"], "completed")
                    self.assertEqual(body["protocol_version"], "v2")
                    self.assertEqual(
                        body["result"]["corporate_result"]["entities"][0]["name"],
                        "Synthetic GmbH",
                    )
                    self.assertFalse(
                        network_audit.exists(),
                        "synthetic v2 job attempted live network access",
                    )
            finally:
                if client is not None:
                    client.close()
                reset_auth_runtime_state()
                spool_module.reset_job_spool_store()
                runtime_state_module.reset_runtime_state_store()


class WorkerLoopSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_housekeeping_runs_at_start_and_between_claims(self) -> None:
        stop_event = asyncio.Event()

        async def stop_on_idle(_delay):
            stop_event.set()

        with patch(
            "services.job_worker.JOB_SPOOL_SWEEP_INTERVAL_SECONDS",
            0,
        ), patch(
            "services.job_worker._run_worker_housekeeping",
            new=AsyncMock(),
        ) as housekeeping, patch(
            "services.job_worker._log_worker_heartbeat",
        ), patch(
            "services.job_worker.claim_next_job",
            side_effect=[SimpleNamespace(job_id="synthetic-job"), None],
        ), patch(
            "services.job_worker._process_claimed_job",
            new=AsyncMock(),
        ) as process_job, patch(
            "services.job_worker.asyncio.sleep",
            new=stop_on_idle,
        ):
            await _job_worker_loop("synthetic-worker", stop_event)

        self.assertGreaterEqual(housekeeping.await_count, 2)
        process_job.assert_awaited_once_with("synthetic-job", "synthetic-worker")

    async def test_liveness_continues_during_a_long_running_claim(self) -> None:
        stop_event = asyncio.Event()

        async def long_running_claim(_job_id, _worker_id):
            await asyncio.sleep(0.12)
            stop_event.set()

        with patch(
            "services.job_worker.JOB_WORKER_MODE", "external"
        ), patch(
            "services.job_worker.JOB_WORKER_HEARTBEAT_SECONDS", 0.02
        ), patch(
            "services.job_worker.JOB_SPOOL_SWEEP_INTERVAL_SECONDS", 60
        ), patch(
            "services.job_worker._publish_worker_heartbeat", new=AsyncMock()
        ) as publish, patch(
            "services.job_worker._run_worker_housekeeping", new=AsyncMock()
        ), patch(
            "services.job_worker.claim_next_job",
            return_value=SimpleNamespace(job_id="long-job"),
        ), patch(
            "services.job_worker._process_claimed_job", new=long_running_claim
        ):
            await _job_worker_loop("synthetic-worker", stop_event)

        self.assertGreaterEqual(publish.await_count, 3)

    async def test_claim_loss_cancels_extraction_without_terminal_side_effects(self) -> None:
        job = SimpleNamespace(
            job_id="claimed-job",
            client_id="synthetic-client",
            request_id="synthetic-request",
            status="processing",
            spool_path="opaque-spool",
            concurrency_token="synthetic-slot",
        )
        extraction_started = asyncio.Event()
        extraction_cancelled = asyncio.Event()

        async def blocked_extraction(_payloads, **_options):
            extraction_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                extraction_cancelled.set()

        with patch(
            "services.job_worker.JOB_CLAIM_HEARTBEAT_SECONDS", 0.1
        ), patch(
            "services.job_worker.get_job", return_value=job
        ), patch(
            "services.job_worker.extend_job_spool_retention", return_value=True
        ), patch(
            "services.job_worker.load_job_spool",
            return_value=[UploadedFilePayload("synthetic.txt", "text/plain", b"body")],
        ), patch(
            "services.job_worker.extend_job_claim", side_effect=[True, False]
        ), patch(
            "services.job_worker.execute_job_extraction", new=blocked_extraction
        ), patch(
            "services.job_worker.update_job"
        ) as update, patch(
            "services.job_worker.purge_job_spool"
        ) as purge, patch(
            "services.job_worker.release_job_claim"
        ) as release_claim, patch(
            "services.auth_service.release_concurrent_job_slot"
        ) as release_slot:
            await asyncio.wait_for(
                _process_claimed_job(job.job_id, "synthetic-worker"),
                timeout=1.0,
            )
            self.assertTrue(extraction_started.is_set())
            self.assertTrue(extraction_cancelled.is_set())
            await asyncio.sleep(0.03)

        update.assert_not_called()
        purge.assert_not_called()
        release_claim.assert_not_called()
        release_slot.assert_not_called()

    async def test_blocking_claim_extend_cancels_and_reaps_spawn_child(self) -> None:
        if "spawn" not in multiprocessing.get_all_start_methods():
            self.skipTest("requires multiprocessing spawn")
        extend_release = threading.Event()
        extend_entered = threading.Event()
        marker_root_ref: list[Path | None] = [None]

        def blocking_second_extend(**_kwargs):
            marker_root = marker_root_ref[0]
            if marker_root is None or not (marker_root / "worker-child-pid").exists():
                return True
            extend_entered.set()
            extend_release.wait(timeout=5)
            return False

        with TemporaryDirectory(prefix="kyclarity-worker-io-", dir="/private/tmp") as temporary_root:
            marker_root = Path(temporary_root)
            marker_root_ref[0] = marker_root
            job = SimpleNamespace(
                job_id="claimed-job",
                client_id="synthetic-client",
                request_id="synthetic-request",
                status="processing",
                spool_path="opaque-spool",
                concurrency_token="synthetic-slot",
            )
            try:
                with patch(
                    "services.job_worker.JOB_CLAIM_HEARTBEAT_SECONDS", 0.02
                ), patch(
                    "services.job_worker.JOB_WORKER_STORE_IO_TIMEOUT_SECONDS", 0.05
                ), patch(
                    "services.job_execution.JOB_CHILD_TERMINATE_GRACE_SECONDS", 0.1
                ), patch(
                    "services.job_worker.get_job", return_value=job
                ), patch(
                    "services.job_worker.extend_job_spool_retention", return_value=True
                ), patch(
                    "services.job_worker.load_job_spool",
                    return_value=[
                        UploadedFilePayload(str(marker_root), "text/plain", b"body")
                    ],
                ), patch(
                    "services.job_worker.extend_job_claim",
                    side_effect=blocking_second_extend,
                ), patch(
                    "services.job_worker.update_job"
                ) as update, patch(
                    "services.job_worker.purge_job_spool"
                ) as purge, patch(
                    "services.job_worker.release_job_claim"
                ) as release_claim, patch(
                    "services.auth_service.release_concurrent_job_slot"
                ) as release_slot:
                    await asyncio.wait_for(
                        _process_claimed_job(
                            job.job_id,
                            "synthetic-worker",
                            extractor=_spawn_ignoring_worker_extractor,
                            process_context=multiprocessing.get_context("spawn"),
                        ),
                        timeout=5.0,
                    )
            finally:
                extend_release.set()

            self.assertTrue(extend_entered.is_set())
            child_pid = int(
                (marker_root / "worker-child-pid").read_text(encoding="ascii")
            )
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            await asyncio.sleep(0.1)
            self.assertFalse((marker_root / "worker-child-late-write").exists())
            update.assert_not_called()
            purge.assert_not_called()
            release_claim.assert_not_called()
            release_slot.assert_not_called()

    async def test_spool_stall_and_lost_lease_prevent_child_start(self) -> None:
        load_entered = threading.Event()
        load_release = threading.Event()
        job = SimpleNamespace(
            job_id="claimed-job",
            client_id="synthetic-client",
            request_id="synthetic-request",
            status="processing",
            spool_path="opaque-spool",
            concurrency_token="synthetic-slot",
        )

        def stalled_load(_spool_path):
            load_entered.set()
            load_release.wait(timeout=2)
            return [UploadedFilePayload("synthetic.txt", "text/plain", b"body")]

        async def release_load() -> None:
            while not load_entered.is_set():
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.05)
            load_release.set()

        release_task = asyncio.create_task(release_load())
        try:
            with patch(
                "services.job_worker.JOB_CLAIM_HEARTBEAT_SECONDS", 0.01
            ), patch(
                "services.job_worker.JOB_WORKER_STORE_IO_TIMEOUT_SECONDS", 0.5
            ), patch(
                "services.job_worker.get_job", return_value=job
            ), patch(
                "services.job_worker.extend_job_spool_retention", return_value=True
            ), patch(
                "services.job_worker.load_job_spool", side_effect=stalled_load
            ), patch(
                "services.job_worker.extend_job_claim", return_value=False
            ), patch(
                "services.job_worker._execute_while_claim_owned", new=AsyncMock()
            ) as execute, patch(
                "services.job_worker.update_job"
            ) as update:
                await asyncio.wait_for(
                    _process_claimed_job(job.job_id, "synthetic-worker"),
                    timeout=1.0,
                )
        finally:
            load_release.set()
            await release_task

        self.assertTrue(load_entered.is_set())
        execute.assert_not_awaited()
        update.assert_not_called()

    async def test_liveness_continues_while_sync_claim_io_is_blocked(self) -> None:
        claim_entered = threading.Event()
        claim_release = threading.Event()
        stop_event = asyncio.Event()

        def blocked_claim(**_kwargs):
            claim_entered.set()
            claim_release.wait(timeout=2)
            return None

        async def stop_later() -> None:
            await asyncio.sleep(0.14)
            stop_event.set()

        stopper = asyncio.create_task(stop_later())
        try:
            with patch(
                "services.job_worker.JOB_WORKER_MODE", "external"
            ), patch(
                "services.job_worker.JOB_WORKER_HEARTBEAT_SECONDS", 0.02
            ), patch(
                "services.job_worker.JOB_WORKER_STORE_IO_TIMEOUT_SECONDS", 0.05
            ), patch(
                "services.job_worker.JOB_WORKER_POLL_SECONDS", 0.01
            ), patch(
                "services.job_worker.JOB_SPOOL_SWEEP_INTERVAL_SECONDS", 60
            ), patch(
                "services.job_worker._publish_worker_heartbeat", new=AsyncMock()
            ) as publish, patch(
                "services.job_worker._run_worker_housekeeping", new=AsyncMock()
            ), patch(
                "services.job_worker.claim_next_job", side_effect=blocked_claim
            ):
                await asyncio.wait_for(
                    _job_worker_loop("synthetic-worker", stop_event),
                    timeout=1.0,
                )
        finally:
            claim_release.set()
            await stopper

        self.assertTrue(claim_entered.is_set())
        self.assertGreaterEqual(publish.await_count, 3)


if __name__ == "__main__":
    unittest.main()
