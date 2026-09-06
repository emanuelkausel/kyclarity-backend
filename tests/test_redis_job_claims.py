"""Network-free Redis CAS tests that execute the production store methods."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import patch

from config.runtime import JOB_PROTOCOL_VERSION, UploadedFilePayload
from services import runtime_state_store as runtime_state_module
from services.job_service import job_from_payload
from services.job_worker import _process_claimed_job
from services.runtime_state_store import (
    JobProtocolConflictError,
    RedisRuntimeStateStore,
    RuntimeStateUnavailableError,
)


NOW = 1_800_000_000.0
JOB_ID = "33333333-3333-4333-8333-333333333333"


def _iso(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
    )


def _job_payload(
    status: str,
    *,
    claimed_by: str | None = None,
    claim_expires_at: str | None = None,
) -> dict:
    return {
        "job_id": JOB_ID,
        "client_id": "client-a",
        "request_id": "correlation-original",
        "intent_digest": "ab" * 32,
        "protocol_version": JOB_PROTOCOL_VERSION,
        "status": status,
        "created_at": _iso(NOW - 60),
        "updated_at": _iso(NOW - 30),
        "files": [],
        "retry_count": 0,
        "claimed_by": claimed_by,
        "claim_expires_at": claim_expires_at,
    }


class _ScriptedPipeline:
    def __init__(self, redis: "_ScriptedRedis") -> None:
        self.redis = redis
        self.watched_keys: tuple[str, ...] = ()
        self.operations: list[tuple] = []

    def __enter__(self) -> "_ScriptedPipeline":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        return None

    def watch(self, *keys: str) -> None:
        self.watched_keys = keys
        self.redis.watch_calls.append(keys)

    def get(self, key: str) -> str | None:
        if self.redis.watched_reads:
            payload = self.redis.watched_reads.pop(0)
            serialized = None if payload is None else json.dumps(payload)
            if serialized is None:
                self.redis.data.pop(key, None)
            else:
                self.redis.data[key] = serialized
            return serialized
        return self.redis.data.get(key)

    def ttl(self, key: str) -> int:
        return self.redis.ttl(key)

    def reset(self) -> None:
        self.operations.clear()

    def multi(self) -> None:
        return None

    def set(self, key: str, value: str, **options) -> None:
        self.operations.append(("set", key, value, options))

    def expire(self, key: str, ttl: int) -> None:
        self.operations.append(("expire", key, ttl))

    def delete(self, key: str) -> None:
        self.operations.append(("delete", key))

    def execute(self) -> list[bool]:
        if self.redis.watch_failures:
            replacement = self.redis.watch_failures.pop(0)
            if replacement is not None and self.watched_keys:
                self.redis.data[self.watched_keys[0]] = json.dumps(replacement)
            self.operations.clear()
            raise runtime_state_module.WatchError("scripted WATCH contention")
        results: list[bool] = []
        for operation in self.operations:
            if operation[0] == "set":
                _, key, value, options = operation
                self.redis.data[key] = value
                if "ex" in options:
                    self.redis.ttls[key] = int(options["ex"])
                self.redis.applied_sets.append((key, value, options))
            elif operation[0] == "expire":
                _, key, ttl = operation
                self.redis.ttls[key] = int(ttl)
            else:
                _, key = operation
                self.redis.data.pop(key, None)
                self.redis.ttls.pop(key, None)
                self.redis.applied_deletes.append(key)
            results.append(True)
        self.operations.clear()
        return results


class _ScriptedRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.watched_reads: list[dict | None] = []
        self.watch_failures: list[dict | None] = []
        self.applied_sets: list[tuple[str, str, dict]] = []
        self.applied_deletes: list[str] = []
        self.watch_calls: list[tuple[str, ...]] = []
        self.scan_calls = 0

    def scan_iter(self, *, match: str):
        self.scan_calls += 1
        return iter([key for key in list(self.data) if fnmatch.fnmatch(key, match)])

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def ttl(self, key: str) -> int:
        return self.ttls.get(key, 600)

    def pipeline(self, *_args, **_kwargs) -> _ScriptedPipeline:
        return _ScriptedPipeline(self)


class _ConcurrentPipeline:
    def __init__(self, redis: "_ConcurrentRedis") -> None:
        self.redis = redis
        self.watched_versions: dict[str, int] = {}
        self.operations: list[tuple[str, str, str, dict]] = []

    def __enter__(self) -> "_ConcurrentPipeline":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.reset()

    def watch(self, *keys: str) -> None:
        with self.redis.lock:
            self.watched_versions = {
                key: self.redis.versions.get(key, 0) for key in keys
            }

    def get(self, key: str) -> str | None:
        with self.redis.lock:
            return self.redis.data.get(key)

    def ttl(self, key: str) -> int:
        with self.redis.lock:
            return self.redis.ttls.get(key, -2)

    def reset(self) -> None:
        self.operations.clear()

    def multi(self) -> None:
        return None

    def set(self, key: str, value: str, **options) -> None:
        self.operations.append(("set", key, value, options))

    def execute(self) -> list[bool]:
        self.redis.wait_for_first_writers()
        with self.redis.lock:
            if any(
                self.redis.versions.get(key, 0) != version
                for key, version in self.watched_versions.items()
            ):
                self.operations.clear()
                raise runtime_state_module.WatchError("concurrent WATCH contention")
            for _operation, key, value, options in self.operations:
                self.redis.data[key] = value
                if "ex" in options:
                    self.redis.ttls[key] = int(options["ex"])
                self.redis.versions[key] = self.redis.versions.get(key, 0) + 1
            results = [True] * len(self.operations)
            self.operations.clear()
            return results


class _ConcurrentRedis:
    def __init__(self, *, first_writers: int) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.versions: dict[str, int] = {}
        self.lock = threading.RLock()
        self.first_writer_barrier = threading.Barrier(first_writers)
        self.first_writer_threads: set[int] = set()
        self.scan_calls = 0

    def wait_for_first_writers(self) -> None:
        thread_id = threading.get_ident()
        with self.lock:
            first_write = thread_id not in self.first_writer_threads
            if first_write:
                self.first_writer_threads.add(thread_id)
        if first_write:
            self.first_writer_barrier.wait(timeout=5)

    def pipeline(self, *_args, **_kwargs) -> _ConcurrentPipeline:
        return _ConcurrentPipeline(self)

    def scan_iter(self, *, match: str):
        self.scan_calls += 1
        with self.lock:
            return iter(
                [key for key in list(self.data) if fnmatch.fnmatch(key, match)]
            )


def _store_with_job(payload: dict) -> tuple[RedisRuntimeStateStore, _ScriptedRedis, str]:
    store = object.__new__(RedisRuntimeStateStore)
    fake = _ScriptedRedis()
    store.redis = fake
    store._tombstones_backfilled = True
    key = store._ns(store._job_key(JOB_ID))
    fake.data[key] = json.dumps(payload)
    fake.ttls[key] = 600
    request_key = store._ns(
        store._request_index_key(str(payload["client_id"]), str(payload["request_id"]))
    )
    fake.data[request_key] = json.dumps(str(payload["job_id"]))
    fake.ttls[request_key] = 600
    binding_key = store._ns(
        store._request_binding_key(
            str(payload["client_id"]),
            str(payload["request_id"]),
        )
    )
    fake.data[binding_key] = json.dumps(
        runtime_state_module._build_job_request_binding(
            payload,
            expires_at=NOW + 600,
        )
    )
    fake.ttls[binding_key] = 600
    return store, fake, key


class RedisJobClaimCASTests(unittest.TestCase):
    def test_job_delete_rejects_terminal_v2_without_changing_artifacts_or_ttls(self) -> None:
        terminal = {
            **_job_payload("completed"),
            "completed_at": _iso(NOW),
            "result": {"synthetic": True},
        }
        store, fake, job_key = _store_with_job(terminal)
        request_key = store._ns(
            store._request_index_key(terminal["client_id"], terminal["request_id"])
        )
        binding_key = store._ns(
            store._request_binding_key(terminal["client_id"], terminal["request_id"])
        )
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        fake.data[tombstone_key] = json.dumps(
            runtime_state_module._build_job_tombstone(terminal)
        )
        fake.ttls.update(
            {
                job_key: 301,
                request_key: 7001,
                binding_key: 7001,
                tombstone_key: 7001,
            }
        )
        data_before = dict(fake.data)
        ttls_before = dict(fake.ttls)

        with self.assertRaises(JobProtocolConflictError):
            store.job_delete(JOB_ID)

        self.assertEqual(fake.data, data_before)
        self.assertEqual(fake.ttls, ttls_before)
        self.assertEqual(fake.applied_deletes, [])
        self.assertIn(
            (job_key, request_key, binding_key, tombstone_key),
            fake.watch_calls,
        )
        self.assertEqual(fake.scan_calls, 0)

    def test_job_delete_keeps_legacy_refresh_atomic(self) -> None:
        legacy = {
            **_job_payload("completed"),
            "protocol_version": None,
            "intent_digest": None,
            "completed_at": _iso(NOW),
        }
        store = object.__new__(RedisRuntimeStateStore)
        fake = _ScriptedRedis()
        store.redis = fake
        store._tombstones_backfilled = True
        job_key = store._ns(store._job_key(JOB_ID))
        request_key = store._ns(
            store._request_index_key(legacy["client_id"], legacy["request_id"])
        )
        binding_key = store._ns(
            store._request_binding_key(legacy["client_id"], legacy["request_id"])
        )
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        fake.data[job_key] = json.dumps(legacy)
        fake.data[request_key] = json.dumps(JOB_ID)
        fake.ttls[job_key] = 240
        fake.ttls[request_key] = 240

        store.job_delete(JOB_ID)

        self.assertNotIn(job_key, fake.data)
        self.assertNotIn(request_key, fake.data)
        self.assertEqual(fake.applied_deletes, [job_key, request_key])
        self.assertIn(
            (job_key, request_key, binding_key, tombstone_key),
            fake.watch_calls,
        )
        self.assertEqual(fake.scan_calls, 0)

    def test_job_delete_rechecks_legacy_payload_after_watch_contention(self) -> None:
        legacy = {
            **_job_payload("completed"),
            "protocol_version": None,
            "intent_digest": None,
            "completed_at": _iso(NOW),
        }
        upgraded = {
            **legacy,
            "protocol_version": JOB_PROTOCOL_VERSION,
            "intent_digest": "ab" * 32,
        }
        store = object.__new__(RedisRuntimeStateStore)
        fake = _ScriptedRedis()
        store.redis = fake
        store._tombstones_backfilled = True
        job_key = store._ns(store._job_key(JOB_ID))
        request_key = store._ns(
            store._request_index_key(legacy["client_id"], legacy["request_id"])
        )
        fake.data[job_key] = json.dumps(legacy)
        fake.data[request_key] = json.dumps(JOB_ID)
        fake.ttls[job_key] = 240
        fake.ttls[request_key] = 240
        fake.watch_failures.append(upgraded)

        with self.assertRaises(JobProtocolConflictError):
            store.job_delete(JOB_ID)

        self.assertEqual(json.loads(fake.data[job_key]), upgraded)
        self.assertEqual(json.loads(fake.data[request_key]), JOB_ID)
        self.assertEqual(fake.ttls[job_key], 240)
        self.assertEqual(fake.ttls[request_key], 240)
        self.assertEqual(fake.applied_deletes, [])
        self.assertEqual(fake.scan_calls, 0)

    def test_terminal_transition_during_watch_is_rescanned_and_never_reclaimed(self) -> None:
        queued = _job_payload("queued")
        terminal = {
            **queued,
            "status": "completed",
            "completed_at": _iso(NOW),
        }
        store, fake, key = _store_with_job(queued)
        fake.watch_failures.append(terminal)

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            claimed = store.claim_next_job(
                worker_id="worker-new",
                claim_ttl_seconds=60,
            )

        self.assertIsNone(claimed)
        self.assertGreaterEqual(fake.scan_calls, 2)
        self.assertEqual(json.loads(fake.data[key])["status"], "completed")
        self.assertEqual(fake.applied_sets, [])

    def test_valid_foreign_lease_seen_after_watch_is_never_overwritten(self) -> None:
        queued = _job_payload("queued")
        foreign = _job_payload(
            "processing",
            claimed_by="worker-foreign",
            claim_expires_at=_iso(NOW + 60),
        )
        store, fake, key = _store_with_job(queued)
        fake.watched_reads.append(foreign)

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            claimed = store.claim_next_job(
                worker_id="worker-new",
                claim_ttl_seconds=60,
            )

        self.assertIsNone(claimed)
        self.assertEqual(json.loads(fake.data[key])["claimed_by"], "worker-foreign")
        self.assertEqual(fake.applied_sets, [])

    def test_expired_foreign_lease_is_atomically_reclaimed(self) -> None:
        expired = _job_payload(
            "processing",
            claimed_by="worker-old",
            claim_expires_at=_iso(NOW - 1),
        )
        store, fake, key = _store_with_job(expired)

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            claimed = store.claim_next_job(
                worker_id="worker-new",
                claim_ttl_seconds=60,
            )

        self.assertEqual(claimed["status"], "processing")
        self.assertEqual(claimed["claimed_by"], "worker-new")
        self.assertEqual(claimed["claim_expires_at"], _iso(NOW + 60))
        self.assertEqual(json.loads(fake.data[key])["claimed_by"], "worker-new")
        self.assertEqual(fake.ttls[key], 600)
        self.assertEqual(len(fake.applied_sets), 1)

    def test_terminal_owner_cas_rejects_stale_owner_without_any_write(self) -> None:
        current = _job_payload(
            "processing",
            claimed_by="worker-current",
            claim_expires_at=_iso(NOW + 60),
        )
        store, fake, key = _store_with_job(current)
        terminal = {
            **current,
            "status": "failed",
            "failed_at": _iso(NOW),
        }

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            persisted = store.job_update_terminal_if_claim_owner(
                terminal,
                worker_id="worker-stale",
            )

        self.assertFalse(persisted)
        self.assertEqual(json.loads(fake.data[key])["status"], "processing")
        self.assertEqual(fake.applied_sets, [])

    def test_terminal_owner_cas_writes_result_index_and_minimal_tombstone_together(self) -> None:
        current = _job_payload(
            "processing",
            claimed_by="worker-current",
            claim_expires_at=_iso(NOW + 60),
        )
        store, fake, _key = _store_with_job(current)
        terminal = {
            **current,
            "status": "completed",
            "completed_at": _iso(NOW),
            "files": ["PRIVATE-FILENAME-CANARY.pdf"],
            "result": {"private": "PRIVATE-RESULT-CANARY"},
        }

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            persisted = store.job_update_terminal_if_claim_owner(
                terminal,
                worker_id="worker-current",
            )

        self.assertTrue(persisted)
        self.assertEqual(len(fake.applied_sets), 4)
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        tombstone = json.loads(fake.data[tombstone_key])
        self.assertEqual(
            set(tombstone),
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
        self.assertNotIn("PRIVATE-", json.dumps(tombstone))
        job_key = store._ns(store._job_key(JOB_ID))
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        self.assertIn(
            (job_key, request_key, binding_key, tombstone_key),
            fake.watch_calls,
        )
        self.assertEqual(fake.ttls[job_key], 900)
        self.assertEqual(fake.ttls[request_key], 7200)
        self.assertEqual(fake.ttls[binding_key], 7200)
        self.assertEqual(fake.ttls[tombstone_key], 7200)
        binding = json.loads(fake.data[binding_key])
        self.assertEqual(binding["expires_at"], _iso(NOW + 7200))
        self.assertNotIn("PRIVATE-", json.dumps(binding))

    def test_backfill_derives_lifecycle_after_watch_and_normalizes_absolute_ttls(self) -> None:
        initial = {
            **_job_payload("failed"),
            "failed_at": _iso(NOW),
        }
        current = {
            **initial,
            "status": "completed",
            "completed_at": _iso(NOW + 10),
        }
        store, fake, job_key = _store_with_job(initial)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        fake.watched_reads.append(current)

        with patch.object(runtime_state_module.time, "time", return_value=NOW + 10):
            store._backfill_terminal_tombstones()

        tombstone = json.loads(fake.data[tombstone_key])
        self.assertEqual(json.loads(fake.data[job_key])["status"], "completed")
        self.assertEqual(tombstone["status"], "completed")
        self.assertEqual(tombstone["terminal_at"], _iso(NOW + 10))
        self.assertEqual(fake.ttls[job_key], 900)
        self.assertEqual(fake.ttls[request_key], 7200)
        self.assertEqual(fake.ttls[binding_key], 7200)
        self.assertEqual(fake.ttls[tombstone_key], 7200)

    def test_reservation_watch_retries_stop_at_fixed_bound_with_frozen_time(self) -> None:
        store = object.__new__(RedisRuntimeStateStore)
        fake = _ScriptedRedis()
        store.redis = fake
        store._tombstones_backfilled = True
        fake.watch_failures.extend(
            [None] * (runtime_state_module._REDIS_JOB_CAS_MAX_ATTEMPTS + 5)
        )

        with patch.object(
            runtime_state_module.time,
            "time",
            return_value=NOW,
        ), patch.object(
            runtime_state_module.time,
            "monotonic",
            return_value=1.0,
        ):
            with self.assertRaises(RuntimeStateUnavailableError):
                store.reserve_job(_job_payload("reserving"), lease_seconds=30)

        self.assertEqual(
            len(fake.watch_calls),
            runtime_state_module._REDIS_JOB_CAS_MAX_ATTEMPTS,
        )

    def test_activation_rejects_a_cross_index_changed_after_reservation(self) -> None:
        reserved = {
            **_job_payload("reserving"),
            "reservation_token": "reservation-owner",
            "reservation_expires_at": NOW + 30,
        }
        store, fake, _key = _store_with_job(reserved)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        fake.data[request_key] = json.dumps(
            "44444444-4444-4444-8444-444444444444"
        )

        activated = store.activate_job_reservation(
            reserved,
            reservation_token="reservation-owner",
        )

        self.assertFalse(activated)
        self.assertEqual(fake.applied_sets, [])
        self.assertIn(
            (
                store._ns(store._job_key(JOB_ID)),
                request_key,
                store._ns(
                    store._request_binding_key(
                        "client-a",
                        "correlation-original",
                    )
                ),
                store._ns(store._job_tombstone_key(JOB_ID)),
            ),
            fake.watch_calls,
        )

    def test_claim_extension_rejects_a_missing_cross_index_without_any_write(self) -> None:
        processing = _job_payload(
            "processing",
            claimed_by="worker-current",
            claim_expires_at=_iso(NOW + 60),
        )
        store, fake, job_key = _store_with_job(processing)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        fake.data.pop(request_key)

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            extended = store.extend_job_claim(
                job_id=JOB_ID,
                worker_id="worker-current",
                claim_ttl_seconds=60,
            )

        self.assertFalse(extended)
        self.assertEqual(fake.applied_sets, [])
        self.assertIn((job_key, request_key, tombstone_key), fake.watch_calls)

    def test_reservation_rejects_request_index_bound_to_a_different_live_job(self) -> None:
        existing = _job_payload("queued")
        store, fake, _key = _store_with_job(existing)
        other_job_id = "44444444-4444-4444-8444-444444444444"
        incoming = {
            **_job_payload("reserving"),
            "request_id": "correlation-other-job",
        }
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-other-job")
        )
        fake.data[request_key] = json.dumps(other_job_id)

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            decision = store.reserve_job(incoming, lease_seconds=30)

        self.assertEqual(decision.outcome, "conflict")
        self.assertEqual(fake.applied_sets, [])

    def test_missing_request_index_cannot_create_a_second_live_job(self) -> None:
        existing = _job_payload("queued")
        store, fake, original_job_key = _store_with_job(existing)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        fake.data.pop(request_key)
        conflicting_job_id = "44444444-4444-4444-8444-444444444444"
        incoming = {
            **_job_payload("reserving"),
            "job_id": conflicting_job_id,
        }

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            decision = store.reserve_job(incoming, lease_seconds=30)

        self.assertEqual(decision.outcome, "conflict")
        self.assertEqual(fake.applied_sets, [])
        live_job_keys = [
            key for key in fake.data if key.startswith(f"{store._ns('job')}:")
        ]
        self.assertEqual(live_job_keys, [original_job_key])
        self.assertEqual(json.loads(fake.data[binding_key])["job_id"], JOB_ID)
        self.assertEqual(fake.scan_calls, 0)

    def test_identical_replay_repairs_missing_index_without_extending_guard(self) -> None:
        existing = _job_payload("queued")
        store, fake, original_job_key = _store_with_job(existing)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        original_binding = fake.data[binding_key]
        fake.data.pop(request_key)

        with patch.object(runtime_state_module.time, "time", return_value=NOW + 100):
            decision = store.reserve_job(_job_payload("reserving"), lease_seconds=30)

        self.assertEqual(decision.outcome, "replay")
        self.assertEqual(json.loads(fake.data[request_key]), JOB_ID)
        self.assertEqual(fake.ttls[request_key], 500)
        self.assertEqual(fake.data[binding_key], original_binding)
        self.assertEqual(fake.ttls[binding_key], 600)
        self.assertEqual(
            [key for key in fake.data if key.startswith(f"{store._ns('job')}:")],
            [original_job_key],
        )
        self.assertEqual(fake.scan_calls, 0)

    def test_missing_index_never_repairs_a_changed_digest_binding(self) -> None:
        existing = _job_payload("queued")
        store, fake, original_job_key = _store_with_job(existing)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        fake.data.pop(request_key)
        changed_digest = {
            **_job_payload("reserving"),
            "intent_digest": "cd" * 32,
        }

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            decision = store.reserve_job(changed_digest, lease_seconds=30)

        self.assertEqual(decision.outcome, "conflict")
        self.assertNotIn(request_key, fake.data)
        self.assertEqual(
            [key for key in fake.data if key.startswith(f"{store._ns('job')}:")],
            [original_job_key],
        )
        self.assertEqual(fake.applied_sets, [])

    def test_parallel_distinct_job_ids_share_one_atomic_request_binding(self) -> None:
        contenders = 8
        fake = _ConcurrentRedis(first_writers=contenders)
        store = object.__new__(RedisRuntimeStateStore)
        store.redis = fake
        store._tombstones_backfilled = True
        payloads = [
            {
                **_job_payload("reserving"),
                "job_id": f"{index + 1:08d}-1111-4111-8111-111111111111",
            }
            for index in range(contenders)
        ]

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            with ThreadPoolExecutor(max_workers=contenders) as executor:
                decisions = list(
                    executor.map(
                        lambda payload: store.reserve_job(payload, lease_seconds=30),
                        payloads,
                    )
                )

        self.assertEqual(
            [decision.outcome for decision in decisions].count("owned"),
            1,
        )
        self.assertEqual(
            [decision.outcome for decision in decisions].count("conflict"),
            contenders - 1,
        )
        live_job_keys = [
            key for key in fake.data if key.startswith(f"{store._ns('job')}:")
        ]
        self.assertEqual(len(live_job_keys), 1)
        winner = json.loads(fake.data[live_job_keys[0]])
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        self.assertEqual(json.loads(fake.data[request_key]), winner["job_id"])
        binding = json.loads(fake.data[binding_key])
        self.assertEqual(binding["job_id"], winner["job_id"])
        self.assertEqual(binding["expires_at"], _iso(NOW + 7200))
        self.assertEqual(fake.ttls[request_key], 7200)
        self.assertEqual(fake.ttls[binding_key], 7200)
        self.assertEqual(fake.scan_calls, 0)

    def test_live_upgrade_backfill_restores_guard_and_index_without_extension(self) -> None:
        store = object.__new__(RedisRuntimeStateStore)
        fake = _ScriptedRedis()
        store.redis = fake
        store._tombstones_backfilled = False
        payload = _job_payload("queued")
        job_key = store._ns(store._job_key(JOB_ID))
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )
        fake.data[job_key] = json.dumps(payload)
        fake.ttls[job_key] = 444

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            store._backfill_live_job_request_bindings()

        self.assertEqual(json.loads(fake.data[request_key]), JOB_ID)
        binding = json.loads(fake.data[binding_key])
        self.assertEqual(binding["job_id"], JOB_ID)
        self.assertEqual(binding["expires_at"], _iso(NOW + 444))
        self.assertEqual(fake.ttls[request_key], 444)
        self.assertEqual(fake.ttls[binding_key], 444)
        self.assertEqual(fake.ttls[job_key], 444)
        self.assertEqual(fake.scan_calls, 1)

    def test_live_upgrade_backfill_fails_closed_on_duplicate_request_identity(self) -> None:
        store = object.__new__(RedisRuntimeStateStore)
        fake = _ScriptedRedis()
        store.redis = fake
        store._tombstones_backfilled = False
        first = _job_payload("queued")
        second = {
            **first,
            "job_id": "44444444-4444-4444-8444-444444444444",
        }
        first_key = store._ns(store._job_key(first["job_id"]))
        second_key = store._ns(store._job_key(second["job_id"]))
        fake.data[first_key] = json.dumps(first)
        fake.data[second_key] = json.dumps(second)
        fake.ttls[first_key] = 444
        fake.ttls[second_key] = 444

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            with self.assertRaisesRegex(
                RuntimeStateUnavailableError,
                "index conflict",
            ):
                store._backfill_live_job_request_bindings()

        live_job_keys = [
            key for key in fake.data if key.startswith(f"{store._ns('job')}:")
        ]
        self.assertCountEqual(live_job_keys, [first_key, second_key])

    def test_activation_and_nonterminal_write_keep_guard_and_index_deadlines_equal(self) -> None:
        reserved = {
            **_job_payload("reserving"),
            "reservation_token": "reservation-owner",
            "reservation_expires_at": NOW + 30,
        }
        store, fake, job_key = _store_with_job(reserved)
        request_key = store._ns(
            store._request_index_key("client-a", "correlation-original")
        )
        binding_key = store._ns(
            store._request_binding_key("client-a", "correlation-original")
        )

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            self.assertTrue(
                store.activate_job_reservation(
                    reserved,
                    reservation_token="reservation-owner",
                )
            )
            queued = json.loads(fake.data[job_key])
            queued["updated_at"] = _iso(NOW + 1)
            store.job_update(queued)

        self.assertEqual(fake.ttls[job_key], 86400)
        self.assertEqual(fake.ttls[request_key], 86400)
        self.assertEqual(fake.ttls[binding_key], 86400)
        binding = json.loads(fake.data[binding_key])
        self.assertEqual(binding["expires_at"], _iso(NOW + 86400))

    def test_native_result_and_tombstone_expiry_releases_redis_identity_once(self) -> None:
        current = _job_payload(
            "processing",
            claimed_by="worker-current",
            claim_expires_at=_iso(NOW + 60),
        )
        store, fake, job_key = _store_with_job(current)
        terminal = {
            **current,
            "status": "completed",
            "completed_at": _iso(NOW),
        }
        candidate = _job_payload("reserving")
        request_key = store._ns(
            store._request_index_key(candidate["client_id"], candidate["request_id"])
        )
        tombstone_key = store._ns(store._job_tombstone_key(JOB_ID))
        binding_key = store._ns(
            store._request_binding_key(
                candidate["client_id"],
                candidate["request_id"],
            )
        )

        with patch.object(runtime_state_module.time, "time", return_value=NOW):
            self.assertTrue(
                store.job_update_terminal_if_claim_owner(
                    terminal,
                    worker_id="worker-current",
                )
            )
            fake.data.pop(job_key)
            self.assertEqual(
                store.reserve_job(candidate, lease_seconds=30).outcome,
                "expired",
            )
            fake.data.pop(tombstone_key)
            fake.data.pop(request_key)
            fake.data.pop(binding_key)
            first_after_full_expiry = store.reserve_job(candidate, lease_seconds=30)
            second_after_full_expiry = store.reserve_job(candidate, lease_seconds=30)

        self.assertEqual(first_after_full_expiry.outcome, "owned")
        self.assertEqual(second_after_full_expiry.outcome, "pending")

    def test_worker_that_loses_terminal_cas_does_not_purge_or_release_successor_state(self) -> None:
        job = job_from_payload(
            {
                **_job_payload(
                    "processing",
                    claimed_by="worker-stale",
                    claim_expires_at=_iso(NOW + 60),
                ),
                "spool_path": "opaque-spool-key",
                "concurrency_token": "concurrency-token",
            }
        )

        async def successful_extraction(_payloads):
            return {"document_result_type": "other", "other_result": {"entities": []}}

        with patch("services.job_worker.get_job", return_value=job), patch(
            "services.job_worker.extend_job_spool_retention", return_value=True
        ), patch(
            "services.job_worker.load_job_spool",
            return_value=[UploadedFilePayload("synthetic.txt", "text/plain", b"body")],
        ), patch(
            "services.job_worker.extend_job_claim", return_value=True
        ), patch(
            "services.job_worker.execute_job_extraction",
            new=successful_extraction,
        ), patch(
            "services.job_worker.update_job",
            return_value=None,
        ) as update, patch(
            "services.job_worker.purge_job_spool"
        ) as purge, patch(
            "services.job_worker.release_job_claim"
        ) as release_claim, patch(
            "services.auth_service.release_concurrent_job_slot"
        ) as release_slot:
            asyncio.run(_process_claimed_job(JOB_ID, "worker-stale"))

        self.assertEqual(update.call_args.kwargs["expected_claimed_by"], "worker-stale")
        purge.assert_not_called()
        release_claim.assert_not_called()
        release_slot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
