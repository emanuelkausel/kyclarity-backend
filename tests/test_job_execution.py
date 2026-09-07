"""Process-lifecycle tests for killable queued-job extraction."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from config.runtime import UploadedFilePayload, registry_job_id_ctx
from services.job_execution import (
    JobExecutionFailure,
    JobExecutionTimeout,
    execute_job_extraction,
)


PRIVATE_MARKER = "SYNTHETIC-PRIVATE-CHILD-CANARY"


def _successful_extractor(_payloads):
    return {"document_result_type": "other", "other_result": {"entities": []}}


def _registry_context_extractor(_payloads):
    return {"registry_job_id": registry_job_id_ctx.get()}


def _private_failure_extractor(_payloads):
    raise RuntimeError(PRIVATE_MARKER)


def _ignoring_extractor(payloads):
    marker_root = Path(payloads[0].filename)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (marker_root / "pid").write_text(str(os.getpid()), encoding="ascii")
    time.sleep(30)
    (marker_root / "completed").write_text(PRIVATE_MARKER, encoding="utf-8")
    return {"unexpected": True}


def _abrupt_exit_extractor(payloads):
    marker_root = Path(payloads[0].filename)
    (marker_root / "pid").write_text(str(os.getpid()), encoding="ascii")
    os._exit(17)


def _delayed_descendant(marker_root: str):
    root = Path(marker_root)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (root / "descendant-pid").write_text(str(os.getpid()), encoding="ascii")
    time.sleep(30)
    (root / "descendant-completed").write_text(PRIVATE_MARKER, encoding="utf-8")


def _exit_while_descendant_runs_extractor(payloads):
    marker_root = str(Path(payloads[0].filename))
    descendant = multiprocessing.get_context("spawn").Process(
        target=_delayed_descendant,
        args=(marker_root,),
    )
    descendant.start()
    deadline = time.monotonic() + 10
    while not (Path(marker_root) / "descendant-pid").exists():
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    os._exit(18)


@unittest.skipUnless("spawn" in multiprocessing.get_all_start_methods(), "requires spawn")
class JobExecutionProcessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # This is deliberately the production context. A fork-only test can
        # conceal import and pickling failures in the real worker executable.
        self.process_context = multiprocessing.get_context("spawn")

    async def test_child_returns_completed_payload(self) -> None:
        result = await execute_job_extraction(
            [UploadedFilePayload("synthetic.txt", "text/plain", b"synthetic")],
            timeout_seconds=10,
            request_id="synthetic-request",
            extractor=_successful_extractor,
            process_context=self.process_context,
        )

        self.assertEqual(result["document_result_type"], "other")

    async def test_spawn_child_receives_registry_job_context(self) -> None:
        registry_token = registry_job_id_ctx.set("synthetic-registry-job")
        try:
            result = await execute_job_extraction(
                [UploadedFilePayload("synthetic.txt", "text/plain", b"synthetic")],
                timeout_seconds=10,
                request_id="synthetic-request",
                extractor=_registry_context_extractor,
                process_context=self.process_context,
            )
        finally:
            registry_job_id_ctx.reset(registry_token)

        self.assertEqual(result["registry_job_id"], "synthetic-registry-job")

    async def test_child_failure_crosses_boundary_only_as_safe_projection(self) -> None:
        with self.assertRaises(JobExecutionFailure) as raised:
            await execute_job_extraction(
                [UploadedFilePayload("synthetic.txt", "text/plain", b"synthetic")],
                timeout_seconds=10,
                request_id="synthetic-request",
                extractor=_private_failure_extractor,
                process_context=self.process_context,
            )

        serialized = json.dumps(raised.exception.public_error)
        self.assertNotIn(PRIVATE_MARKER, serialized)
        self.assertEqual(raised.exception.public_error["code"], "processing_error")

    async def test_hard_timeout_reaps_child_and_next_job_succeeds(self) -> None:
        with TemporaryDirectory() as temporary_root, patch(
            "services.job_execution.JOB_CHILD_TERMINATE_GRACE_SECONDS",
            0.1,
        ):
            marker_root = Path(temporary_root)
            payload = UploadedFilePayload(str(marker_root), "text/plain", b"synthetic")
            with self.assertRaises(JobExecutionTimeout):
                await execute_job_extraction(
                    [payload],
                    timeout_seconds=3,
                    request_id="synthetic-request",
                    extractor=_ignoring_extractor,
                    process_context=self.process_context,
                )

            child_pid = int((marker_root / "pid").read_text(encoding="ascii"))
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            self.assertFalse((marker_root / "completed").exists())

            # The same worker event loop remains usable after the forced kill,
            # and the timed-out child cannot perform a delayed side effect.
            result = await execute_job_extraction(
                [UploadedFilePayload("synthetic.txt", "text/plain", b"next")],
                timeout_seconds=10,
                request_id="synthetic-next-request",
                extractor=_successful_extractor,
                process_context=self.process_context,
            )
            await asyncio.sleep(0.2)
            self.assertEqual(result["document_result_type"], "other")
            self.assertFalse((marker_root / "completed").exists())

    async def test_task_cancellation_also_reaps_child(self) -> None:
        with TemporaryDirectory() as temporary_root, patch(
            "services.job_execution.JOB_CHILD_TERMINATE_GRACE_SECONDS",
            0.1,
        ):
            marker_root = Path(temporary_root)
            payload = UploadedFilePayload(str(marker_root), "text/plain", b"synthetic")
            task = asyncio.create_task(
                execute_job_extraction(
                    [payload],
                    timeout_seconds=30,
                    request_id="synthetic-request",
                    extractor=_ignoring_extractor,
                    process_context=self.process_context,
                )
            )
            pid_file = marker_root / "pid"
            pid_deadline = time.monotonic() + 10.0
            child_pid: int | None = None
            while time.monotonic() < pid_deadline:
                try:
                    candidate_pid = int(pid_file.read_text(encoding="ascii").strip())
                except (FileNotFoundError, ValueError):
                    await asyncio.sleep(0.01)
                    continue
                if candidate_pid > 0:
                    child_pid = candidate_pid
                    break
                await asyncio.sleep(0.01)
            if child_pid is None:
                self.fail("child PID file did not contain a valid PID before the deadline")

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            self.assertFalse((marker_root / "completed").exists())

    async def test_early_child_eof_is_joined_and_safely_reported(self) -> None:
        with TemporaryDirectory() as temporary_root:
            marker_root = Path(temporary_root)
            with self.assertRaises(JobExecutionFailure):
                await execute_job_extraction(
                    [UploadedFilePayload(str(marker_root), "text/plain", b"synthetic")],
                    timeout_seconds=10,
                    request_id="synthetic-request",
                    extractor=_abrupt_exit_extractor,
                    process_context=self.process_context,
                )

            child_pid = int((marker_root / "pid").read_text(encoding="ascii"))
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    async def test_exited_direct_child_cannot_leave_a_live_descendant(self) -> None:
        with TemporaryDirectory() as temporary_root, patch(
            "services.job_execution.JOB_CHILD_TERMINATE_GRACE_SECONDS",
            0.1,
        ):
            marker_root = Path(temporary_root)
            with self.assertRaises(JobExecutionFailure):
                await execute_job_extraction(
                    [UploadedFilePayload(str(marker_root), "text/plain", b"synthetic")],
                    timeout_seconds=10,
                    request_id="synthetic-request",
                    extractor=_exit_while_descendant_runs_extractor,
                    process_context=self.process_context,
                )

            descendant_pid = int(
                (marker_root / "descendant-pid").read_text(encoding="ascii")
            )
            for _ in range(150):
                try:
                    os.kill(descendant_pid, 0)
                except ProcessLookupError:
                    break
                await asyncio.sleep(0.02)
            else:
                self.fail("extraction descendant remained alive after direct-child EOF")
            self.assertFalse((marker_root / "descendant-completed").exists())


if __name__ == "__main__":
    unittest.main()
