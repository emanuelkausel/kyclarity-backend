"""Regression coverage for disposable, network-blocked gate execution."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.run_isolated_gate import REPO_ROOT, _prepare_environment, run_isolated_command


class GateIsolationTests(unittest.TestCase):
    def test_environment_routes_all_mutable_state_outside_repository(self):
        with TemporaryDirectory(prefix="synthetic-gate-parent-") as parent:
            temporary_root = Path(parent) / "one-run"
            temporary_root.mkdir()
            environment = _prepare_environment(
                temporary_root,
                base_environment={"PATH": os.environ.get("PATH", "")},
            )

            for variable in (
                "RUNTIME_STATE_SQLITE_PATH",
                "JOB_SPOOL_SQLITE_PATH",
                "JOB_SPOOL_DIR",
                "TMPDIR",
                "PYTHONPYCACHEPREFIX",
                "KYCLARITY_NETWORK_AUDIT_PATH",
            ):
                self.assertTrue(Path(environment[variable]).is_relative_to(temporary_root))
            self.assertEqual(environment["RUNTIME_STATE_BACKEND"], "sqlite")
            self.assertEqual(environment["KYCLARITY_BLOCK_NETWORK"], "1")
            self.assertEqual(
                environment["OPENAI_API_KEY"],
                "synthetic-test-key-network-disabled",
            )
            self.assertEqual(environment["ENABLE_FIRMENAKTE_PROVIDER"], "false")

    def test_child_state_is_closed_and_removed_after_each_run(self):
        command = [
            sys.executable,
            "-c",
            (
                "from services.runtime_state_store import get_runtime_state_store; "
                "store = get_runtime_state_store(); store.ping()"
            ),
        ]
        with TemporaryDirectory(prefix="synthetic-gate-parent-") as parent:
            result = run_isolated_command(command, temporary_parent=Path(parent))
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.external_network_attempts, 0)
            self.assertFalse(Path(result.temporary_root).exists())
            self.assertEqual(list(Path(parent).iterdir()), [])

    def test_dns_and_udp_attempts_are_counted_and_fail_the_gate(self):
        child_source = """
import socket


def attempt(action):
    try:
        action()
    except RuntimeError:
        return True
    return False


actions = (
    lambda: socket.getaddrinfo("synthetic.invalid", 443),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(
        b"x", ("127.0.0.1", 9)
    ),
)
assert all(attempt(action) for action in actions)
"""
        command = [
            sys.executable,
            "-c",
            child_source,
        ]
        with TemporaryDirectory(prefix="synthetic-gate-parent-") as parent:
            result = run_isolated_command(command, temporary_parent=Path(parent))
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.external_network_attempts, 2)
            self.assertFalse(Path(result.temporary_root).exists())
            self.assertEqual(list(Path(parent).iterdir()), [])

    def test_in_repository_temporary_parent_is_rejected_without_artifacts(self):
        forbidden_parent = REPO_ROOT / ".synthetic-forbidden-gate-parent"
        self.assertFalse(forbidden_parent.exists())

        with self.assertRaisesRegex(ValueError, "outside the repository"):
            run_isolated_command(
                [sys.executable, "-c", "raise AssertionError('must not execute')"],
                temporary_parent=forbidden_parent,
            )

        self.assertFalse(forbidden_parent.exists())


if __name__ == "__main__":
    unittest.main()
