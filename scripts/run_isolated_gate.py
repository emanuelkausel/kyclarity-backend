#!/usr/bin/env python3
"""Run a test or gate command with disposable state and blocked networking.

The application resolves its SQLite paths while modules are imported.  A
parent-process launcher is therefore the only reliable way to isolate both
targeted tests and discovery-based suites without changing production
defaults.  The child process also receives a temporary ``sitecustomize``
module which rejects socket connections before transport can begin.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
_NETWORK_AUDIT_FILENAME = "network-attempts.log"
_BOOTSTRAP_SOURCE = '''\
import os
import socket


if os.environ.get("KYCLARITY_BLOCK_NETWORK") == "1":
    _audit_path = os.environ.get("KYCLARITY_NETWORK_AUDIT_PATH")

    def _blocked_network(*args, **kwargs):
        if _audit_path:
            with open(_audit_path, "a", encoding="utf-8") as audit_file:
                audit_file.write("blocked_socket_connection\\n")
        raise RuntimeError("External network access is disabled for this test/gate run.")

    socket.create_connection = _blocked_network
    socket.getaddrinfo = _blocked_network
    socket.gethostbyaddr = _blocked_network
    socket.gethostbyname = _blocked_network
    socket.gethostbyname_ex = _blocked_network
    socket.getnameinfo = _blocked_network
    socket.socket.connect = _blocked_network
    socket.socket.connect_ex = _blocked_network
    socket.socket.sendto = _blocked_network
    if hasattr(socket.socket, "sendmsg"):
        socket.socket.sendmsg = _blocked_network
'''


@dataclass(frozen=True)
class IsolatedGateResult:
    """Non-sensitive execution facts retained after temporary state is gone."""

    returncode: int
    external_network_attempts: int
    temporary_root: str


def _prepare_environment(
    temporary_root: Path,
    *,
    base_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the child environment before any application module is imported."""

    environment = dict(os.environ if base_environment is None else base_environment)
    bootstrap_dir = temporary_root / "bootstrap"
    scratch_dir = temporary_root / "scratch"
    spool_dir = temporary_root / "job-spool"
    bytecode_dir = temporary_root / "pycache"
    for directory in (bootstrap_dir, scratch_dir, spool_dir, bytecode_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (bootstrap_dir / "sitecustomize.py").write_text(_BOOTSTRAP_SOURCE, encoding="utf-8")

    existing_pythonpath = environment.get("PYTHONPATH", "")
    pythonpath_parts = [str(bootstrap_dir), str(REPO_ROOT)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)

    environment.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            "PYTHONPYCACHEPREFIX": str(bytecode_dir),
            "TMPDIR": str(scratch_dir),
            "TMP": str(scratch_dir),
            "TEMP": str(scratch_dir),
            "RUNTIME_STATE_BACKEND": "sqlite",
            "RUNTIME_STATE_SQLITE_PATH": str(temporary_root / "runtime-state.sqlite3"),
            "RUNTIME_STATE_REDIS_URL": "",
            "JOB_SPOOL_BACKEND": "sqlite",
            "JOB_SPOOL_SQLITE_PATH": str(temporary_root / "job-spool.sqlite3"),
            "JOB_SPOOL_DIR": str(spool_dir),
            "JOB_SPOOL_REDIS_URL": "",
            "REDIS_URL": "",
            # Some unit tests patch the already constructed SDK transport. A
            # clearly synthetic value permits client construction while the
            # socket blocker still makes every real transport impossible.
            "OPENAI_API_KEY": "synthetic-test-key-network-disabled",
            "ENABLE_AT_REGISTRY_CHECK": "false",
            "ENABLE_AT_REGISTRY_AUTO_ENRICHMENT": "false",
            "ENABLE_FIRMENAKTE_PROVIDER": "false",
            "FIRMENAKTE_API_KEY": "",
            "AT_REGISTRY_PROVIDER": "generic",
            "AT_REGISTRY_API_URL": "",
            "AT_REGISTRY_API_KEY": "",
            "KYCLARITY_BLOCK_NETWORK": "1",
            "KYCLARITY_NETWORK_AUDIT_PATH": str(temporary_root / _NETWORK_AUDIT_FILENAME),
        }
    )
    return environment


def run_isolated_command(
    command: Sequence[str],
    *,
    cwd: Path = REPO_ROOT,
    base_environment: Mapping[str, str] | None = None,
    temporary_parent: Path | None = None,
) -> IsolatedGateResult:
    """Execute one command and remove all runtime/test state in ``finally``."""

    if not command:
        raise ValueError("An isolated gate command is required.")

    repository_root = REPO_ROOT.resolve()
    if temporary_parent is not None and Path(temporary_parent).resolve().is_relative_to(
        repository_root
    ):
        # Reject the location before TemporaryDirectory can create even a
        # transient artifact inside the candidate worktree.
        raise ValueError("The isolated gate temporary parent must be outside the repository.")

    result: IsolatedGateResult | None = None
    with TemporaryDirectory(prefix="kyclarity-gate-", dir=temporary_parent) as raw_root:
        temporary_root = Path(raw_root).resolve()
        if temporary_root.is_relative_to(repository_root):
            # The default temp location follows the caller's environment. If
            # that environment points into the worktree, fail closed and let
            # the context manager remove the just-created empty directory.
            raise ValueError("The isolated gate temporary root must be outside the repository.")
        environment = _prepare_environment(
            temporary_root,
            base_environment=base_environment,
        )
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            env=environment,
            check=False,
        )
        audit_path = temporary_root / _NETWORK_AUDIT_FILENAME
        network_attempts = 0
        if audit_path.exists():
            network_attempts = sum(1 for line in audit_path.read_text(encoding="utf-8").splitlines() if line)
        returncode = completed.returncode if network_attempts == 0 else 1
        result = IsolatedGateResult(
            returncode=returncode,
            external_network_attempts=network_attempts,
            temporary_root=str(temporary_root),
        )

    # Returning outside the context guarantees the reported path no longer
    # exists and that child SQLite handles have already closed at process exit.
    assert result is not None
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a command with disposable runtime state and hard-blocked sockets."
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Missing command after --.", file=sys.stderr)
        return 2

    result = run_isolated_command(command)
    print(f"External network attempts: {result.external_network_attempts}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
