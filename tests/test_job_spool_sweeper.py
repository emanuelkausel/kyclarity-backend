"""Privacy and filesystem-safety tests for proactive spool cleanup."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from config.runtime import UploadedFilePayload
from services import job_spool_service as spool_module
from services.job_spool_service import (
    FilesystemJobSpoolStore,
    JobSpoolUnavailableError,
    SQLiteJobSpoolStore,
)


def _payload() -> list[UploadedFilePayload]:
    return [UploadedFilePayload("synthetic.txt", "text/plain", b"synthetic")]


class FilesystemJobSpoolSweeperTests(unittest.TestCase):
    def test_sweep_is_bounded_and_advances_through_directory(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ), patch("services.job_spool_service.time.time", return_value=100.0):
            store = FilesystemJobSpoolStore(temporary_root)
            for index in range(3):
                store.create(f"job-{index}", _payload())

            first = store.sweep_expired(limit=2, now=111.0)
            second = store.sweep_expired(limit=2, now=111.0)

            self.assertEqual((first.scanned, first.removed), (2, 2))
            self.assertEqual((second.scanned, second.removed), (1, 1))
            self.assertTrue(second.completed_cycle)
            self.assertEqual(list(Path(temporary_root).iterdir()), [])
            store.close()

    def test_claim_extension_keeps_spool_past_nominal_expiry(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ):
            with patch("services.job_spool_service.time.time", return_value=100.0):
                store = FilesystemJobSpoolStore(temporary_root)
                spool_ref = store.create("active-job", _payload())
            with patch("services.job_spool_service.time.time", return_value=105.0):
                self.assertTrue(store.extend(spool_ref, ttl_seconds=20.0))

            result = store.sweep_expired(limit=10, now=111.0)

            self.assertEqual(result.removed, 0)
            with patch("services.job_spool_service.time.time", return_value=111.0):
                self.assertEqual(len(store.load(spool_ref)), 1)
            store.close()

    def test_sweeper_revalidates_after_racing_filesystem_extension(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ):
            with patch("services.job_spool_service.time.time", return_value=100.0):
                store = FilesystemJobSpoolStore(temporary_root)
                spool_ref = store.create("racing-job", _payload())
            contender = FilesystemJobSpoolStore(temporary_root)
            original_read_manifest = store._read_manifest
            extension_performed = False

            def racing_manifest_read(spool_dir: Path):
                nonlocal extension_performed
                document = original_read_manifest(spool_dir)
                if not extension_performed:
                    extension_performed = True
                    with patch(
                        "services.job_spool_service.time.time",
                        return_value=105.0,
                    ):
                        self.assertTrue(contender.extend(spool_ref, ttl_seconds=20.0))
                return document

            with patch.object(store, "_read_manifest", side_effect=racing_manifest_read):
                result = store.sweep_expired(limit=10, now=111.0)

            self.assertTrue(extension_performed)
            self.assertEqual(result.removed, 0)
            with patch("services.job_spool_service.time.time", return_value=111.0):
                self.assertTrue(store.exists(spool_ref))
            contender.close()
            store.close()

    def test_sweep_defers_without_scanning_after_monotonic_deadline(self) -> None:
        with TemporaryDirectory() as temporary_root:
            store = FilesystemJobSpoolStore(temporary_root)
            store.create("pending-job", _payload())
            with patch(
                "services.job_spool_service.time.monotonic",
                side_effect=[10.0, 10.1],
            ):
                result = store.sweep_expired(
                    limit=10,
                    now=0.0,
                    time_budget_seconds=0.05,
                )

            self.assertEqual(result.scanned, 0)
            self.assertTrue(result.deferred)
            self.assertTrue(store.exists("fs:pending-job"))
            store.close()

    def test_load_stops_at_fixed_limits_if_blob_grows_after_stat(self) -> None:
        with TemporaryDirectory() as temporary_root:
            store = FilesystemJobSpoolStore(temporary_root)
            spool_ref = store.create(
                "growing-job",
                [UploadedFilePayload("synthetic.txt", "text/plain", b"four")],
            )
            blob_path = Path(temporary_root) / "growing-job" / "00.bin"
            blob_path.write_bytes(b"0123456789abcdef")
            original_lstat = Path.lstat

            def masked_lstat(path: Path):
                value = original_lstat(path)
                if path == blob_path:
                    fields = list(value)
                    fields[6] = 4
                    return os.stat_result(fields)
                return value

            with patch.object(Path, "lstat", masked_lstat), patch.object(
                spool_module, "MAX_UPLOAD_SIZE_BYTES", 8
            ), patch.object(
                spool_module, "JOB_SPOOL_MAX_TOTAL_BYTES", 12
            ), patch.object(
                spool_module, "JOB_SPOOL_READ_CHUNK_BYTES", 3
            ):
                loaded = store.load(spool_ref)

            self.assertEqual(loaded, [])
            self.assertFalse((Path(temporary_root) / "growing-job").exists())
            store.close()

    def test_old_invalid_manifest_is_removed_but_recent_partial_write_is_kept(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_ORPHAN_GRACE_SECONDS": "10"},
            clear=False,
        ):
            root = Path(temporary_root)
            old_orphan = root / "old-orphan"
            old_orphan.mkdir()
            (old_orphan / "manifest.json").write_text("not-json", encoding="utf-8")
            os.utime(old_orphan, (100.0, 100.0))
            recent_partial = root / "recent-partial"
            recent_partial.mkdir()
            os.utime(recent_partial, (195.0, 195.0))
            store = FilesystemJobSpoolStore(temporary_root)

            result = store.sweep_expired(limit=10, now=200.0)

            self.assertEqual(result.removed, 1)
            self.assertFalse(old_orphan.exists())
            self.assertTrue(recent_partial.exists())
            store.close()

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support required")
    def test_sweep_unlinks_symlink_without_touching_target(self) -> None:
        with TemporaryDirectory() as temporary_root, TemporaryDirectory() as outside_root:
            outside_marker = Path(outside_root) / "must-remain"
            outside_marker.write_text("synthetic", encoding="utf-8")
            link_path = Path(temporary_root) / "linked-spool"
            os.symlink(outside_root, link_path)
            store = FilesystemJobSpoolStore(temporary_root)

            result = store.sweep_expired(limit=1, now=200.0)

            self.assertEqual(result.removed, 1)
            self.assertFalse(link_path.exists())
            self.assertTrue(outside_marker.exists())
            store.purge("fs:../../outside")
            self.assertTrue(outside_marker.exists())
            store.close()

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink support required")
    def test_symlink_root_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary_parent, TemporaryDirectory() as target:
            link_path = Path(temporary_parent) / "spool-link"
            os.symlink(target, link_path)
            with self.assertRaises(JobSpoolUnavailableError):
                FilesystemJobSpoolStore(str(link_path))


class SQLiteJobSpoolSweeperTests(unittest.TestCase):
    def test_sqlite_sweep_physically_deletes_only_one_bounded_batch(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ), patch("services.job_spool_service.time.time", return_value=100.0):
            database_path = str(Path(temporary_root) / "spool.sqlite3")
            store = SQLiteJobSpoolStore(database_path)
            for index in range(3):
                store.create(f"job-{index}", _payload())

            first = store.sweep_expired(limit=2, now=111.0)
            with sqlite3.connect(database_path) as connection:
                remaining_after_first = connection.execute(
                    "SELECT COUNT(*) FROM job_spool"
                ).fetchone()[0]
            second = store.sweep_expired(limit=2, now=111.0)
            with sqlite3.connect(database_path) as connection:
                remaining_after_second = connection.execute(
                    "SELECT COUNT(*) FROM job_spool"
                ).fetchone()[0]

            self.assertEqual((first.scanned, first.removed), (2, 2))
            self.assertEqual(remaining_after_first, 1)
            self.assertEqual((second.scanned, second.removed), (1, 1))
            self.assertEqual(remaining_after_second, 0)
            store.close()

    def test_claim_extension_keeps_sqlite_row_past_nominal_expiry(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ):
            store = SQLiteJobSpoolStore(str(Path(temporary_root) / "spool.sqlite3"))
            with patch("services.job_spool_service.time.time", return_value=100.0):
                spool_ref = store.create("active-job", _payload())
            with patch("services.job_spool_service.time.time", return_value=105.0):
                self.assertTrue(store.extend(spool_ref, ttl_seconds=20.0))

            result = store.sweep_expired(limit=10, now=111.0)

            self.assertEqual(result.removed, 0)
            with patch("services.job_spool_service.time.time", return_value=111.0):
                self.assertEqual(len(store.load(spool_ref)), 1)
            store.close()

    def test_sqlite_delete_revalidates_a_racing_claim_extension(self) -> None:
        with TemporaryDirectory() as temporary_root, patch.dict(
            os.environ,
            {"JOB_SPOOL_TTL_SECONDS": "10"},
            clear=False,
        ):
            database_path = str(Path(temporary_root) / "spool.sqlite3")
            store = SQLiteJobSpoolStore(database_path)
            contender = SQLiteJobSpoolStore(database_path)
            with patch("services.job_spool_service.time.time", return_value=100.0):
                spool_ref = store.create("racing-job", _payload())
            original_delete = store._delete_selected_expired

            def extend_before_delete(keys: list[str], *, now: float) -> int:
                with patch("services.job_spool_service.time.time", return_value=105.0):
                    self.assertTrue(contender.extend(spool_ref, ttl_seconds=20.0))
                return original_delete(keys, now=now)

            with patch.object(
                store,
                "_delete_selected_expired",
                side_effect=extend_before_delete,
            ):
                result = store.sweep_expired(limit=10, now=111.0)

            self.assertEqual((result.scanned, result.removed), (1, 0))
            with patch("services.job_spool_service.time.time", return_value=111.0):
                self.assertTrue(store.exists(spool_ref))
            contender.close()
            store.close()


if __name__ == "__main__":
    unittest.main()
