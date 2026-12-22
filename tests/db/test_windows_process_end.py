"""What a process that just ended leaves behind for a moment, on Windows above all."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ingatan import db
from ingatan.db import lock


def test_an_ended_process_is_not_alive_while_its_handle_is_held() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)
    assert lock.process_alive(child.pid)
    child.communicate(b"")
    # `child` still holds the Windows process handle here.
    assert not lock.process_alive(child.pid)
    assert lock.process_alive(os.getpid())


def test_a_leftover_copy_goes_even_if_its_process_id_is_in_use_again(tmp_path: Path) -> None:
    (tmp_path / "backups").mkdir()
    snapshot = tmp_path / "backups" / f"pre-migrate-tokoku-v3.{os.getpid()}.db"
    work = tmp_path / f".repair-{os.getpid()}-abc"
    kept = tmp_path / "backups" / "pre-migrate-tokoku-v3.db"  # of an upgrade that failed
    work.mkdir()
    for path in (snapshot, work / "tokoku.db", kept):
        path.write_text("salinan", encoding="utf-8")
    db.sweep_leftovers(tmp_path)
    assert snapshot.exists() and work.exists()  # may be this process at work
    long_ago = time.time() - 7200
    for path in (snapshot, work, kept):
        os.utime(path, (long_ago, long_ago))
    db.sweep_leftovers(tmp_path)
    assert not snapshot.exists() and not work.exists() and kept.exists()


class _Flaky:
    """A connection whose `journal_mode` pragma fails a number of times."""

    def __init__(self, failures: int) -> None:
        self.failures = failures

    def execute(self, _sql: str) -> None:
        if self.failures:
            self.failures -= 1
            raise sqlite3.OperationalError("disk I/O error")


def test_a_passing_io_error_is_retried_on_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    enable: Any = db._enable_wal  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(db.os, "name", "nt")
    passing = _Flaky(3)
    enable(passing)
    assert passing.failures == 0
    monkeypatch.setattr(db, "_WINDOWS_IO_PATIENCE", 0.05)
    with pytest.raises(sqlite3.OperationalError):  # a disk that keeps failing is reported
        enable(_Flaky(10_000))
    monkeypatch.setattr(db.os, "name", "posix")
    with pytest.raises(sqlite3.OperationalError):
        enable(_Flaky(1))
