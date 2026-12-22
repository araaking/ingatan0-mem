"""What a process that just ended leaves behind for a moment, on Windows above all."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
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
