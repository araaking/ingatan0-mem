"""Opening a database twice in one process must not release the first connection's lock.

On POSIX, closing any descriptor of a file drops every `fcntl` lock the process holds on it.
When `connect` opened and closed the file itself, a server that connected a second time (the
embedding worker, HTTP mode, a second business) lost its lock; the next hook process then took
itself for the last user and deleted the `-wal`, and what the server saved afterwards went to a
deleted file: lost, or written over newer pages.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ingatan import db, facts
from ingatan.db import backup, health
from ingatan.scope import Scope, db_path, open_context

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX advisory locks")

HOOK = """
import sys
from pathlib import Path
from ingatan import facts
from ingatan.scope import Scope, open_context
scope = Scope(business="tokoku", agent="hook", home=Path(sys.argv[1]))
with open_context(scope, borrowed=True) as ctx:
    facts.remember(ctx, "catatan dari hook", kind="stable")
"""
COUNT = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
print(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
print(conn.execute("PRAGMA integrity_check").fetchone()[0])
"""


def _run(code: str, arg: Path) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", code, str(arg)], capture_output=True, text=True, check=True
    )
    return done.stdout.split()


def test_a_second_connection_keeps_the_wal_shared_with_other_processes(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="server", home=tmp_path)
    path = db_path(tmp_path, "tokoku")
    with open_context(scope) as server:
        with open_context(scope):
            pass  # what the embedding worker does
        _run(HOOK, tmp_path)
        assert path.with_name(path.name + "-wal").exists()
        facts.remember(server, "ditulis setelah hook selesai", kind="stable")
        assert _run(COUNT, path) == ["2", "ok"]


def test_connect_never_opens_an_existing_database_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tokoku.db"
    db.connect(path).close()
    real_open = os.open
    opened: list[str] = []

    def spy(target: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(target, flags, *args, **kwargs)  # type: ignore[arg-type]
        opened.append(str(target))
        return fd

    monkeypatch.setattr(os, "open", spy)
    db.connect(path).close()
    backup._precreate_private(path, exclusive=False)  # pyright: ignore[reportPrivateUsage]
    assert str(path) not in opened


@pytest.mark.parametrize("linked", ["folder", "file"])
def test_a_new_database_behind_a_symlink_is_still_private(tmp_path: Path, linked: str) -> None:
    real = tmp_path / "asli"
    real.mkdir()
    if linked == "folder":
        (tmp_path / "tautan").symlink_to(real)
        path = tmp_path / "tautan" / "tokoku.db"
    else:
        path = tmp_path / "tokoku.db"
        path.symlink_to(real / "tokoku.db")
    before = os.umask(0o022)
    try:
        db.connect(path).close()
    finally:
        os.umask(before)
    assert (real / "tokoku.db").stat().st_mode & 0o777 == 0o600


RESTORING = """
import sys, time
from pathlib import Path
from ingatan.db import lock
home = Path(sys.argv[1])
path = home / "tokoku.db"
with lock.exclusive(home, [path]):
    path.rename(home / "tokoku.tmp")
    print("away", flush=True)
    time.sleep(1.0)
    (home / "tokoku.tmp").rename(path)
"""


def test_a_file_that_is_away_during_a_restore_is_not_reported_as_lost(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="server", home=tmp_path)
    with open_context(scope) as ctx:
        facts.remember(ctx, "jam buka toko 08.00", kind="stable")
    restore = subprocess.Popen(
        [sys.executable, "-c", RESTORING, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    assert restore.stdout is not None and restore.stdout.readline() == "away\n"

    with open_context(scope) as ctx:  # waits for the restore instead of judging half of it
        assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 1

    assert restore.wait(timeout=30) == 0
    restore.stdout.close()
    assert health.read(tmp_path) == {}
