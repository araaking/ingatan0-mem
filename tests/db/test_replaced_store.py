"""A database file that is moved, replaced or loses its `-wal` while a process has it open.

SQLite follows the open file, not the path. A server whose store was replaced under it kept
answering from the old copy, said "Saved as f_..." and wrote to a file nobody opens again.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from ingatan import db, facts
from ingatan.errors import StoreReplacedError
from ingatan.scope import Context, Scope, db_path, open_context

posix = pytest.mark.skipif(os.name == "nt", reason="an open file cannot be replaced on Windows")

HOOK = """
import sys
from pathlib import Path
from ingatan import facts
from ingatan.scope import Scope, open_context
scope = Scope(business="tokoku", agent="hook", home=Path(sys.argv[1]))
with open_context(scope, borrowed=True) as ctx:
    facts.remember(ctx, "catatan dari hook", kind="stable")
"""


def spare_copy(path: Path) -> Path:
    """A copy of the database `path` as a backup holds it: one file, no log."""
    target = path.with_suffix(".spare")
    source = sqlite3.connect(path)
    copy = sqlite3.connect(target)
    source.backup(copy)
    copy.execute("PRAGMA journal_mode = DELETE")
    copy.close()
    source.close()
    return target


def sidecar(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def drop_log(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar(path, suffix).unlink(missing_ok=True)


def texts(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return {str(r[0]) for r in conn.execute("SELECT text FROM facts")}
    finally:
        conn.close()


@posix
@pytest.mark.parametrize("how", ["replaced", "moved", "log deleted"])
def test_a_replaced_file_is_noticed_and_gets_no_commit(ctx: Context, how: str) -> None:
    facts.remember(ctx, "ongkir ke Bandung 15000", kind="stable")
    path = db_path(ctx.scope.home, "tokoku")
    assert not db.was_replaced(ctx.business) and not db.was_replaced(ctx.glob)

    old = path.with_name("lama.bin")
    if how == "log deleted":
        drop_log(path)
    else:
        spare = spare_copy(path)
        path.rename(old)
        if how == "replaced":
            spare.rename(path)

    assert db.was_replaced(ctx.business) and not db.was_replaced(ctx.glob)
    with pytest.raises(StoreReplacedError, match="was not saved"):
        facts.remember(ctx, "gudang pindah ke Jalan Melati", kind="stable")
    assert not ctx.business.in_transaction
    count = ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0]
    assert count == 1  # the old file was not written either


@posix
def test_a_replaced_file_stops_a_change_that_spans_both_files(ctx: Context) -> None:
    fact_id = facts.remember(ctx, "jam buka toko 08.00", tier="global", kind="stable").fact_id
    assert fact_id is not None
    path = db_path(ctx.scope.home, "tokoku")
    spare = spare_copy(path)
    os.replace(spare, path)

    with pytest.raises(StoreReplacedError):
        facts.forget(ctx, fact_id, by_user=True)

    row = ctx.glob.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row is not None and row["text"] == "jam buka toko 08.00"


@posix
def test_the_log_of_a_moved_file_goes_with_it_and_not_into_the_new_one(ctx: Context) -> None:
    home = ctx.scope.home
    path = db_path(home, "tokoku")
    facts.remember(ctx, "ada di cadangan", kind="stable")
    spare = spare_copy(path)
    facts.remember(ctx, "ditulis setelah cadangan", kind="stable")
    old = home / "lama.bin"
    path.rename(old)  # its -wal stays behind, beside a file it does not belong to
    spare.rename(path)
    assert sidecar(path, "-wal").stat().st_size > 0

    db.release_replaced(ctx.business)

    assert texts(old) == {"ada di cadangan", "ditulis setelah cadangan"}
    with open_context(ctx.scope) as fresh:
        facts.remember(fresh, "sesudah diganti", kind="stable")
    assert texts(path) == {"ada di cadangan", "sesudah diganti"}


@posix
def test_a_deleted_log_is_copied_into_the_database_before_it_is_lost(ctx: Context) -> None:
    path = db_path(ctx.scope.home, "tokoku")
    facts.remember(ctx, "hanya ada di wal", kind="stable")
    drop_log(path)

    db.release_replaced(ctx.business)

    assert db.was_replaced(ctx.business)  # closed: the caller has to open it again
    assert texts(path) == {"hanya ada di wal"}


@posix
def test_no_second_connection_beside_one_with_a_deleted_log(ctx: Context) -> None:
    """SQLite shares one log index per file and process: the second connection would use the
    index of the deleted log and take the write lock at the same time as another process."""
    path = db_path(ctx.scope.home, "tokoku")
    facts.remember(ctx, "ditulis server", kind="stable")
    drop_log(path)

    with pytest.raises(StoreReplacedError, match="restart the Ingatan server"):
        open_context(ctx.scope)

    db.release_replaced(ctx.business)
    with open_context(ctx.scope) as fresh:
        subprocess.run([sys.executable, "-c", HOOK, str(ctx.scope.home)], check=True)
        facts.remember(fresh, "ditulis setelah hook", kind="stable")
    assert texts(path) == {"ditulis server", "catatan dari hook", "ditulis setelah hook"}


@posix
def test_a_hook_that_started_a_new_log_leaves_a_readable_database(ctx: Context) -> None:
    path = db_path(ctx.scope.home, "tokoku")
    facts.remember(ctx, "ditulis server", kind="stable")
    drop_log(path)
    subprocess.run([sys.executable, "-c", HOOK, str(ctx.scope.home)], check=True)

    db.release_replaced(ctx.business)

    with open_context(ctx.scope) as fresh:
        facts.remember(fresh, "sesudahnya", kind="stable")
    assert "sesudahnya" in texts(path)


def test_the_check_is_two_stat_calls_and_opens_nothing(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts.remember(ctx, "satu fakta", kind="stable")
    asked: list[str] = []
    real_stat = os.stat

    def stat(path: str, *args: object, **kwargs: object) -> os.stat_result:
        asked.append(str(path))
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    def refuse(*args: object, **kwargs: object) -> int:
        raise AssertionError("opening a database file drops the SQLite locks of this process")

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "open", refuse)
    monkeypatch.setattr("builtins.open", refuse)
    assert not db.was_replaced(ctx.business)
    names = [os.path.basename(p) for p in asked]
    assert names == ([] if os.name == "nt" else ["tokoku.db", "tokoku.db-wal"])


def test_windows_is_never_asked(ctx: Context, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: str) -> None:
        raise AssertionError("os.stat opens a handle on Windows, and there is nothing to find")

    monkeypatch.setattr(db, "_file_id", refuse)
    monkeypatch.setattr(db.os, "name", "nt")
    replaced = db.was_replaced(ctx.business)
    monkeypatch.undo()
    assert not replaced


def test_connections_that_are_not_part_of_a_store_are_left_alone(tmp_path: Path) -> None:
    memory = sqlite3.connect(":memory:")
    assert not db.was_replaced(memory)
    db.release_replaced(memory)
    assert memory.execute("SELECT 1").fetchone() == (1,)
    memory.close()
    built = db.connect(tmp_path / "work" / "kandidat.db", track=False)
    assert not db.was_replaced(built)
    built.close()


@posix
def test_an_ordinary_life_of_a_connection_is_not_mistaken_for_a_replacement(
    ingatan_home: Path,
) -> None:
    """Checkpoints, other processes coming and going, and a linked data folder."""
    real = ingatan_home.with_name("asli")
    real.mkdir()
    ingatan_home.symlink_to(real)
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with open_context(scope) as ctx:
        for n in range(3):
            facts.remember(ctx, f"fakta nomor {n}", kind="stable")
            subprocess.run([sys.executable, "-c", HOOK, str(ingatan_home)], check=True)
            ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            with open_context(scope):
                pass
            assert not any(db.was_replaced(conn) for conn in ctx.connections())


def test_a_file_can_be_opened_while_its_last_connection_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the last connection makes SQLite delete the `-wal`. That one is not lost: an HTTP
    server that reopened a scope it was just closing answered 503."""
    target = tmp_path / "tokoku.db"
    first = db.connect(target)
    first.execute("CREATE TABLE t (x)")
    guard = db._OPEN_GUARD
    opened: list[sqlite3.Connection] = []

    class OtherThreadFirst:
        """Another thread opens the file just before `close` takes the connection off the list."""

        def __enter__(self) -> None:
            monkeypatch.setattr(db, "_OPEN_GUARD", guard)
            opened.append(db.connect(target))
            guard.acquire()

        def __exit__(self, *_exc: object) -> None:
            guard.release()

    monkeypatch.setattr(db, "_OPEN_GUARD", OtherThreadFirst())
    first.close()
    assert opened[0].execute("SELECT count(*) FROM t").fetchone()[0] == 0
    opened[0].close()
    assert not db._OPEN_CONNECTIONS & {first, *opened}
