"""Damage recognition, the marker, the pre-upgrade snapshot and the pending scrub."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from tests import damage

from ingatan import db, facts
from ingatan.db import health, scrub
from ingatan.errors import SchemaError, ScrubPendingError
from ingatan.scope import Context, db_path

READER = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("BEGIN")
conn.execute("SELECT count(*) FROM facts").fetchone()
print("reading", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize(
    ("error", "damaged"),
    [
        (sqlite3.DatabaseError("database disk image is malformed"), True),
        (sqlite3.DatabaseError("file is not a database"), True),
        (sqlite3.OperationalError("database is locked"), False),
        (sqlite3.OperationalError("no such table: x"), False),
        (sqlite3.IntegrityError("UNIQUE constraint failed"), False),
        (ValueError("malformed"), False),
    ],
)
def test_only_real_damage_counts(error: Exception, damaged: bool) -> None:
    assert health.is_damage(error) is damaged


def test_a_failed_open_leaves_a_marker_that_goes_when_the_file_is_fine(
    ingatan_home: Path,
) -> None:
    path = damage.build(ingatan_home, 5)
    good = path.read_bytes()
    damage.header(path)

    with pytest.raises(sqlite3.DatabaseError):
        db.connect(path)

    entry = health.read(ingatan_home)["tokoku.db"]
    assert entry["first_seen"] and entry["error"]
    assert "tokoku.db" in health.notice(ingatan_home, ["tokoku", "global"])
    assert health.notice(ingatan_home, ["toko-b"]) == ""

    path.write_bytes(good)
    assert health.notice(ingatan_home, ["tokoku", "global"]) == ""
    assert health.read(ingatan_home) == {}


def _fail_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = db.load_migrations()
    broken = db.Migration(plan[-1].version + 1, "broken", "CREATE TABLE facts (x);")
    monkeypatch.setattr(db, "load_migrations", lambda: [*plan, broken])


def test_a_failed_upgrade_keeps_a_snapshot_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tokoku.db"
    db.connect(path).close()
    _fail_migration(monkeypatch)

    with pytest.raises(SchemaError) as raised:
        db.connect(path)

    kept = tmp_path / "backups" / f"pre-migrate-tokoku-v{db.LATEST_VERSION}.db"
    assert str(kept) in raised.value.message
    assert damage.count(kept) == 0
    assert list((tmp_path / "backups").iterdir()) == [kept]


def test_a_successful_upgrade_leaves_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tokoku.db"
    db.connect(path).close()
    plan = db.load_migrations()
    extra = db.Migration(plan[-1].version + 1, "extra", "CREATE TABLE extra (x);")
    monkeypatch.setattr(db, "load_migrations", lambda: [*plan, extra])
    taken: list[Path] = []
    real = db._snapshot  # pyright: ignore[reportPrivateUsage]

    def spy(conn: sqlite3.Connection, target: Path, version: int) -> Path:
        taken.append(real(conn, target, version))
        return taken[-1]

    monkeypatch.setattr(db, "_snapshot", spy)
    db.connect(path).close()

    assert len(taken) == 1 and not taken[0].exists()


def test_forget_with_a_reader_returns_soon_and_scrubs_later(
    make_ctx: Callable[..., Context], ingatan_home: Path
) -> None:
    ctx = make_ctx()
    saved = facts.remember(ctx, "kode brankas SENTINELXYZ", tier="agent", kind="stable")
    assert saved.fact_id is not None
    path = db_path(ingatan_home, "tokoku")
    files = [path, path.with_name(path.name + "-wal")]
    reader = subprocess.Popen(
        [sys.executable, "-c", READER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert reader.stdout is not None and reader.stdout.readline().strip() == "reading"
        started = time.monotonic()
        with pytest.raises(ScrubPendingError, match="scrub is pending"):
            facts.forget(ctx, saved.fact_id)
        assert time.monotonic() - started < scrub.BUDGET_SECONDS + 3
        assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
        assert path.with_name(".tokoku.db.scrub").exists()
        assert ctx.business.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
    finally:
        reader.communicate("")

    ctx.close()  # the next opener (a server start, `ingatan gc`) finishes the job
    make_ctx()
    assert not path.with_name(".tokoku.db.scrub").exists()
    for file in files:
        # Read after the contexts are done with: this would drop their locks.
        assert not file.exists() or b"SENTINELXYZ" not in file.read_bytes()
