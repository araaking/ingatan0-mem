"""Schema version 9: `log.ord`."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ingatan import db


def test_a_version_8_database_migrates_to_9_with_its_log_intact(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    raw = sqlite3.connect(str(path), isolation_level=None)
    try:
        db.migrate(raw, migrations=db.load_migrations()[:8])
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 8
        raw.execute(
            "INSERT INTO log (ts, agent, op, fact_id, tier, owner, change) "
            "VALUES ('2026-11-11T09:00:00Z', 'a', 'create', 'f_1', 'agent', 'a', '{\"x\": 1}')"
        )
    finally:
        raw.close()

    conn = db.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION >= 9
        row = conn.execute("SELECT * FROM log").fetchone()
        assert (row["id"], row["op"], row["fact_id"], row["change"]) == (
            1,
            "create",
            "f_1",
            '{"x": 1}',
        )
        assert row["ord"] is None
    finally:
        conn.close()


def test_ord_cannot_be_rewritten_but_change_can_still_be_cleared(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "a.db")
    try:
        conn.execute(
            "INSERT INTO log (ts, agent, op, change, ord) "
            "VALUES ('2026-11-11T09:00:00Z', 'a', 'create', '{}', 5)"
        )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE log SET ord = 6")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE log SET ord = NULL, change = NULL")
        conn.execute("UPDATE log SET change = NULL")
        assert conn.execute("SELECT ord FROM log").fetchone()[0] == 5
        with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
            conn.execute("DELETE FROM log")
    finally:
        conn.close()
