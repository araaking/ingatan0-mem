"""Schema version 18: `conflicts.id` is AUTOINCREMENT, so a deleted pair's id is not reused."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ingatan import db


def _v17(path: Path) -> sqlite3.Connection:
    raw = sqlite3.connect(str(path), isolation_level=None)
    raw.execute("PRAGMA secure_delete = ON")
    db.migrate(raw, migrations=db.load_migrations()[:17])
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 17
    return raw


def _add(conn: sqlite3.Connection, a: str, b: str) -> int:
    cur = conn.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, '2026-11-11T09:00:00Z')",
        (a, b),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def _seq(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'conflicts'").fetchone()
    return None if row is None else int(row[0])


def _log(conn: sqlite3.Connection, change: str | None) -> None:
    conn.execute(
        "INSERT INTO log (ts, agent, op, change) VALUES ('2026-11-11T09:00:00Z', 'a', 'x', ?)",
        (change,),
    )


def test_a_version_17_database_keeps_its_conflict_rows_ids_and_indexes(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    raw = _v17(path)
    try:
        _add(raw, "f_1", "f_2")
        _add(raw, "f_3", "f_4")
        raw.execute("DELETE FROM conflicts WHERE id = 1")
        _add(raw, "f_5", "f_6")  # takes id 3: the table holds ids 2 and 3, with a gap at 1
        raw.execute(
            "UPDATE conflicts SET resolved_at = '2026-11-12T00:00:00Z', resolution = 'confirm' "
            "WHERE id = 2"
        )
        before = [tuple(r) for r in raw.execute("SELECT * FROM conflicts ORDER BY id")]
        assert (
            "AUTOINCREMENT"
            not in raw.execute("SELECT sql FROM sqlite_master WHERE name = 'conflicts'")
            .fetchone()[0]
            .upper()
        )
    finally:
        raw.close()

    conn = db.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION >= 18
        assert [tuple(r) for r in conn.execute("SELECT * FROM conflicts ORDER BY id")] == before
        assert before[0][0] == 2 and before[1][0] == 3
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'conflicts'").fetchone()[0]
        assert "AUTOINCREMENT" in sql.upper()
        indexes = {
            r["name"]: r["sql"]
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'index' AND tbl_name = 'conflicts'"
            )
        }
        assert set(indexes) == {"conflicts_fact_a", "conflicts_fact_b", "conflicts_unresolved"}
        assert "(resolved_at)" in indexes["conflicts_unresolved"]
        columns = [r["name"] for r in conn.execute("PRAGMA table_info(conflicts)")]
        assert columns == ["id", "fact_a", "fact_b", "created_at", "resolved_at", "resolution"]
    finally:
        conn.close()


def test_the_id_of_a_deleted_highest_conflict_is_not_reused(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "tokoku.db")
    try:
        first = _add(conn, "f_1", "f_2")
        second = _add(conn, "f_3", "f_4")
        conn.execute("DELETE FROM conflicts WHERE id = ?", (second,))
        third = _add(conn, "f_5", "f_6")
        assert (first, second, third) == (1, 2, 3)
    finally:
        conn.close()


def test_migration_seeds_the_counter_above_ids_named_in_the_log(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    raw = _v17(path)
    try:
        _add(raw, "f_1", "f_2")
        _log(raw, json.dumps({"before": {}, "after": {"resolved_conflicts": [1, 7]}}))
        _log(raw, json.dumps({"after": {"reopened_conflicts": [4], "conflicts_with": ["f_99"]}}))
        _log(raw, json.dumps({"after": {"promoted_resolved_conflicts": [9]}}))
        _log(raw, json.dumps({"after": {"resolved_conflicts": []}}))
        _log(raw, "not json")
        _log(raw, None)
    finally:
        raw.close()

    conn = db.connect(path)
    try:
        assert _seq(conn) == 9
        assert _add(conn, "f_3", "f_4") == 10
    finally:
        conn.close()


def test_migration_seeds_from_the_table_when_the_log_names_nothing(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    raw = _v17(path)
    try:
        for n in range(4):
            _add(raw, f"f_{n}", f"f_x{n}")
    finally:
        raw.close()
    conn = db.connect(path)
    try:
        assert _seq(conn) == 4
        assert _add(conn, "f_a", "f_b") == 5
    finally:
        conn.close()


def test_a_fresh_database_numbers_conflicts_from_one(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "tokoku.db")
    try:
        assert _seq(conn) == 0
        assert _add(conn, "f_1", "f_2") == 1
        assert _add(conn, "f_3", "f_4") == 2
    finally:
        conn.close()


def test_dropping_the_old_table_leaves_no_extra_readable_copy(tmp_path: Path) -> None:
    marker = "f_marker_zq9x7k_zq9x7k"

    def fill(conn: sqlite3.Connection) -> None:
        for n in range(200):
            _add(conn, f"{marker}{n}", f"{marker}b{n}")

    migrated_path = tmp_path / "migrated.db"
    raw = _v17(migrated_path)
    try:
        fill(raw)
    finally:
        raw.close()
    conn = db.connect(migrated_path)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    control_path = tmp_path / "control.db"
    control = db.connect(control_path)
    try:
        fill(control)
        control.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        control.close()

    # The pages of the dropped table are zeroed (secure_delete), so the migrated file holds
    # no more copies of the pairs than a file that never had the old table.
    assert migrated_path.read_bytes().count(marker.encode()) <= (
        control_path.read_bytes().count(marker.encode())
    )
