"""Regression tests for db concurrency, caching, permissions, backup, and naive dates."""

from __future__ import annotations

import os
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ingatan import db
from ingatan.db import backup as db_backup
from ingatan.db._dates import extract_fact_dates


def test_load_migrations_returns_independent_list_copies() -> None:
    first = db.load_migrations()
    second = db.load_migrations()
    assert first == second
    assert first is not second
    first.clear()
    assert len(db.load_migrations()) == db.LATEST_VERSION


def test_concurrent_connect_does_not_duplicate_fact_dates(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        conn.execute(
            "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, "
            "source, created_at) VALUES ('f_dated0000001', 'Rapat 12 Nov 2025.', '[]', '[]', "
            "'business', 'asisten', 'stable', '2026-11-01T00:00:00Z', '{}', '2026-11-01T00:00:00Z')"
        )
        conn.execute("DELETE FROM fact_dates")
        conn.execute("PRAGMA application_id = 0")
    finally:
        conn.close()

    def opener(_idx: int) -> None:
        c = db.connect(path)
        c.close()

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(opener, range(6)))

    check = db.connect(path)
    try:
        rows = check.execute("SELECT fact_seq, d_start, d_end FROM fact_dates").fetchall()
        assert len(rows) == 1
        assert (rows[0]["d_start"], rows[0]["d_end"]) == ("2025-11-12", "2025-11-12")
    finally:
        check.close()


def test_db_backup_and_restore_enforce_private_permissions(tmp_path: Path) -> None:
    src = tmp_path / "tokoku.db"
    conn = db.connect(src)
    try:
        conn.execute(
            "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, "
            "source, created_at) VALUES ('f_perm00000001', 'Rahasia', '[]', '[]', 'business', "
            "'asisten', 'stable', '2026-11-01T00:00:00Z', '{}', '2026-11-01T00:00:00Z')"
        )
        if os.name != "nt":
            assert stat.S_IMODE(src.stat().st_mode) == 0o600
            for suffix in ("-wal", "-shm"):
                sidecar = src.with_name(src.name + suffix)
                if sidecar.exists():
                    assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    finally:
        conn.close()

    copy_path = tmp_path / "copy.db"
    db_backup.backup_database(src, copy_path)
    if os.name != "nt":
        assert stat.S_IMODE(copy_path.stat().st_mode) == 0o600

    # Failed backup must not leave a dangling file behind.
    bad_copy = tmp_path / "failed.db"
    with pytest.raises((OSError, sqlite3.Error)):
        db_backup.backup_database(tmp_path / "missing.db", bad_copy)
    assert not bad_copy.exists()

    restored = tmp_path / "restored.db"
    db_backup.restore_database(copy_path, restored)
    if os.name != "nt":
        assert stat.S_IMODE(restored.stat().st_mode) == 0o600


def test_extract_fact_dates_treats_naive_reference_as_utc() -> None:
    # 2025-12-31T20:00:00Z is already 2026-01-01 in Asia/Jakarta (+07:00).
    naive = datetime(2025, 12, 31, 20, 0, 0)
    aware = datetime(2025, 12, 31, 20, 0, 0, tzinfo=timezone.utc)
    zone = ZoneInfo("Asia/Jakarta")
    assert extract_fact_dates("Rapat 5 Jan", reference=naive, tz=zone) == extract_fact_dates(
        "Rapat 5 Jan", reference=aware, tz=zone
    )
    assert extract_fact_dates("Rapat 5 Jan", reference=naive, tz=zone) == [
        ("2026-01-05", "2026-01-05")
    ]
