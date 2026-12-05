"""Opening global.db takes the write lock only when the log id seed is missing or too low."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingatan.db import GLOBAL_LOG_OFFSET, connect


def _seq(path: Path) -> int | None:
    raw = sqlite3.connect(str(path))
    try:
        row = raw.execute("SELECT seq FROM sqlite_sequence WHERE name = 'log'").fetchone()
    finally:
        raw.close()
    return None if row is None else int(row[0])


def test_a_new_global_file_is_seeded(tmp_path: Path) -> None:
    path = tmp_path / "global.db"
    connect(path).close()
    assert _seq(path) == GLOBAL_LOG_OFFSET


def test_a_low_seed_is_raised_and_a_higher_one_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "global.db"
    connect(path).close()
    raw = sqlite3.connect(str(path))
    raw.execute("UPDATE sqlite_sequence SET seq = 5 WHERE name = 'log'")
    raw.commit()
    raw.close()
    connect(path).close()
    assert _seq(path) == GLOBAL_LOG_OFFSET

    raw = sqlite3.connect(str(path))
    raw.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'log'", (GLOBAL_LOG_OFFSET + 7,))
    raw.commit()
    raw.close()
    connect(path).close()
    assert _seq(path) == GLOBAL_LOG_OFFSET + 7


def test_opening_a_seeded_global_file_does_not_wait_for_the_writer_lock(tmp_path: Path) -> None:
    path = tmp_path / "global.db"
    connect(path).close()
    writer = sqlite3.connect(str(path), isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")  # another process is writing
    try:
        # With the old unconditional BEGIN IMMEDIATE this waited the whole busy timeout
        # (10 s) and then failed with "database is locked".
        connect(path).close()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
