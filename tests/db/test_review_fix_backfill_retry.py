"""An interrupted `fact_dates` backfill is retried on the next open."""

from __future__ import annotations

from pathlib import Path

from ingatan import db

_INSERT = (
    "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, source, "
    "created_at) VALUES (?, ?, '[]', '[]', 'business', 'asisten', 'stable', "
    "'2026-11-01T00:00:00Z', '{}', '2026-11-01T00:00:00Z')"
)


def test_backfill_runs_again_when_it_never_finished(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        conn.execute(_INSERT, ("f_dated0000001", "Rapat evaluasi pada 12 Nov 2025."))
    finally:
        conn.close()
    # Simulate a process that died mid-backfill: schema is current, marker never written.
    raw = db.connect(path)
    try:
        raw.execute("DELETE FROM fact_dates")
        raw.execute("PRAGMA application_id = 0")
    finally:
        raw.close()
    reopened = db.connect(path)
    try:
        assert reopened.execute("SELECT COUNT(*) FROM fact_dates").fetchone()[0] >= 1
        assert reopened.execute("PRAGMA application_id").fetchone()[0] != 0
    finally:
        reopened.close()
