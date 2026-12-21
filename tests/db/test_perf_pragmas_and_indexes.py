from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ingatan import db
from ingatan.facts import consolidate, forget, remember
from ingatan.scope import open_context, resolve_scope


def test_connect_sets_perf_pragmas_rw_and_read_only(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -16384
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2  # MEMORY
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert int(conn.execute("PRAGMA mmap_size").fetchone()[0]) >= 0
    finally:
        conn.close()

    ro = db.connect(path, read_only=True)
    try:
        assert ro.execute("PRAGMA query_only").fetchone()[0] == 1
        assert ro.execute("PRAGMA cache_size").fetchone()[0] == -16384
        assert ro.execute("PRAGMA temp_store").fetchone()[0] == 2  # MEMORY
        assert ro.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert int(ro.execute("PRAGMA mmap_size").fetchone()[0]) >= 0
    finally:
        ro.close()


def test_tune_connection_tolerates_mmap_pragma_error() -> None:
    executed: list[str] = []

    class NoMmapConn:
        def execute(self, sql: str) -> None:
            executed.append(sql)
            if "mmap_size" in sql:
                raise sqlite3.OperationalError("mmap not supported")

    db._tune_connection(NoMmapConn(), read_write=True)  # pyright: ignore[reportArgumentType,reportPrivateUsage]
    assert "PRAGMA synchronous = NORMAL" in executed
    assert "PRAGMA cache_size = -16384" in executed
    assert "PRAGMA temp_store = MEMORY" in executed
    assert "PRAGMA mmap_size = 67108864" in executed


def test_borrowed_connect_keeps_v25_unmigrated_and_applies_perf_pragmas(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    raw = sqlite3.connect(str(path), isolation_level=None)
    try:
        raw.execute("PRAGMA journal_mode = WAL")
        db.migrate(raw, db.load_migrations()[:25])
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 25
    finally:
        raw.close()

    conn = db.connect(path, borrowed=True)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 25
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -16384
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
        assert conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
    finally:
        conn.close()


def test_migration_0026_creates_indexes_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        assert db.LATEST_VERSION == 26
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 26
        indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert {
            "facts_live_superseded",
            "fact_embeddings_model_dims",
            "note_embeddings_model_dims",
        } <= indexes
        step = db.load_migrations()[-1]
        assert step.name == "0026_perf_indexes.sql"
        conn.executescript(step.sql)
    finally:
        conn.close()


def test_explain_query_plan_uses_perf_indexes(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        # With `INDEXED BY`, SQLite scans only live superseded rows even without ANALYZE.
        plan_indexed_by = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT 1 FROM facts f INDEXED BY facts_live_superseded "
                "WHERE f.superseded_by IS NOT NULL AND f.retracted_at IS NULL "
                "AND (f.tier IN ('global', 'business') OR (f.tier = 'agent' AND f.agent = 'budi')) "
                "LIMIT 1"
            )
        )
        assert "facts_live_superseded" in plan_indexed_by, plan_indexed_by

        # Once stats exist (ANALYZE), `f.seq > 0` lets SQLite choose it automatically.
        conn.execute("ANALYZE")
        plan_superseded = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT 1 FROM facts f "
                "WHERE f.seq > 0 AND f.superseded_by IS NOT NULL AND f.retracted_at IS NULL "
                "AND (f.tier IN ('global', 'business') OR (f.tier = 'agent' AND f.agent = 'budi')) "
                "LIMIT 1"
            )
        )
        assert "facts_live_superseded" in plan_superseded, plan_superseded

        plan_fact_emb = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT fact_id FROM fact_embeddings WHERE model = 'm' AND dims = 384"
            )
        )
        assert "fact_embeddings_model_dims" in plan_fact_emb, plan_fact_emb

        plan_note_emb = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT note_id FROM note_embeddings WHERE model = 'm' AND dims = 384"
            )
        )
        assert "note_embeddings_model_dims" in plan_note_emb, plan_note_emb
    finally:
        conn.close()


def test_optimize_fts_indexes_merges_skips_read_only_and_fails_open(tmp_path: Path) -> None:
    path = tmp_path / "tokoku.db"
    conn = db.connect(path)
    try:
        for i in range(25):
            conn.execute(
                "INSERT INTO facts "
                "(id, text, entities, keywords, tier, agent, kind, valid_from, "
                "source, created_at, text_key) "
                "VALUES (?, ?, '[\"tokoku\"]', '[\"harga\"]', 'business', 'budi', 'stable', "
                "'2026-01-01T00:00:00Z', '{}', '2026-01-01T00:00:00Z', ?)",
                (f"f_test{i:08d}", f"Harga produk tokoku nomor {i} adalah Rp 10.000.", f"tk{i}"),
            )
            conn.execute(
                "INSERT INTO notes (path, heading, text, file_hash, created_at) "
                "VALUES (?, ?, ?, ?, '2026-01-01T00:00:00Z')",
                (f"docs/n{i}.md", f"Bagian {i}", f"Catatan tokoku ke-{i}.", f"h{i}"),
            )
        assert consolidate.optimize_fts_indexes(conn, pages=8) == 4
        assert consolidate.optimize_fts_indexes(conn, pages=0) == 0
        assert consolidate.optimize_fts_indexes(conn, pages=-4) == 0
        hits = conn.execute(
            "SELECT count(*) FROM facts_fts WHERE facts_fts MATCH 'produk'"
        ).fetchone()[0]
        assert hits == 25
    finally:
        conn.close()

    ro = db.connect(path, read_only=True)
    try:
        assert consolidate.optimize_fts_indexes(ro, pages=8) == 0
    finally:
        ro.close()

    # Partial schema lacking notes_fts / notes_tri merges only the tables that exist.
    partial = sqlite3.connect(":memory:", isolation_level=None)
    try:
        partial.execute("CREATE VIRTUAL TABLE facts_fts USING fts5(text)")
        partial.execute("CREATE VIRTUAL TABLE facts_tri USING fts5(text, tokenize = 'trigram')")
        assert consolidate.optimize_fts_indexes(partial, pages=4) == 2
    finally:
        partial.close()

    # Locked / failing connection fails open.
    class FailingConn:
        def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
            raise sqlite3.OperationalError("database is locked")

    assert consolidate.optimize_fts_indexes(FailingConn()) == 0  # pyright: ignore[reportArgumentType]


def test_finish_pass_calls_optimize_fts_indexes_when_writable(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    calls: list[sqlite3.Connection] = []

    def spy(conn: sqlite3.Connection, *, pages: int = 8) -> int:
        calls.append(conn)
        return 0

    monkeypatch.setattr(consolidate, "optimize_fts_indexes", spy)
    import dataclasses

    env = {
        "INGATAN_HOME": str(ingatan_home),
        "INGATAN_BUSINESS": "tokoku",
        "INGATAN_AGENT": "budi",
    }
    scope = resolve_scope(env=env)
    with open_context(scope) as ctx:
        work = consolidate.start_pass(ctx)
        consolidate.finish_pass(ctx, work.pass_id)
        assert ctx.business in calls
        assert ctx.glob in calls

    calls.clear()
    ro_scope = dataclasses.replace(scope, read_only=True)
    with open_context(ro_scope) as ro_ctx:
        assert consolidate.optimize_fts_indexes(ro_ctx.business) == 0


def test_byte_level_forget_remains_intact_with_perf_pragmas_and_fts_merge(
    ingatan_home: Path,
) -> None:
    marker = "rahasia-tokoku-99887766"
    scope = resolve_scope(
        env={
            "INGATAN_HOME": str(ingatan_home),
            "INGATAN_BUSINESS": "tokoku",
            "INGATAN_AGENT": "budi",
        }
    )
    with open_context(scope) as ctx:
        saved = remember(ctx, f"Kode uji sintetis adalah {marker}.", entities=["tokoku"])
        assert saved.fact_id is not None
        assert consolidate.optimize_fts_indexes(ctx.business, pages=8) == 4
        forget(ctx, saved.fact_id, by_user=True)

    needle = marker.encode("utf-8")
    for suffix in ("", "-wal"):
        candidate = ingatan_home / f"tokoku.db{suffix}"
        if candidate.exists():
            assert needle not in candidate.read_bytes(), f"marker leaked in {candidate.name}"
