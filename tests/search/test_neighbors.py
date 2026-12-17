"""Tests for P1.2: neighbor-turn expansion and sibling note chunk expansion."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ingatan import db, episodes, facts, ingest, search, timeutil
from ingatan.scope import Scope, open_context


def test_neighbor_turn_expansion_respects_visibility_and_as_of(ingatan_home: Path) -> None:
    t0 = datetime(2026, 11, 10, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)

    scope_a = Scope("tokoku", "agent-a", ingatan_home)
    scope_b = Scope("tokoku", "agent-b", ingatan_home)

    # Use explicit episode sequence numbers on session S2 to test ±1, visibility, and as_of.
    with open_context(scope_a) as ctx_a, open_context(scope_b) as ctx_b:
        ep1 = episodes.record(ctx_a, "u1", "a1", session="S2")
        ep2 = episodes.record(ctx_a, "u2", "a2", session="S2")
        assert ep2 == ep1 + 1

        f1 = facts.remember(
            ctx_a,
            "Budi mengajukan revisi anggaran cetak brosur.",
            keywords=["revisi", "anggaran", "brosur"],
            entities=["Budi"],
            tier="business",
            source={"session": "S2"},
            episode=ep1,
        ).fact_id
        # Advance clock by 2 days before saving turn 2 so we can test as_of!
        t2 = t0 + timedelta(days=2)
        timeutil.set_now(t2)
        f2 = facts.remember(
            ctx_a,
            "Biaya finalnya disetujui Rp 2.500.000 oleh divisi keuangan.",
            keywords=["biaya", "keuangan", "disetujui"],
            entities=["divisi keuangan"],
            tier="business",
            source={"session": "S2"},
            episode=ep2,
        ).fact_id
        # Private fact by agent-b at source_seq = ep1 - 1 (must NEVER leak to agent-a).
        f_priv = facts.remember(
            ctx_b,
            "Rahasia internal agen B yang tidak boleh bocor.",
            keywords=["rahasia", "internal"],
            tier="agent",
            source={"session": "S2"},
        ).fact_id
        assert f1 and f2 and f_priv
        ctx_b.business.execute(
            "UPDATE facts SET source_seq = ? WHERE id = ?",
            (ep1 - 1, f_priv),
        )
        ctx_b.business.commit()

        # Default recall for agent-a finds f1 in facts and f2 in related (neighbor_in_session),
        # while NEVER leaking agent-b's private f_priv at source_seq=0!
        res = search.recall(ctx_a, "revisi anggaran brosur", limit=5, touch=False)
        assert [h.id for h in res.facts] == [f1]
        assert [r.id for r in res.related] == [f2]
        assert res.related[0].relation == "neighbor_in_session"
        assert f_priv not in {r.id for r in res.related}

        # as_of before f2 was created must exclude f2 from neighbor expansion.
        res_early = search.recall(
            ctx_a,
            "revisi anggaran brosur",
            limit=5,
            touch=False,
            as_of=timeutil.iso(t0 + timedelta(hours=1)),
        )
        assert [h.id for h in res_early.facts] == [f1]
        assert res_early.related == []

    # expand_neighbors=False disables neighbor-turn expansion.
    scope_off = Scope("tokoku", "agent-a", ingatan_home, expand_neighbors=False)
    with open_context(scope_off) as ctx_off:
        res_off = search.recall(ctx_off, "revisi anggaran brosur", limit=5, touch=False)
        assert [h.id for h in res_off.facts] == [f1]
        assert res_off.related == []


def test_sibling_note_chunk_expansion_on_multi_chunk_markdown(
    ingatan_home: Path, tmp_path: Path
) -> None:
    filler = " ".join(f"prosedur standar operasional gudang baris {i}" for i in range(1, 160))
    doc = tmp_path / "sop_gudang.md"
    doc.write_text(
        "# SOP Gudang\n\n"
        "## Prosedur Gudang\n"
        "Petugas memeriksa surat jalan dan menimbang barang masuk di pintu utara.\n\n"
        f"{filler}\n\n"
        "Barang pecah belah ditempatkan pada rak bawah berlabel merah setelah verifikasi.\n\n"
        "## Pengiriman Keluar\n"
        "Kurir memindai barcode sebelum memuat ke armada pengiriman.\n",
        encoding="utf-8",
    )

    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        report = ingest.ingest_path(ctx, doc)
        assert report.created >= 3

        prosedur_rows = ctx.business.execute(
            "SELECT id, heading, chunk_ord FROM notes "
            "WHERE heading LIKE 'SOP Gudang > Prosedur Gudang%' ORDER BY chunk_ord ASC"
        ).fetchall()
        assert len(prosedur_rows) >= 2

        # Query matches chunk_ord=0 of Prosedur Gudang; sibling chunk of same heading expands.
        res = search.recall(
            ctx,
            "surat jalan pintu utara",
            limit=5,
            notes_limit=2,
            touch=False,
        )
        assert len(res.notes) == 2
        assert res.notes[0].heading.startswith("SOP Gudang > Prosedur Gudang")
        assert res.notes[1].heading.startswith("SOP Gudang > Prosedur Gudang")
        assert res.notes[1].id == int(prosedur_rows[1]["id"])


def test_pre_0024_borrowed_db_fails_open_for_neighbors_and_notes(
    ingatan_home: Path, tmp_path: Path
) -> None:
    db_file = ingatan_home / "tokoku.db"
    glob_file = ingatan_home / "global.db"
    for path in (db_file, glob_file):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = sqlite3.connect(str(path), isolation_level=None)
        try:
            db.migrate(raw, migrations=db.load_migrations()[:23])
            assert raw.execute("PRAGMA user_version").fetchone()[0] == 23
        finally:
            raw.close()

    # Seed one fact and one note into the v23 DB.
    conn = sqlite3.connect(str(db_file), isolation_level=None)
    try:
        conn.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, category, pinned, "
            "valid_from, source, created_at, text_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "f_pre24000001",
                "Tokoku memakai kurir reguler untuk pengiriman.",
                '["tokoku"]',
                '["kurir", "reguler"]',
                "business",
                "asisten",
                "stable",
                "fact",
                0,
                "2026-11-01T00:00:00Z",
                '{"agent": "asisten", "session": "s1"}',
                "2026-11-01T00:00:00Z",
                db.fact_text_key("Tokoku memakai kurir reguler untuk pengiriman."),
            ),
        )
        conn.execute(
            "INSERT INTO notes (path, heading, text, file_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                str(tmp_path / "doc.md"),
                "Kurir",
                "Panduan kurir reguler tokoku.",
                "4:markdown:abc",
                "2026-11-01T00:00:00Z",
            ),
        )
    finally:
        conn.close()

    scope = Scope("tokoku", "asisten", ingatan_home)
    with open_context(scope, borrowed=True) as ctx:
        res = search.recall(ctx, "kurir reguler tokoku", limit=5, touch=False)
        assert [h.id for h in res.facts] == ["f_pre24000001"]
        assert res.related == []
        assert len(res.notes) == 1
        assert ctx.business.execute("PRAGMA user_version").fetchone()[0] == 23
