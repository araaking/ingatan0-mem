"""Tests for P1.2: `fts5vocab` corpus-true DF, rare-term boost, and conflict IDF veto."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingatan import db, facts, ingest, search
from ingatan.scope import Scope, open_context
from ingatan.search.vocab import (
    IDF_VETO_MAX_DF,
    RARE_TERM_COVERAGE_BOOST,
    RARE_TERM_MAX_DF,
    fact_term_dfs,
    note_term_dfs,
)


def test_vocab_returns_exact_df_across_dbs_and_cleans_up_on_forget(
    ctx: object, ingatan_home: Path, tmp_path: Path
) -> None:
    del ctx
    with open_context(Scope("tokoku", "asisten", ingatan_home)) as c:
        f1 = facts.remember(
            c,
            "Komponen xyloflux dipakai di mesin pemanggang.",
            keywords=["xyloflux", "mesin"],
            tier="business",
        ).fact_id
        f2 = facts.remember(
            c,
            "Stok xyloflux global tersisa empat unit.",
            keywords=["xyloflux", "stok"],
            tier="global",
        ).fact_id
        assert f1 and f2

        dfs = fact_term_dfs(c, ["xyloflux", "mesin", "tidakada"])
        assert dfs["xyloflux"] == 2
        assert dfs["mesin"] == 1
        assert "tidakada" not in dfs

        doc = tmp_path / "catatan.md"
        doc.write_text(
            "# Catatan\n\n## Bagian Satu\nKatalis zephryte digunakan pada tahap awal.\n",
            encoding="utf-8",
        )
        ingest.ingest_path(c, doc)
        ndfs = note_term_dfs(c, ["zephryte", "tahap"])
        assert ndfs["zephryte"] == 1
        assert ndfs["tahap"] == 1

        # After forget, vocab drops back to 0.
        facts.forget(c, f1, by_user=True)
        facts.forget(c, f2, by_user=True)
        assert fact_term_dfs(c, ["xyloflux"]) == {}

        note_id = c.business.execute("SELECT id FROM notes").fetchone()["id"]
        ingest.forget_note(c, int(note_id))
        assert note_term_dfs(c, ["zephryte"]) == {}


def test_idf_veto_suppresses_distinct_rare_locations_but_keeps_real_conflicts(
    ingatan_home: Path,
) -> None:
    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        # Seed 2 background facts so total_valid >= 3.
        facts.remember(ctx, "Jam kerja kantor pusat Senin sampai Jumat.", tier="business")
        facts.remember(ctx, "Kurir utama memakai armada reguler.", tier="business")

        # 1) Distinct rare locations (Gudang Cikarang vs Gudang Sidoarjo) -> NOT a conflict.
        c1 = facts.remember(
            ctx,
            "Gudang Cikarang buka operasional pukul 07:00 WIB.",
            keywords=["gudang", "operasional", "buka"],
            entities=["gudang"],
            tier="business",
        )
        c2 = facts.remember(
            ctx,
            "Gudang Sidoarjo buka operasional pukul 07:00 WIB.",
            keywords=["gudang", "operasional", "buka"],
            entities=["gudang"],
            tier="business",
        )
        assert c1.fact_id and c2.fact_id
        assert c2.similar == []
        row_c1 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (c1.fact_id,)).fetchone()
        row_c2 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (c2.fact_id,)).fetchone()
        assert search.status_of(ctx, row_c1) == "valid"
        assert search.status_of(ctx, row_c2) == "valid"

        # 2) Real value conflict: "Supplier gula pasir adalah toko-a" vs "toko-b" -> STILL flagged!
        s1 = facts.remember(
            ctx,
            "Supplier gula pasir adalah toko-a.",
            keywords=["supplier", "gula"],
            entities=["supplier gula pasir"],
            tier="business",
        )
        s2 = facts.remember(
            ctx,
            "Supplier gula pasir adalah toko-b.",
            keywords=["supplier", "gula"],
            entities=["supplier gula pasir"],
            tier="business",
        )
        assert s1.fact_id and s2.fact_id
        assert any(item["id"] == s1.fact_id for item in s2.similar)

        # 3) Real proper-noun value conflict after "adalah": Rini vs Sari -> STILL flagged!
        a1 = facts.remember(
            ctx,
            "Admin gudang toko adalah Rini dan bekerja pada shift pagi.",
            keywords=["admin", "gudang", "shift"],
            entities=["admin gudang"],
            tier="business",
        )
        a2 = facts.remember(
            ctx,
            "Admin gudang toko adalah Sari dan bekerja pada shift pagi.",
            keywords=["admin", "gudang", "shift"],
            entities=["admin gudang"],
            tier="business",
        )
        assert a1.fact_id and a2.fact_id
        assert any(item["id"] == a1.fact_id for item in a2.similar)

        # 4) Same explicit slot ALWAYS conflicts even with distinct rare locations!
        sl1 = facts.remember(
            ctx,
            "Gudang Utama dipindahkan ke Gudang Cikarang mulai bulan ini.",
            entities=["gudang"],
            slot="lokasi:gudang-utama",
            tier="business",
        )
        sl2 = facts.remember(
            ctx,
            "Gudang Utama dipindahkan ke Gudang Sidoarjo mulai bulan ini.",
            entities=["gudang"],
            slot="lokasi:gudang-utama",
            tier="business",
        )
        assert sl1.fact_id and sl2.fact_id
        assert any(item["id"] == sl1.fact_id for item in sl2.similar)


def test_rare_term_coverage_boost_prefers_corpus_rare_term_over_common_term(
    ingatan_home: Path,
) -> None:
    assert RARE_TERM_MAX_DF == 3
    assert RARE_TERM_COVERAGE_BOOST == 0.35
    assert IDF_VETO_MAX_DF == 2

    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        # Make "laporan" common (df >= 5) while "kuartal" is rare (df == 1).
        for idx in range(5):
            facts.remember(
                ctx,
                f"Laporan harian cabang nomor {idx} tersimpan rapi.",
                keywords=["laporan", "harian"],
                tier="business",
            )
        rare_id = facts.remember(
            ctx,
            "Ringkasan kuartal keempat dikirim ke direksi.",
            keywords=["kuartal", "direksi"],
            tier="business",
        ).fact_id
        assert rare_id

        res = search.recall(ctx, "laporan kuartal", limit=5, touch=False)
        assert res.facts[0].id == rare_id


def test_rare_term_coverage_boost_requires_five_percent_corpus_threshold(
    ingatan_home: Path,
) -> None:
    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        # 2 docs with "zorblax" (cdf=2) and 4 docs with "quxword" (cdf=4 > RARE_TERM_MAX_DF).
        zorblax_ids: list[str] = []
        for idx in range(2):
            fid = facts.remember(
                ctx,
                f"Catatan zorblax unik nomor {idx}.",
                keywords=["zorblax"],
                tier="business",
                check_conflicts=False,
            ).fact_id
            assert fid
            zorblax_ids.append(fid)

        for idx in range(4):
            facts.remember(
                ctx,
                f"Catatan quxword umum nomor {idx}.",
                keywords=["quxword"],
                tier="business",
                check_conflicts=False,
            )

        # Total docs = 25 (< 40): cdf=2 is 8% of corpus (> 5%), so no rare boost yet.
        for idx in range(19):
            facts.remember(
                ctx,
                f"Arsip latar gudang bagian {idx}.",
                keywords=[f"latar{idx}"],
                tier="business",
                check_conflicts=False,
            )

        res_small = search.recall(ctx, "zorblax quxword", limit=10, explain=True, touch=False)
        cov_small = res_small.explanations[zorblax_ids[0]].coverage_bonus

        # Grow corpus to 40 docs: cdf=2 is now 5% (2 * 20 <= 40), triggering the 1.35x boost.
        for idx in range(19, 34):
            facts.remember(
                ctx,
                f"Arsip latar gudang bagian {idx}.",
                keywords=[f"latar{idx}"],
                tier="business",
                check_conflicts=False,
            )

        res_large = search.recall(ctx, "zorblax quxword", limit=10, explain=True, touch=False)
        cov_large = res_large.explanations[zorblax_ids[0]].coverage_bonus
        assert cov_large > cov_small


def test_migration_0024_backfills_source_session_and_source_seq_and_pre0024_fails_open(
    ingatan_home: Path,
) -> None:
    biz = ingatan_home / "tokoku.db"
    biz.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(str(biz), isolation_level=None)
    try:
        db.migrate(raw, migrations=db.load_migrations()[:23])
        raw.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, category, pinned, "
            "valid_from, source, created_at, text_key) "
            "VALUES (?, ?, '[]', '[]', 'business', 'asisten', 'stable', 'fact', 0, "
            "'2026-11-01T00:00:00Z', ?, '2026-11-01T00:00:00Z', ?)",
            (
                "f_mig24_ep001",
                "Fakta sesi dengan episode.",
                '{"agent": "asisten", "session": "sess-1", "episode": 42}',
                db.fact_text_key("Fakta sesi dengan episode."),
            ),
        )
        raw.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, category, pinned, "
            "valid_from, source, created_at, text_key) "
            "VALUES (?, ?, '[]', '[]', 'business', 'asisten', 'stable', 'fact', 0, "
            "'2026-11-01T00:00:00Z', ?, '2026-11-01T00:00:00Z', ?)",
            (
                "f_mig24_noep",
                "Fakta sesi tanpa episode.",
                '{"agent": "asisten", "session": "sess-2"}',
                db.fact_text_key("Fakta sesi tanpa episode."),
            ),
        )
    finally:
        raw.close()

    # Pre-0024 borrowed DB fails open for vocab lookups.
    with open_context(Scope("tokoku", "asisten", ingatan_home), borrowed=True) as borrowed_ctx:
        assert fact_term_dfs(borrowed_ctx, ["fakta"]) == {}
        assert note_term_dfs(borrowed_ctx, ["fakta"]) == {}

    # Normal open migrates v23 -> v24 and backfills source_session & source_seq.
    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        r1 = ctx.business.execute(
            "SELECT seq, source_session, source_seq FROM facts WHERE id = 'f_mig24_ep001'"
        ).fetchone()
        r2 = ctx.business.execute(
            "SELECT seq, source_session, source_seq FROM facts WHERE id = 'f_mig24_noep'"
        ).fetchone()
        assert (r1["source_session"], r1["source_seq"]) == ("sess-1", 42)
        assert (r2["source_session"], r2["source_seq"]) == ("sess-2", r2["seq"])
