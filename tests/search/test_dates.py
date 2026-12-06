"""Tests for F8: date-aware recall, timezone handling (D4), `between` filter, and backfill."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingatan import db, facts, search, timeutil
from ingatan.errors import ValidationError
from ingatan.scope import Context, Scope, open_context
from ingatan.search.dates import extract_fact_dates, parse_between, parse_query_date_window


@pytest.mark.parametrize(
    ("phrase_query", "expected_start", "expected_end", "expected_rest"),
    [
        ("rapat kemarin", "2026-11-11T00:00:00Z", "2026-11-11T23:59:59Z", "rapat"),
        ("keputusan hari ini", "2026-11-12T00:00:00Z", "2026-11-12T23:59:59Z", "keputusan"),
        ("meeting yesterday", "2026-11-11T00:00:00Z", "2026-11-11T23:59:59Z", "meeting"),
        ("notes today", "2026-11-12T00:00:00Z", "2026-11-12T23:59:59Z", "notes"),
        ("keputusan minggu ini", "2026-11-09T00:00:00Z", "2026-11-15T23:59:59Z", "keputusan"),
        ("keputusan minggu lalu", "2026-11-02T00:00:00Z", "2026-11-08T23:59:59Z", "keputusan"),
        ("keputusan bulan lalu", "2026-10-01T00:00:00Z", "2026-10-31T23:59:59Z", "keputusan"),
        ("decisions last month", "2026-10-01T00:00:00Z", "2026-10-31T23:59:59Z", "decisions"),
        ("laporan tahun lalu", "2025-01-01T00:00:00Z", "2025-12-31T23:59:59Z", "laporan"),
        ("rekap 3 hari lalu", "2026-11-09T00:00:00Z", "2026-11-09T23:59:59Z", "rekap"),
        ("update 3 days ago", "2026-11-09T00:00:00Z", "2026-11-09T23:59:59Z", "update"),
        ("promo pada 12 Nov", "2026-11-12T00:00:00Z", "2026-11-12T23:59:59Z", "promo"),
        ("target November 2026", "2026-11-01T00:00:00Z", "2026-11-30T23:59:59Z", "target"),
        ("laporan Q3 2026", "2026-07-01T00:00:00Z", "2026-09-30T23:59:59Z", "laporan"),
        ("rekap W47 2026", "2026-11-16T00:00:00Z", "2026-11-22T23:59:59Z", "rekap"),
        ("catatan 2026-10-05", "2026-10-05T00:00:00Z", "2026-10-05T23:59:59Z", "catatan"),
    ],
)
def test_parse_query_date_window_table(
    phrase_query: str, expected_start: str, expected_end: str, expected_rest: str
) -> None:
    ref = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc)
    win, rest = parse_query_date_window(phrase_query, reference=ref, tz_name="UTC")
    assert win is not None
    assert win.start == expected_start
    assert win.end == expected_end
    assert rest == expected_rest


def test_month_and_year_edges_and_timezone_d4() -> None:
    # Jan 1, 2026 01:00 WIB (Asia/Jakarta, UTC+7) is still Dec 31, 2025 18:00Z in UTC!
    ref = datetime(2025, 12, 31, 18, 0, 0, tzinfo=timezone.utc)
    win, rest = parse_query_date_window("laporan bulan lalu", reference=ref, tz_name="Asia/Jakarta")
    assert win is not None
    assert rest == "laporan"
    # Local date in Jakarta is 2026-01-01, so "bulan lalu" is December 2025 in WIB:
    # 2025-12-01 00:00+07 -> 2025-11-30T17:00:00Z .. 2025-12-31 23:59:59+07 -> 2025-12-31T16:59:59Z
    assert win.start == "2025-11-30T17:00:00Z"
    assert win.end == "2025-12-31T16:59:59Z"


def test_bare_lalu_and_ini_are_not_stripped() -> None:
    ref = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc)
    for query in ("lalu lintas kota", "paket ini murah", "jadwal minggu"):
        win, rest = parse_query_date_window(query, reference=ref, tz_name="UTC")
        assert win is None
        assert rest == query


def test_date_word_never_hides_word_match_outside_window(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
    r = facts.remember(
        ctx,
        "Ongkir ekspedisi Makassar memakai tarif flat Rp 22.000 per kg.",
        keywords=["ongkir", "ekspedisi", "makassar"],
        tier="business",
        kind="stable",
    )
    assert r.fact_id is not None

    # Advance to November: query asks "bulan lalu" (October), where no fact exists.
    timeutil.set_now(datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc))
    res = search.recall(ctx, "ongkir ekspedisi makassar bulan lalu", explain=True)
    assert [h.id for h in res.facts] == [r.fact_id]
    assert res.query_date_window is not None


def test_date_signal_orders_mentioned_date_ahead_and_between_filters(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        timeutil.set_now(datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc))
        r_old = facts.remember(
            ctx,
            "Audit gudang pada 15 Agustus 2026 menemukan stok kopi aman.",
            keywords=["audit", "gudang", "stok", "kopi"],
            tier="business",
            kind="stable",
        )
        r_oct = facts.remember(
            ctx,
            "Audit gudang pada 18 Oktober 2026 menemukan stok kopi kurang.",
            keywords=["audit", "gudang", "stok", "kopi"],
            tier="business",
            kind="stable",
        )
        assert r_old.fact_id and r_oct.fact_id

        # Query mentions October ("bulan lalu"): r_oct ranks first via date signal.
        res = search.recall(ctx, "audit gudang stok kopi bulan lalu", explain=True)
        assert res.facts[0].id == r_oct.fact_id
        assert "date" in res.explanations[r_oct.fact_id].signals

        # Explicit `between` filters strictly to August 2026.
        filtered = search.recall(
            ctx,
            "audit gudang stok kopi",
            between=("2026-08-01", "2026-08-31"),
            explain=True,
        )
        assert [h.id for h in filtered.facts] == [r_old.fact_id]
        assert filtered.dropped.get(r_oct.fact_id) == "between_filter"


def test_backfill_populates_fact_dates_for_pre_migration_rows(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    path = ingatan_home / "tokoku.db"
    # Build a v10 DB first, insert a fact mentioning a date, then upgrade via connect().
    import sqlite3

    migrations = [m for m in db.load_migrations() if m.version <= 10]
    raw_conn = sqlite3.connect(str(path), isolation_level=None)
    raw_conn.row_factory = sqlite3.Row
    try:
        db.migrate(raw_conn, migrations)
        raw_conn.execute(
            "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, category, "
            "pinned, valid_from, source, created_at, text_key) "
            "VALUES ('f_000000000001', 'Peluncuran produk dijadwalkan 2026-12-20.', '[]', '[]', "
            "'business', 'claude-a', 'stable', 'fact', 0, '2026-11-01T00:00:00Z', '{}', "
            "'2026-11-01T00:00:00Z', 'k1')"
        )
    finally:
        raw_conn.close()

    upgraded = db.connect(path)
    try:
        rows = upgraded.execute("SELECT d_start, d_end FROM fact_dates").fetchall()
        assert len(rows) == 1
        assert rows[0]["d_start"].startswith("2026-12-")
    finally:
        upgraded.close()


def test_extract_and_parse_between_validation() -> None:
    spans = extract_fact_dates("Rapat Q2 2026 dan 10-12 Nov 2026", tz=timezone.utc)
    assert len(spans) == 2
    with pytest.raises(ValidationError):
        parse_between(["2026-10-10"])
    with pytest.raises(ValidationError):
        parse_between(["2026-10-20", "2026-10-01"])


def test_bare_week_number_is_not_a_date_but_one_with_a_year_is() -> None:
    ref = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc)
    for query in ("stok celana W32", "rapat minggu ke-3", "target w5"):
        win, rest = parse_query_date_window(query, reference=ref, tz_name="UTC")
        assert win is None
        assert rest == query
    for query in ("rekap W32 2026", "rekap 2026-W32", "rekap minggu ke-32 2026"):
        win, _ = parse_query_date_window(query, reference=ref, tz_name="UTC")
        assert win is not None
        assert (win.start_date, win.end_date) == ("2026-08-03", "2026-08-09")
    assert extract_fact_dates("Celana W32 dan minggu ke-3 habis.", tz=timezone.utc) == []
    assert extract_fact_dates("Stok W32 2026 aman.", tz=timezone.utc) == [
        ("2026-08-03", "2026-08-09")
    ]
    assert extract_fact_dates("Stok 2026-W32 aman.", tz=timezone.utc) == [
        ("2026-08-03", "2026-08-09")
    ]


def test_query_words_that_look_like_a_date_are_still_searched(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 10, 15, 9, 0, 0, tzinfo=timezone.utc))
    jeans = facts.remember(
        ctx, "Stok celana jeans ukuran W32 tinggal tiga.", tier="business", kind="stable"
    )
    promo = facts.remember(
        ctx, "Promo gratis ongkir berlaku untuk semua pesanan.", tier="business", kind="stable"
    )
    assert jeans.fact_id and promo.fact_id
    timeutil.set_now(datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc))

    res = search.recall(ctx, "stok celana W32")
    assert res.query_date_window is None
    assert jeans.fact_id in [h.id for h in res.facts]
    assert [h.id for h in search.recall(ctx, "W32").facts] == [jeans.fact_id]

    # A real date phrase still gets its window and the other words are still searched.
    res = search.recall(ctx, "promo bulan lalu")
    assert res.query_date_window is not None
    assert [h.id for h in res.facts] == [promo.fact_id]

    # A purely temporal query still lists the window's facts.
    timeutil.set_now(datetime(2026, 10, 16, 9, 0, 0, tzinfo=timezone.utc))
    res = search.recall(ctx, "kemarin")
    assert {h.id for h in res.facts} == {jeans.fact_id, promo.fact_id}


def test_date_mention_is_a_calendar_date_whatever_the_zone(ingatan_home: Path) -> None:
    timeutil.set_now(datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc))
    with open_context(Scope("tokoku", "claude-a", ingatan_home, timezone="Asia/Jakarta")) as ctx:
        r = facts.remember(
            ctx, "Peluncuran produk baru pada 13 Jul 2026.", tier="business", kind="stable"
        )
        assert r.fact_id
        rows = ctx.business.execute("SELECT d_start, d_end FROM fact_dates").fetchall()
        assert [(x["d_start"], x["d_end"]) for x in rows] == [("2026-07-13", "2026-07-13")]

    # A fixed offset for the zone west of UTC: it resolves on a machine without zone data
    # (a Windows runner without `tzdata`), where only the names timeutil knows itself work.
    for zone in ("-08:00", "Asia/Tokyo", "UTC"):
        with open_context(Scope("tokoku", "claude-a", ingatan_home, timezone=zone)) as ctx:
            miss = search.recall(ctx, "peluncuran produk", between=["2026-07-12", "2026-07-12"])
            assert miss.facts == [], zone
            hit = search.recall(ctx, "peluncuran produk", between=["2026-07-13", "2026-07-13"])
            assert [h.id for h in hit.facts] == [r.fact_id], zone


def test_between_timestamp_uses_its_local_date_for_mentions_and_exact_time_for_valid_from() -> None:
    # 2026-07-12T20:00Z is already 13 Jul in Jakarta (UTC+7).
    win = parse_between(["2026-07-12T20:00:00Z", "2026-07-13T05:00:00Z"], tz_name="Asia/Jakarta")
    assert (win.start, win.end) == ("2026-07-12T20:00:00Z", "2026-07-13T05:00:00Z")
    assert (win.start_date, win.end_date) == ("2026-07-13", "2026-07-13")
    bare = parse_between(["2026-07-13", "2026-07-13"], tz_name="Asia/Jakarta")
    assert (bare.start_date, bare.end_date) == ("2026-07-13", "2026-07-13")
    assert bare.start == "2026-07-12T17:00:00Z"
