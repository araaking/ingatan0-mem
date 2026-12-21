"""Tests for Wave 1 conflict/remember speed, cache isolation, EQP, and paged cache."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ingatan import facts, search, timeutil
from ingatan.scope import Context, Scope, open_context
from ingatan.search import _cache, conflict_sim, core, vocab


def _trace_sql(conn: sqlite3.Connection) -> tuple[list[str], Any]:
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    return seen, lambda: conn.set_trace_callback(None)


def test_open_conflict_ids_query_plan_uses_unique_id_index(ctx: Context) -> None:
    f1 = facts.remember(
        ctx, "Tarif kurir cabang alfa adalah Rp 10.000.", entities=["kurir"], check_conflicts=False
    ).fact_id
    f2 = facts.remember(
        ctx, "Tarif kurir cabang alfa adalah Rp 12.000.", entities=["kurir"], check_conflicts=False
    ).fact_id
    assert f1 and f2
    named = json.dumps(sorted([f1, f2]))
    plan_rows = ctx.business.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT f.id, f.valid_from, f.valid_to "
        "FROM json_each(:ids) j CROSS JOIN facts f ON f.id = j.value "
        "WHERE f.superseded_by IS NULL AND f.retracted_at IS NULL "
        f"AND {ctx.visible_sql(ctx.business, alias='f')}",
        {"ids": named, **ctx.params},
    ).fetchall()
    details = " | ".join(str(row["detail"]) for row in plan_rows)
    assert "sqlite_autoindex_facts_1" in details
    assert "id=?" in details
    assert "facts_superseded_by" not in details


def test_open_conflict_ids_cache_hit_non_mutation_and_cleanup(ctx: Context) -> None:
    f1 = facts.remember(
        ctx, "Harga kopi susu toko-a Rp 18.000.", entities=["kopi"], check_conflicts=False
    ).fact_id
    f2 = facts.remember(
        ctx, "Harga kopi susu toko-a Rp 20.000.", entities=["kopi"], check_conflicts=False
    ).fact_id
    assert f1 and f2
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
        (f1, f2, timeutil.iso(timeutil.now())),
    )

    first = _cache._open_conflict_ids(ctx)
    assert first == {f1, f2}
    # Mutating caller's copy must never corrupt the cached frozenset.
    first.add("f_corrupted")
    first.clear()

    seen, stop = _trace_sql(ctx.business)
    try:
        second = _cache._open_conflict_ids(ctx)
    finally:
        stop()
    assert second == {f1, f2}
    assert not any("FROM json_each" in stmt or "FROM conflicts" in stmt for stmt in seen)

    # Resolving the conflict invalidates immediately via change marker.
    ctx.business.execute(
        "UPDATE conflicts SET resolved_at = ? WHERE fact_a = ? AND fact_b = ?",
        (timeutil.iso(timeutil.now()), f1, f2),
    )
    assert _cache._open_conflict_ids(ctx) == set()

    # Empty result is also cached until next write.
    seen_empty, stop_empty = _trace_sql(ctx.business)
    try:
        assert _cache._open_conflict_ids(ctx) == set()
    finally:
        stop_empty()
    assert not any("FROM conflicts" in stmt for stmt in seen_empty)

    assert _cache._open_conflict_ids_cache
    search.drop_connection_caches(ctx.business)
    assert not any(
        ctx.business in conns for conns, _ids in _cache._open_conflict_ids_cache.values()
    )
    assert not any(ctx.business in conns for conns, _cnt in _cache._valid_count_cache.values())

    # Re-populate and verify clear_caches wipes all new caches too.
    assert _cache._open_conflict_ids(ctx) == set()
    assert _cache._valid_fact_count(ctx) == 2
    search.clear_caches()
    assert len(_cache._open_conflict_ids_cache) == 0
    assert len(_cache._open_conflict_ids_bounds) == 0
    assert len(_cache._valid_count_cache) == 0
    assert len(_cache._valid_count_bounds) == 0


def test_caches_isolate_agents_and_businesses_and_respect_validity_bounds(
    ingatan_home: Path,
) -> None:
    t0 = datetime(2026, 11, 20, 10, 0, 10, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    with (
        open_context(Scope("toko-a", "agen-satu", ingatan_home)) as ctx_a1,
        open_context(Scope("toko-a", "agen-dua", ingatan_home)) as ctx_a2,
        open_context(Scope("toko-b", "agen-satu", ingatan_home)) as ctx_b1,
    ):
        shared = facts.remember(
            ctx_a1, "Jadwal buka toko-a pukul 08:00.", entities=["toko-a"], tier="business"
        ).fact_id
        priv = facts.remember(
            ctx_a1,
            "Catatan pribadi agen-satu soal jam buka.",
            entities=["toko-a"],
            tier="agent",
            check_conflicts=False,
        ).fact_id
        assert shared and priv
        ctx_a1.business.execute(
            "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
            (shared, priv, timeutil.iso(t0)),
        )
        # Expire `priv` 20 seconds later inside the same minute.
        ctx_a1.business.execute(
            "UPDATE facts SET valid_to = ? WHERE id = ?",
            (timeutil.iso(t0 + timedelta(seconds=20)), priv),
        )

        # Agent isolation for both _open_conflict_ids and _valid_fact_count.
        assert _cache._open_conflict_ids(ctx_a1) == {shared, priv}
        assert _cache._open_conflict_ids(ctx_a2) == set()
        assert _cache._valid_fact_count(ctx_a1) == 2
        assert _cache._valid_fact_count(ctx_a2) == 1

        # Business isolation: toko-b has its own empty business DB.
        assert _cache._open_conflict_ids(ctx_b1) == set()
        assert _cache._valid_fact_count(ctx_b1) == 0

        # Crossing valid_to invalidates cached conflict IDs and valid count.
        timeutil.set_now(t0 + timedelta(seconds=25))
        assert _cache._open_conflict_ids(ctx_a1) == set()
        assert _cache._valid_fact_count(ctx_a1) == 1

        # Crossing back before valid_to also misses the forward interval and restores both.
        timeutil.set_now(t0 + timedelta(seconds=5))
        assert _cache._open_conflict_ids(ctx_a1) == {shared, priv}
        assert _cache._valid_fact_count(ctx_a1) == 2

        # Add a future-dated fact via direct SQL marker bump -> crosses valid_from boundary.
        future_id = facts.remember(
            ctx_a1,
            "Promo mendatang toko-a.",
            entities=["toko-a"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        assert future_id
        ctx_a1.business.execute(
            "UPDATE facts SET valid_from = ? WHERE id = ?",
            (timeutil.iso(t0 + timedelta(seconds=40)), future_id),
        )
        assert _cache._valid_fact_count(ctx_a1) == 2
        timeutil.set_now(t0 + timedelta(seconds=45))
        assert _cache._valid_fact_count(ctx_a1) == 2  # priv expired at +20, future active at +40
        # Custom validity_sql bypasses the default cache.
        assert (
            _cache._valid_fact_count(
                ctx_a1, core.is_valid_sql("f", as_of_mode=True), timeutil.iso(t0)
            )
            == 2
        )


def test_entity_counts_preserves_canonical_spelling_dedup_and_warms_valid_count(
    ctx: Context,
) -> None:
    t0 = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    # Insert raw JSON rows to exercise count(DISTINCT f.seq) and mixed-case tie-breaking.
    iso_t0 = timeutil.iso(t0)
    for fid, text, ents in (
        (
            "f_ent_1",
            "Pengiriman ke Pak Budi lewat jalur barat.",
            ["Pak Budi", "Pak Budi", "Jalur Barat"],
        ),
        (
            "f_ent_2",
            "Tagihan Pak Budi jatuh tempo Jumat.",
            ["Pak Budi", "pak budi", "Kopi Arabika"],
        ),
        ("f_ent_3", "Faktur pak budi sudah lunas.", ["pak budi"]),
    ):
        ctx.business.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, category, pinned, "
            "valid_from, source, created_at) "
            "VALUES (?, ?, ?, '[]', 'business', ?, 'stable', 'fact', 0, ?, '{}', ?)",
            (fid, text, json.dumps(ents), ctx.scope.agent, iso_t0, iso_t0),
        )
    counts = _cache.entity_counts(ctx, iso_t0)
    # Row 1: Pak Budi (deduped once), Row 2: Pak Budi + pak budi (1 each), Row 3: pak budi (1).
    # Tie between "Pak Budi" (2) and "pak budi" (2) breaks lexicographically -> "pak budi".
    assert counts["pak budi"] == ("pak budi", 4)
    assert counts["jalur barat"] == ("Jalur Barat", 1)
    assert counts["kopi arabika"] == ("Kopi Arabika", 1)

    # _valid_fact_count was warmed by entity_counts -> zero SQL scan of facts!
    seen, stop = _trace_sql(ctx.business)
    try:
        assert _cache._valid_fact_count(ctx, time_param=iso_t0) == 3
    finally:
        stop()
    assert not any("FROM facts" in stmt for stmt in seen)

    # entity_doc_freqs stays pure fact_entities (lowercased counts per fact).
    dfs = _cache.entity_doc_freqs(ctx, iso_t0)
    assert dfs["pak budi"] == 3
    assert dfs["jalur barat"] == 1
    assert dfs["kopi arabika"] == 1


def test_page_revision_cache_paging_revisions_lru_and_scope_isolation() -> None:
    assert _cache.PAGE_SHIFT == 8
    assert _cache.PAGE_SIZE == 256

    cache: _cache.PageRevisionCache[str] = _cache.PageRevisionCache(max_pages=2)
    assert cache.page_id(0) == 0
    assert cache.page_id(255) == 0
    assert cache.page_id(256) == 1
    assert cache.page_id(511) == 1
    assert cache.page_bounds(0) == (0, 256)
    assert cache.page_bounds(2) == (512, 768)

    loads: list[tuple[int, int]] = []

    def make_loader(tag: str) -> Any:
        def _load(lo: int, hi: int) -> dict[int, str]:
            loads.append((lo, hi))
            return {lo: f"{tag}:{lo}", lo + 1: f"{tag}:{lo + 1}"}

        return _load

    scope_a = ("toko-a", "asisten")
    scope_b = ("toko-b", "asisten")

    p0 = cache.get_or_load_page(scope_a, 0, rev := (1, 10), make_loader("a"))
    assert p0 == {0: "a:0", 1: "a:1"}
    assert cache.get_item(scope_a, 0, rev) == "a:0"
    assert cache.get_item(scope_a, 10, rev) is None
    # Same revision hits cache without calling loader.
    assert cache.get_or_load_page(scope_a, 0, rev, make_loader("stale")) == p0
    assert len(loads) == 1

    # Different page with separate revision stays independent.
    cache.get_or_load_page(scope_a, 1, (1, 20), make_loader("p1"))
    assert len(loads) == 2
    # Updating revision on page 1 reloads only page 1; page 0 stays warm.
    assert cache.get_page(scope_a, 0, (1, 10)) is not None
    assert cache.get_page(scope_a, 1, (1, 21)) is None
    cache.get_or_load_page(scope_a, 1, (1, 21), make_loader("p1-v2"))
    assert cache.get_item(scope_a, 256, (1, 21)) == "p1-v2:256"
    assert cache.get_item(scope_a, 0, (1, 10)) == "a:0"

    # Scope isolation + LRU eviction at max_pages=2 evicts page 1 (page 0 was touched last).
    cache.get_or_load_page(scope_b, 0, rev, make_loader("b"))
    assert len(cache) == 2
    assert cache.get_page(scope_a, 1, (1, 21)) is None
    assert cache.get_item(scope_a, 0, (1, 10)) == "a:0"
    assert cache.get_item(scope_b, 0, rev) == "b:0"

    # Targeted invalidation helpers.
    cache.invalidate_seq(scope_a, 42)
    assert cache.get_page(scope_a, 0, (1, 10)) is None
    cache.get_or_load_page(scope_a, 2, (2, 1), make_loader("p2"))
    cache.invalidate_from(scope_a, 512)
    assert cache.get_page(scope_a, 2, (2, 1)) is None
    cache.invalidate_scope(scope_b)
    assert len(cache) == 0

    with pytest.raises(ValueError, match="max_pages"):
        _cache.PageRevisionCache(max_pages=0)
    with pytest.raises(ValueError, match="page_shift"):
        _cache.PageRevisionCache(page_shift=-1)
    with pytest.raises(ValueError, match="seq"):
        cache.page_id(-1)
    with pytest.raises(ValueError, match="page_id"):
        cache.page_bounds(-1)


def _legacy_is_distinctive(raw: str, idx: int, folded: str) -> bool:
    if len(folded) < 4 or folded.isdigit() or folded in vocab._NON_VETO_WORDS:
        return False
    if not any(ch.isalpha() for ch in raw):
        return False
    has_digit = any(ch.isdigit() for ch in raw)
    if idx > 0 and raw[0].isupper():
        return True
    if any(ch.isupper() for ch in raw[1:]):
        return True
    return has_digit


@pytest.mark.parametrize(
    ("raw", "idx"),
    [
        ("Cikarang", 0),
        ("Cikarang", 1),
        ("SKU101", 0),
        ("1abc", 0),
        ("1234", 0),
        ("aBcd", 0),
        ("abcd", 2),
        ("abc", 1),
        ("Senin", 1),
        ("----", 1),
        ("12--", 0),
        ("1a--", 0),
        ("Café", 1),
        ("café2", 0),
        ("Über", 0),
        ("überX", 0),
    ],
)
def test_is_distinctive_token_matches_legacy_for_ascii_and_unicode(raw: str, idx: int) -> None:
    folded = vocab._fold(raw)
    assert vocab._is_distinctive_token(raw, idx, folded) == _legacy_is_distinctive(raw, idx, folded)


def test_rare_veto_prepared_equivalence_and_batched_vocab_query(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed background facts so total_valid >= 3 and vocab table is populated.
    facts.remember(ctx, "Jam operasional kantor pusat Senin sampai Jumat.", check_conflicts=False)
    facts.remember(ctx, "Kurir reguler berangkat pukul sembilan pagi.", check_conflicts=False)
    for text in (
        "Gudang Cikarang buka operasional pukul 07:00 WIB.",
        "Gudang Sidoarjo buka operasional pukul 07:00 WIB.",
        "Gudang Semarang buka operasional pukul 07:00 WIB.",
        "Gudang Makassar buka operasional pukul 07:00 WIB.",
    ):
        facts.remember(
            ctx, text, entities=["gudang"], keywords=["gudang", "buka"], check_conflicts=False
        )

    pairs = [
        (
            "Gudang Cikarang buka operasional pukul 07:00 WIB.",
            "Gudang Sidoarjo buka operasional pukul 07:00 WIB.",
            {"cikarang"},
            {"sidoarjo"},
            True,
        ),
        (
            "Warehouse Jakarta operates daily at 08:00.",
            "Warehouse Bandung operates daily at 08:00.",
            {"jakarta"},
            {"bandung"},
            True,
        ),
        (
            "Supplier gula pasir adalah toko-a.",
            "Supplier gula pasir adalah toko-b.",
            {"toko"},
            {"toko"},
            False,
        ),
        (
            "Admin gudang toko adalah Rini pada shift pagi.",
            "Admin gudang toko adalah Sari pada shift pagi.",
            {"rini"},
            {"sari"},
            False,
        ),
        (
            "Gudang Cikarang buka pukul 07:00.",
            "Gudang Sidoarjo buka pukul 08:00.",
            set(),
            {"sidoarjo"},
            False,
        ),
    ]
    for text_a, text_b, only_a, only_b, expected in pairs:
        prep_a = vocab.prepare_rare_candidates(text_a)
        prep_b = vocab.prepare_rare_candidates(text_b)
        tokens_a = set(only_a) | {"gudang", "buka"}
        tokens_b = set(only_b) | {"gudang", "buka"}
        got_direct = vocab.rare_symmetric_diff_veto(
            ctx,
            text_a,
            text_b,
            tokens_a,
            tokens_b,
            shared_ent_words=frozenset({"gudang"}),
            total_valid=6,
        )
        got_prep = vocab.rare_symmetric_diff_veto_prepared(
            ctx, prep_a, prep_b, only_a, only_b, total_valid=6
        )
        assert got_direct == expected
        assert got_prep == expected

    # Batched vocab lookup: scoring multiple distinct-location candidates calls
    # `_fact_term_dfs_checked` exactly ONCE.
    calls: list[list[str]] = []
    real_checked = vocab._fact_term_dfs_checked

    def spy_checked(c: Context, terms: Any) -> tuple[dict[str, int], bool]:
        terms_list = list(terms)
        calls.append(terms_list)
        return real_checked(c, terms_list)

    monkeypatch.setattr(conflict_sim, "_fact_term_dfs_checked", spy_checked)
    hits = search.similar_facts(
        ctx,
        "Gudang Balikpapan buka operasional pukul 07:00 WIB.",
        entities=["gudang"],
        keywords=["gudang", "buka", "operasional"],
    )
    assert hits == []
    assert len(calls) == 1
    assert "balikpapan" in calls[0]
    assert {"cikarang", "sidoarjo", "semarang", "makassar"}.issubset(set(calls[0]))
