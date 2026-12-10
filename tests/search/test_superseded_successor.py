from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ingatan import facts, search
from ingatan.scope import Context, Scope, open_context

MakeContext = Callable[..., Context]

OLD_TEXT = "Ongkir ke Bandung pakai JNE Rp10.000"
NEW_TEXT = "Pengiriman luar kota sekarang lewat SiCepat, tarif 12 ribu"
QUERY = "ongkir JNE Bandung"


def rem(ctx: Context, text: str, **kw: Any) -> str:
    kw.setdefault("keywords", ["x"])
    result = facts.remember(ctx, text, dedup=False, check_conflicts=False, **kw)
    assert result.fact_id is not None
    return result.fact_id


def ids(result: search.RecallResult) -> list[str]:
    return [h.id for h in result.facts]


def test_a_differently_worded_correction_is_found_through_the_old_wording(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    result = search.recall(ctx, QUERY)
    assert ids(result) == [new]
    assert result.facts[0].replaces == old
    assert result.facts[0].text == NEW_TEXT
    assert result.facts[0].status == "valid"


def test_a_chain_of_two_supersedes_leads_to_the_live_end(ctx: Context) -> None:
    v1 = rem(ctx, OLD_TEXT)
    v2 = rem(ctx, "Pengiriman luar kota lewat SiCepat, tarif 12 ribu")
    v3 = rem(ctx, "Kurir luar kota kini Anteraja dengan biaya 11 ribu")
    facts.supersede(ctx, v1, v2)
    facts.supersede(ctx, v2, v3)
    result = search.recall(ctx, QUERY)
    assert ids(result) == [v3]
    assert result.facts[0].replaces == v1


def test_a_hit_in_the_middle_of_a_chain_is_replaced_by_the_live_end(ctx: Context) -> None:
    v1 = rem(ctx, "Biaya antar paket reguler lewat kurir lama")
    v2 = rem(ctx, "Ongkir ke Surabaya pakai JNE Rp9.000")
    v3 = rem(ctx, "Kurir luar kota kini Anteraja dengan biaya 11 ribu")
    facts.supersede(ctx, v1, v2)
    facts.supersede(ctx, v2, v3)
    result = search.recall(ctx, "ongkir JNE Surabaya")
    assert ids(result) == [v3]
    assert result.facts[0].replaces == v2


def test_a_successor_the_caller_cannot_see_is_not_shown(make_ctx: MakeContext) -> None:
    writer = make_ctx(agent="penulis")
    reader = make_ctx(agent="pembaca")
    old = rem(writer, OLD_TEXT, tier="business")
    private = rem(writer, NEW_TEXT)  # the writer's own note: not visible to the reader
    # `supersede` would promote the private fact; point at it directly, as an old import could.
    writer.business.execute(
        "UPDATE facts SET superseded_by = ?, valid_to = '2026-11-10T00:00:00Z' WHERE id = ?",
        (private, old),
    )
    writer.business.commit()
    assert search.recall(reader, QUERY).facts == []
    # The writer sees their own successor.
    assert ids(search.recall(writer, QUERY)) == [private]


def test_a_promoted_successor_is_shown_to_everyone(make_ctx: MakeContext) -> None:
    writer = make_ctx(agent="penulis")
    reader = make_ctx(agent="pembaca")
    old = rem(writer, OLD_TEXT, tier="business")
    private = rem(writer, NEW_TEXT)
    facts.supersede(writer, old, private)
    hits = search.recall(reader, QUERY).facts
    assert [h.text for h in hits] == [NEW_TEXT]
    assert hits[0].tier == "business" and hits[0].replaces == old


def test_a_successor_in_another_business_is_never_followed(make_ctx: MakeContext) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    old = rem(toko_a, OLD_TEXT, tier="business")
    foreign = rem(toko_b, NEW_TEXT, tier="business")
    # A pointer to a fact that lives in another business file (corrupt, or imported).
    toko_a.business.execute("UPDATE facts SET superseded_by = ? WHERE id = ?", (foreign, old))
    toko_a.business.commit()
    assert search.recall(toko_a, QUERY).facts == []
    assert search.recall(toko_a, "SiCepat tarif").facts == []


def test_a_global_successor_is_followed_when_it_is_visible(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT, tier="business")
    new = rem(ctx, NEW_TEXT, tier="global")
    ctx.business.execute(
        "UPDATE facts SET superseded_by = ?, valid_to = ? WHERE id = ?",
        (new, "2026-11-10T00:00:00Z", old),
    )
    ctx.business.commit()
    result = search.recall(ctx, QUERY)
    assert ids(result) == [new]
    assert result.facts[0].tier == "global"


def test_a_retracted_successor_leads_nowhere(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    facts.retract(ctx, new, "wrong rate")
    assert search.recall(ctx, QUERY).facts == []


def test_a_retracted_link_in_the_middle_ends_the_chain(
    ctx: Context, insert_fact: Callable[..., str]
) -> None:
    v1 = rem(ctx, OLD_TEXT)
    v3 = rem(ctx, "Kurir luar kota kini Anteraja dengan biaya 11 ribu")
    middle = insert_fact(
        ctx.business,
        text="Pengiriman luar kota lewat SiCepat",
        superseded_by=v3,
        valid_to="2026-11-10T00:00:00Z",
        retracted_at="2026-11-10T00:00:00Z",
    )
    ctx.business.execute("UPDATE facts SET superseded_by = ? WHERE id = ?", (middle, v1))
    ctx.business.commit()
    assert search.recall(ctx, QUERY).facts == []


def test_a_retracted_fact_is_not_a_match_either(
    ctx: Context, insert_fact: Callable[..., str]
) -> None:
    new = rem(ctx, NEW_TEXT)
    insert_fact(
        ctx.business,
        text=OLD_TEXT,
        superseded_by=new,
        valid_to="2026-11-10T00:00:00Z",
        retracted_at="2026-11-10T00:00:00Z",
    )
    assert search.recall(ctx, QUERY).facts == []


def test_an_expired_successor_is_not_followed(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    ctx.business.execute(
        "UPDATE facts SET valid_to = ? WHERE id = ?", ("2026-11-11T00:00:00Z", new)
    )
    ctx.business.commit()
    assert search.recall(ctx, QUERY).facts == []


def test_a_loop_in_the_chain_ends_it(ctx: Context) -> None:
    a = rem(ctx, OLD_TEXT)
    b = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, a, b)
    ctx.business.execute(
        "UPDATE facts SET superseded_by = ?, valid_to = '2026-11-10T00:00:00Z' WHERE id = ?",
        (a, b),
    )
    ctx.business.commit()
    assert search.recall(ctx, QUERY).facts == []


def test_a_chain_longer_than_the_cap_ends_without_a_successor(
    ctx: Context, monkeypatch: Any
) -> None:
    monkeypatch.setattr("ingatan.search.core.MAX_SUPERSEDE_CHAIN", 2)
    v1 = rem(ctx, OLD_TEXT)
    v2 = rem(ctx, "Biaya kirim reguler dua")
    v3 = rem(ctx, "Biaya kirim reguler tiga")
    v4 = rem(ctx, "Kurir luar kota kini Anteraja dengan biaya 11 ribu")
    facts.supersede(ctx, v1, v2)
    facts.supersede(ctx, v2, v3)
    facts.supersede(ctx, v3, v4)
    assert search.recall(ctx, QUERY).facts == []


def test_include_closed_is_unchanged(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    result = search.recall(ctx, QUERY, include_closed=True)
    assert ids(result) == [old]
    assert result.facts[0].status == "superseded"
    assert result.facts[0].replaces is None


def test_a_point_in_time_query_is_unchanged(ctx: Context, frozen_clock: Any) -> None:
    old = rem(ctx, OLD_TEXT)
    frozen_clock.advance(days=2)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    frozen_clock.advance(days=1)
    result = search.recall(ctx, QUERY, as_of="2026-11-12")
    assert ids(result) == [old]
    assert result.facts[0].replaces is None


def test_a_successor_already_in_the_results_keeps_its_own_place(ctx: Context) -> None:
    new = rem(ctx, "Ongkir JNE Bandung sekarang SiCepat 12 ribu")
    old = rem(ctx, "Ongkir lama JNE")
    facts.supersede(ctx, old, new)
    result = search.recall(ctx, QUERY, limit=10)
    assert ids(result).count(new) == 1
    assert old not in ids(result)
    # It matched in its own right, so it is no stand-in for the old fact.
    assert next(h for h in result.facts if h.id == new).replaces is None


def test_the_successor_takes_the_rank_of_the_old_fact(ctx: Context) -> None:
    top = rem(ctx, "Ongkir JNE Bandung Rp8.000 reguler")
    old = rem(ctx, "Ongkir ke Bandung pakai JNE Rp10.000")
    low = rem(ctx, "Bandung kota tujuan favorit pelanggan")
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    assert ids(search.recall(ctx, QUERY)) == [top, new, low]


def test_several_old_facts_with_one_successor_show_it_once(ctx: Context) -> None:
    first = rem(ctx, "Ongkir ke Bandung pakai JNE Rp10.000 JNE JNE", keywords=["ongkir"])
    second = rem(ctx, "Ongkir ke Bandung pakai JNE reguler Rp11.000", keywords=["ongkir"])
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, first, new)
    facts.supersede(ctx, second, new)
    result = search.recall(ctx, QUERY, limit=5)
    assert ids(result) == [new]
    assert result.facts[0].replaces in (first, second)


def test_the_category_filter_applies_to_the_successor(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT, category="rule")
    new = rem(ctx, NEW_TEXT, category="fact")
    facts.supersede(ctx, old, new)
    assert search.recall(ctx, QUERY, category="rule").facts == []


def test_a_between_window_does_not_follow_the_chain(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    assert search.recall(ctx, QUERY, between=["2026-01-01", "2026-12-31"]).facts == []


def test_the_swapped_hit_is_counted_as_used_and_the_old_fact_is_not(ctx: Context) -> None:
    old = rem(ctx, OLD_TEXT)
    new = rem(ctx, NEW_TEXT)
    facts.supersede(ctx, old, new)
    search.recall(ctx, QUERY)
    uses = {
        r["id"]: r["use_count"]
        for r in ctx.business.execute("SELECT id, use_count FROM facts").fetchall()
    }
    assert uses[new] == 1
    assert uses[old] == 0


def test_a_miss_is_not_recorded_when_a_successor_answers(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, record_misses=True)
    with open_context(scope) as ctx:
        old = rem(ctx, OLD_TEXT)
        new = rem(ctx, NEW_TEXT)
        facts.supersede(ctx, old, new)
        assert ids(search.recall(ctx, QUERY)) == [new]
        assert ctx.business.execute("SELECT count(*) FROM recall_misses").fetchone()[0] == 0
        # A chain that ends nowhere is an empty answer, and is logged like any other.
        facts.retract(ctx, new, "wrong rate")
        assert search.recall(ctx, QUERY).facts == []
        assert ctx.business.execute("SELECT count(*) FROM recall_misses").fetchone()[0] == 1


def test_the_order_is_the_same_on_every_run(ctx: Context) -> None:
    olds = [rem(ctx, f"Ongkir ke Bandung pakai JNE paket {n}") for n in range(3)]
    news = [rem(ctx, f"Pengiriman luar kota lewat SiCepat tarif {n} ribu") for n in range(3)]
    for old, new in zip(olds, news, strict=True):
        facts.supersede(ctx, old, new)
    first = ids(search.recall(ctx, QUERY, limit=5, touch=False))
    for _ in range(3):
        assert ids(search.recall(ctx, QUERY, limit=5, touch=False)) == first
    assert sorted(first) == sorted(news)


def test_dead_versions_never_crowd_out_a_live_fact(ctx: Context) -> None:
    versions = [rem(ctx, f"Stok kaos hitam: {n}", keywords=["stok"]) for n in range(80)]
    for older, newer in itertools.pairwise(versions):
        facts.supersede(ctx, older, newer)
    white = rem(ctx, "Stok kaos putih: 5", keywords=["stok"])
    result = search.recall(ctx, "stok kaos", limit=5, touch=False)
    assert white in ids(result)
    assert versions[-1] in ids(result)
    assert not set(versions[:-1]) & set(ids(result))


def test_unneeded_superseded_rows_change_nothing(make_ctx: MakeContext, frozen_clock: Any) -> None:
    with_dead = make_ctx(business="toko-a")
    without = make_ctx(business="toko-b")
    for target in (with_dead, without):
        rem(target, "Ongkir ke Bandung pakai JNE Rp10.000", keywords=["ongkir"])
        rem(target, "Ongkir ke Surabaya pakai JNE Rp12.000", keywords=["ongkir"])
        rem(target, "Jam buka toko pukul sembilan pagi", keywords=["jam"])
    old = rem(with_dead, "Resep kue lapis legit pakai mentega", keywords=["resep"])
    new = rem(with_dead, "Bahan kue lapis sekarang margarin", keywords=["resep"])
    facts.supersede(with_dead, old, new)
    for query in ("ongkir JNE", "ongkir Bandung", "jam buka toko"):
        a = search.recall(with_dead, query, touch=False).facts
        b = search.recall(without, query, touch=False).facts
        assert [(h.text, h.score) for h in a] == [(h.text, h.score) for h in b]
        assert all(h.replaces is None for h in a)
