"""In an open conflict pair whose two facts are both returned, the newer one comes first."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import search
from ingatan.scope import Context

InsertFact = Callable[..., str]

# The old value matches the query better (the word twice, a shorter text), so on score
# alone it leads; the newer fact that corrects it is longer and says it once.
OLD = "Ongkir Surabaya: ongkir Rp 12.000 per kg."
NEW = (
    "Mulai bulan ini tarif kirim paket reguler ke kota Surabaya naik menjadi Rp 14.000 per kg, "
    "termasuk ongkir untuk pesanan yang sudah dibayar."
)


def _pair(ctx: Context, insert_fact: InsertFact) -> tuple[str, str]:
    old = insert_fact(ctx.business, text=OLD, kind="volatile", valid_from="2026-11-01T09:00:00Z")
    new = insert_fact(ctx.business, text=NEW, kind="volatile", valid_from="2026-11-03T09:00:00Z")
    return old, new


def _conflict(ctx: Context, a: str, b: str, *, resolved: bool = False) -> None:
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at, resolved_at) VALUES (?, ?, 't', ?)",
        (a, b, "2026-11-04T00:00:00Z" if resolved else None),
    )


def _order(ctx: Context, **kwargs: object) -> list[str]:
    return [h.id for h in search.recall(ctx, "ongkir surabaya", touch=False, **kwargs).facts]  # type: ignore[arg-type]


def test_on_score_alone_the_old_value_leads(ctx: Context, insert_fact: InsertFact) -> None:
    old, new = _pair(ctx, insert_fact)
    assert _order(ctx) == [old, new]  # no pair: nothing is in doubt, the score decides


def test_the_newer_fact_of_an_open_pair_comes_first(ctx: Context, insert_fact: InsertFact) -> None:
    old, new = _pair(ctx, insert_fact)
    _conflict(ctx, old, new)
    hits = search.recall(ctx, "ongkir surabaya", touch=False).facts
    assert [h.id for h in hits] == [new, old]
    assert all("possible conflict" in h.status for h in hits)  # both stay in doubt


def test_a_resolved_pair_leaves_the_order_to_the_score(
    ctx: Context, insert_fact: InsertFact
) -> None:
    old, new = _pair(ctx, insert_fact)
    _conflict(ctx, new, old, resolved=True)
    assert _order(ctx) == [old, new]


def test_a_look_into_the_past_is_not_reordered(ctx: Context, insert_fact: InsertFact) -> None:
    old, new = _pair(ctx, insert_fact)
    _conflict(ctx, old, new)
    assert _order(ctx, as_of="2026-11-05T00:00:00Z") == [old, new]


def test_a_chain_of_pairs_puts_each_correction_ahead_of_what_it_corrects(
    ctx: Context, insert_fact: InsertFact
) -> None:
    oldest = insert_fact(ctx.business, text=OLD, kind="volatile", valid_from="2026-11-01T09:00:00Z")
    middle = insert_fact(
        ctx.business,
        text="Ongkir ke Surabaya sempat Rp 13.000 per kg untuk paket reguler minggu lalu.",
        kind="volatile",
        valid_from="2026-11-02T09:00:00Z",
    )
    newest = insert_fact(ctx.business, text=NEW, kind="volatile", valid_from="2026-11-03T09:00:00Z")
    _conflict(ctx, oldest, middle)
    _conflict(ctx, middle, newest)
    order = _order(ctx)
    assert order.index(middle) < order.index(oldest)
    assert order.index(newest) < order.index(middle)


def test_the_newer_fact_wins_even_at_limit_one(ctx: Context, insert_fact: InsertFact) -> None:
    old, new = _pair(ctx, insert_fact)
    _conflict(ctx, old, new)
    hits = search.recall(ctx, "ongkir surabaya", limit=1, touch=False).facts
    assert [h.id for h in hits] == [new]


def test_the_newer_fact_just_beyond_limit_five_is_promoted(
    ctx: Context, insert_fact: InsertFact
) -> None:
    old, new = _pair(ctx, insert_fact)
    _conflict(ctx, old, new)
    for n in range(4):
        insert_fact(
            ctx.business,
            text=(
                "Ongkir surabaya: ongkir surabaya ongkir surabaya ongkir surabaya "
                "ongkir surabaya."
            ),
            entities=["ongkir", "surabaya"],
            keywords=["ongkir", "surabaya"],
            valid_from=f"2026-11-0{n}T09:00:00Z",
        )
    hits = search.recall(ctx, "ongkir surabaya", limit=5, touch=False).facts
    ids = [h.id for h in hits]
    assert new in ids
    assert old not in ids
