"""`log.ord` (schema version 9) orders entries of the two files inside one second."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ingatan import audit, facts
from ingatan.audit import _undo
from ingatan.errors import ValidationError
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def _entry(ctx: Context, fact_id: str, op: str) -> int:
    return [e for e in audit.entries(ctx, fact_id=fact_id) if e.op == op][-1].id


def _ord(ctx: Context, log_id: int) -> int | None:
    for conn in ctx.connections():
        row = conn.execute("SELECT ord FROM log WHERE id = ?", (log_id,)).fetchone()
        if row is not None:
            return row["ord"]
    raise AssertionError(log_id)


def test_two_separate_calls_in_one_second_are_ordered_by_their_write_time(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    mine = facts.remember(ctx, "Retur lewat WhatsApp admin", keywords=["retur"]).fact_id
    glob_fact = facts.remember(ctx, "Kebijakan retur 7 hari", tier="global").fact_id
    assert mine is not None and glob_fact is not None
    # One frozen second. The business `link` is written first, the global `confirm` after.
    facts.link_facts(ctx, mine, glob_fact, relation="part_of")
    facts.confirm(ctx, glob_fact, "masih berlaku")
    link = _entry(ctx, mine, "link")
    confirm = _entry(ctx, glob_fact, "confirm")
    frozen_clock.advance(seconds=5)

    with pytest.raises(ValidationError, match=rf"{confirm} \(confirm\)"):
        audit.undo(ctx, link)
    audit.undo(ctx, confirm)
    audit.undo(ctx, link)


def test_the_same_call_case_still_works(make_ctx: MakeContext, frozen_clock: Any) -> None:
    ctx = make_ctx()
    target = facts.remember(ctx, "Catatan target tautan", keywords=["catatan"]).fact_id
    glob_fact = facts.remember(ctx, "Zona waktu pengguna WIB", tier="global").fact_id
    assert target is not None and glob_fact is not None
    facts.remember(ctx, "Zona waktu pengguna WIB", tier="global", related_to=[target])
    confirm = _entry(ctx, glob_fact, "confirm")
    link = _entry(ctx, glob_fact, "link")
    frozen_clock.advance(seconds=5)

    with pytest.raises(ValidationError, match=rf"{link} \(link\)"):
        audit.undo(ctx, confirm)
    audit.undo(ctx, link)
    audit.undo(ctx, confirm)


def _row(conn: Any, log_id: int | None, ts: str, ord_value: int | None) -> int:
    """A log row of `f_x`, written the way a database from before version 9 holds it when
    `ord_value` is None."""
    cursor = conn.execute(
        "INSERT INTO log (id, ts, agent, op, fact_id, tier, owner, change, ord) "
        "VALUES (?, ?, 'a', 'pin', 'f_x', 'business', 'a', "
        '\'{"before": {"pinned": false}, "after": {"pinned": true}}\', ?)',
        (log_id, ts, ord_value),
    )
    return int(cursor.lastrowid)


def _later(ctx: Context, conn: Any, entry: int, ts: str) -> list[int]:
    return [i for i, _ in _undo._later_entries(ctx, conn, entry, ts, {"f_x"})]  # pyright: ignore[reportPrivateUsage]


def _pair(
    make_ctx: MakeContext, glob_ord: int | None, biz_ord: int | None
) -> tuple[Context, int, int]:
    ctx = make_ctx()
    ts = "2026-11-11T09:00:00Z"
    ctx.business.execute("BEGIN IMMEDIATE")
    biz = _row(ctx.business, None, ts, biz_ord)
    ctx.business.execute("COMMIT")
    ctx.glob.execute("BEGIN IMMEDIATE")
    glob = _row(ctx.glob, None, ts, glob_ord)
    ctx.glob.execute("COMMIT")
    return ctx, biz, glob


@pytest.mark.parametrize(("glob_ord", "biz_ord"), [(None, None), (None, 5), (5, None), (7, 7)])
def test_an_unordered_pair_falls_back_to_the_fixed_rule(
    make_ctx: MakeContext, glob_ord: int | None, biz_ord: int | None
) -> None:
    ctx, biz, glob = _pair(make_ctx, glob_ord, biz_ord)
    ts = "2026-11-11T09:00:00Z"
    assert _later(ctx, ctx.glob, glob, ts) == [biz]  # business is the later one
    assert _later(ctx, ctx.business, biz, ts) == []


def test_a_pair_with_both_values_is_ordered_by_them(make_ctx: MakeContext) -> None:
    ts = "2026-11-11T09:00:00Z"
    ctx, biz, glob = _pair(make_ctx, glob_ord=9, biz_ord=5)  # business was written first
    assert _later(ctx, ctx.glob, glob, ts) == []
    assert _later(ctx, ctx.business, biz, ts) == [glob]


def test_every_write_gets_a_strictly_increasing_value(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    ids = []
    for n in range(200):
        fact = facts.remember(ctx, f"Catatan nomor {n} tokoku", keywords=["catatan"]).fact_id
        assert fact is not None
        ids.append(_entry(ctx, fact, "create"))
    values = [_ord(ctx, i) for i in ids]
    assert all(v is not None for v in values)
    assert values == sorted(set(values))  # type: ignore[type-var]


def test_the_value_is_distinct_on_a_coarse_or_stepping_back_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(audit.time, "time_ns", lambda: 1_000_000)
    first = [audit._next_ord() for _ in range(5)]  # pyright: ignore[reportPrivateUsage]
    assert first == sorted(set(first))
    monkeypatch.setattr(audit.time, "time_ns", lambda: 1)  # the clock went back
    assert audit._next_ord() > first[-1]  # pyright: ignore[reportPrivateUsage]


def test_undo_entries_get_a_value_too(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    fact = facts.remember(ctx, "Harga kopi 50 ribu", keywords=["harga"]).fact_id
    assert fact is not None
    create = _entry(ctx, fact, "create")
    undo = audit.undo(ctx, create)
    created = _ord(ctx, create)
    undone = _ord(ctx, undo)
    assert created is not None and undone is not None and undone > created


def test_forget_leaves_the_value_and_it_holds_no_content(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    fact = facts.remember(ctx, "Rahasia gudang belakang", keywords=["gudang"]).fact_id
    assert fact is not None
    create = _entry(ctx, fact, "create")
    before = _ord(ctx, create)
    facts.forget(ctx, fact, by_user=True)
    assert audit.get(ctx, create).change is None
    assert _ord(ctx, create) == before
