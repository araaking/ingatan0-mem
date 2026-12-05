"""Undo: a later entry that was itself undone no longer blocks, and entries written in the
same second to the two files are ordered the way one call writes them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ingatan import audit, facts, proposals
from ingatan.errors import ValidationError
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def _fact(ctx: Context, text: str, **kw: Any) -> str:
    kw.setdefault("entities", ["kopi"])
    kw.setdefault("keywords", ["harga"])
    result = facts.remember(ctx, text, **kw)
    assert result.fact_id is not None
    return result.fact_id


def _entry(ctx: Context, fact_id: str, op: str) -> int:
    return [e for e in audit.entries(ctx, fact_id=fact_id) if e.op == op][-1].id


def _open(ctx: Context, fact_id: str) -> bool:
    for conn in ctx.connections():
        row = conn.execute("SELECT valid_to FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return row["valid_to"] is None
    raise AssertionError(fact_id)


# ---- F1: an undone later entry does not block -------------------------------------------


def test_the_create_of_the_replacement_can_be_undone_after_its_supersede_was_undone(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    old = _fact(ctx, "Biaya admin 50 ribu")
    new = _fact(ctx, "Biaya admin 55 ribu")
    facts.supersede(ctx, old, new)
    supersede = _entry(ctx, old, "supersede")
    frozen_clock.advance(seconds=5)
    audit.undo(ctx, supersede)

    audit.undo(ctx, _entry(ctx, new, "create"))

    assert not _open(ctx, new)
    with pytest.raises(ValidationError, match="already undone"):
        audit.undo(ctx, supersede)


def test_a_later_entry_that_was_not_undone_still_blocks(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    old = _fact(ctx, "Biaya admin 50 ribu")
    new = _fact(ctx, "Biaya admin 55 ribu")
    facts.supersede(ctx, old, new)
    frozen_clock.advance(seconds=5)
    with pytest.raises(ValidationError, match="later entries"):
        audit.undo(ctx, _entry(ctx, new, "create"))
    assert _open(ctx, new)


def test_the_create_of_the_agent_fact_can_be_undone_after_a_queued_supersede_was_undone(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx(require_approval=True)
    pid = facts.remember(
        ctx, "Biaya admin 50 ribu", entities=["kopi"], keywords=["harga"], tier="business"
    ).proposal_id
    assert pid is not None
    shared = proposals.approve(ctx, pid)
    mine = _fact(ctx, "Biaya admin 55 ribu")
    facts.supersede(ctx, shared, mine)
    supersede = _entry(ctx, shared, "supersede")
    frozen_clock.advance(seconds=5)
    audit.undo(ctx, supersede)

    audit.undo(ctx, _entry(ctx, mine, "create"))

    assert not _open(ctx, mine)


# ---- F2: same-second entries of the two files -------------------------------------------


def _same_second_confirm_and_link(ctx: Context) -> tuple[int, int, str]:
    """`remember` of an open global text with `related_to`: the confirm goes to global.db,
    then the link to the business file, in one call and one second."""
    target = _fact(ctx, "Catatan target tautan", keywords=["catatan"], entities=["tokoku"])
    global_fact = facts.remember(ctx, "Zona waktu pengguna WIB", tier="global").fact_id
    assert global_fact is not None
    again = facts.remember(ctx, "Zona waktu pengguna WIB", tier="global", related_to=[target])
    assert again.fact_id == global_fact
    confirm = _entry(ctx, global_fact, "confirm")
    link = _entry(ctx, global_fact, "link")
    return confirm, link, global_fact


def test_the_link_is_undone_first_then_the_confirm_of_the_same_second(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    confirm, link, _ = _same_second_confirm_and_link(ctx)
    frozen_clock.advance(seconds=5)

    audit.undo(ctx, link)
    audit.undo(ctx, confirm)


def test_the_confirm_cannot_be_undone_before_the_link_written_after_it(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    confirm, link, _ = _same_second_confirm_and_link(ctx)
    frozen_clock.advance(seconds=5)

    with pytest.raises(ValidationError, match=rf"{link} \(link\)"):
        audit.undo(ctx, confirm)
    audit.undo(ctx, link)
    audit.undo(ctx, confirm)


def test_a_business_entry_of_an_earlier_second_never_blocks_a_global_one(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    mine = _fact(ctx, "Retur lewat WhatsApp admin", keywords=["retur"])
    glob_fact = facts.remember(ctx, "Kebijakan retur 7 hari", tier="global").fact_id
    assert glob_fact is not None
    frozen_clock.advance(seconds=5)
    facts.link_facts(ctx, mine, glob_fact, relation="part_of")
    link = _entry(ctx, mine, "link")
    # The link is later than the global create, so only the link may go first.
    with pytest.raises(ValidationError, match="later entries"):
        audit.undo(ctx, _entry(ctx, glob_fact, "create"))
    audit.undo(ctx, link)
    audit.undo(ctx, _entry(ctx, glob_fact, "create"))
