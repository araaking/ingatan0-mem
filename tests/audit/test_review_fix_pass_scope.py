"""A consolidation pass belongs to the process that opened it, not to every caller that shares
the agent name; and `log` orders same-second entries of the two files by `ord`."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from ingatan import audit, facts
from ingatan.errors import ValidationError
from ingatan.facts.consolidate import start_pass
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def _as_other_process(ctx: Context, pass_id: int) -> None:
    """Make the pass look opened by another process (the MCP session of the same agent)."""
    row = ctx.business.execute("SELECT counts FROM passes WHERE id = ?", (pass_id,)).fetchone()
    counts = json.loads(row["counts"])
    counts["pid"] = counts["pid"] + 1
    ctx.business.execute("UPDATE passes SET counts = ? WHERE id = ?", (json.dumps(counts), pass_id))
    ctx.business.commit()


def test_the_process_that_opened_the_pass_is_still_held_to_it(ctx: Context) -> None:
    work = start_pass(ctx)
    with pytest.raises(ValidationError, match=f"pass #{work.pass_id} is open"):
        facts.remember(ctx, "Fakta tanpa sumber", keywords=["x"], tier="business")


def test_another_process_with_the_same_agent_name_is_not_refused_or_tagged(ctx: Context) -> None:
    work = start_pass(ctx)
    _as_other_process(ctx, work.pass_id)
    saved = facts.remember(ctx, "Catatan user lewat CLI", keywords=["cli"], tier="business")
    assert saved.fact_id
    assert audit.active_pass_id(ctx) is None
    assert audit.entries(ctx, pass_id=work.pass_id) == []


def test_a_proposal_is_not_held_to_derived_from(ctx: Context) -> None:
    work = start_pass(ctx)
    res = facts.remember(
        ctx, "Usulan model tanpa sumber", keywords=["usul"], tier="business", as_proposal=True
    )
    assert res.proposal_id
    assert work.pass_id


def _fact_at(ctx: Context, text: str, tier: str) -> str:
    res = facts.remember(ctx, text, keywords=["k"], tier=tier)
    assert res.fact_id
    return res.fact_id


def test_log_orders_same_second_entries_of_both_files_by_ord(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    mine = _fact_at(ctx, "Retur lewat WhatsApp admin", "business")
    glob_fact = _fact_at(ctx, "Kebijakan retur 7 hari", "global")
    # One frozen second. The global confirm is written first, the business confirm after.
    facts.confirm(ctx, glob_fact, "masih berlaku")
    facts.confirm(ctx, mine, "masih berlaku")
    confirms = [e for e in audit.entries(ctx) if e.op == "confirm"]
    assert [e.fact_id for e in confirms] == [glob_fact, mine]
    newest = [e for e in audit.entries(ctx, newest_first=True) if e.op == "confirm"]
    assert [e.fact_id for e in newest] == [mine, glob_fact]
