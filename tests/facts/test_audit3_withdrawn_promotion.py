"""A withdrawn statement does not come back through `supersede` (promotion of an agent fact)."""

from __future__ import annotations

from typing import Any

import pytest

from ingatan import facts, timeutil
from ingatan.errors import ValidationError
from ingatan.scope import Context

WRONG = "Ongkir ke Bandung Rp 25.000 per paket"
RIGHT = "Ongkir ke Bandung Rp 15.000 per paket"


def rem(ctx: Context, text: str, **kw: Any) -> str:
    result = facts.remember(ctx, text, keywords=["ongkir"], **kw)
    assert result.fact_id is not None, result.message
    return result.fact_id


def snapshot(ctx: Context) -> list[Any]:
    return [
        [tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
        for conn in ctx.connections()
        for table in ("facts", "log", "conflicts")
    ]


def test_supersede_refuses_to_promote_a_withdrawn_statement(ctx: Context) -> None:
    wrong = rem(ctx, WRONG, tier="business")
    facts.retract(ctx, wrong, "salah cetak di daftar harga")
    correct = rem(ctx, RIGHT, tier="business")
    private = rem(ctx, WRONG)  # the agent tier does not see the tombstone as a repeat
    before = snapshot(ctx)

    with pytest.raises(ValidationError, match="withdrawn") as caught:
        facts.supersede(ctx, correct, private)

    message = caught.value.message
    assert wrong in message and "salah cetak di daftar harga" in message
    assert f"withdrawn on {timeutil.iso(timeutil.now())[:10]}" in message
    # Nothing changed: the correct fact is open, nothing was promoted, nothing was logged.
    assert snapshot(ctx) == before
    row = ctx.business.execute("SELECT superseded_by FROM facts WHERE id = ?", (correct,))
    assert row.fetchone()["superseded_by"] is None


def test_remember_at_agent_tier_says_the_statement_was_withdrawn_in_a_wider_tier(
    ctx: Context,
) -> None:
    wrong = rem(ctx, WRONG, tier="business")
    facts.retract(ctx, wrong, "salah cetak di daftar harga")
    rem(ctx, RIGHT, tier="business")

    result = facts.remember(ctx, WRONG, keywords=["ongkir"])

    assert result.fact_id is not None  # still saved, as a private note
    assert "withdrawn" in result.message and wrong in result.message
    assert "salah cetak di daftar harga" in result.message
    assert "cannot be promoted with supersede" in result.message
    assert "call supersede" not in result.message


def test_a_withdrawn_global_statement_is_also_named(ctx: Context) -> None:
    wrong = rem(ctx, WRONG, tier="global")
    facts.retract(ctx, wrong, "salah cetak")

    result = facts.remember(ctx, WRONG, keywords=["ongkir"])

    assert result.fact_id is not None
    assert "withdrawn in the global tier" in result.message


def test_an_ordinary_agent_remember_has_no_withdrawn_note(ctx: Context) -> None:
    result = facts.remember(ctx, WRONG, keywords=["ongkir"])
    assert "withdrawn" not in result.message
