"""`ingatan move`: nothing is forgotten unless the destination really saved the fact."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]

TEXT = "Minimal order grosir adalah 12 lusin per transaksi"


@pytest.fixture(autouse=True)
def _agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")


def _open_facts(ctx: Context) -> list[str]:
    return [str(r["text"]) for r in ctx.business.execute("SELECT text FROM facts")]


def test_move_stops_before_forget_when_the_destination_holds_a_tombstone(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    src = make_ctx(business="toko-a")
    dst = make_ctx(business="toko-b")
    old = facts.remember(dst, TEXT, tier="business")
    assert old.fact_id is not None
    facts.retract(dst, old.fact_id, "salah catat", by_user=True)
    saved = facts.remember(src, TEXT, tier="business")
    assert saved.fact_id is not None

    result = invoke("move", saved.fact_id, "-b", "toko-a", "--to", "toko-b", "--yes")

    assert result.exit_code == 1, result.output
    assert "Moved" not in result.output
    assert "None" not in result.output
    assert "withdrawn" in result.stderr  # the destination's own message
    assert "nothing was moved" in result.stderr.lower()
    assert "None" not in result.stderr
    # The source is untouched: still the same open fact, text intact.
    row = src.business.execute(
        "SELECT text, retracted_at FROM facts WHERE id = ?", (saved.fact_id,)
    ).fetchone()
    assert row is not None and row["text"] == TEXT and row["retracted_at"] is None


def test_move_refuses_a_destination_business_without_a_database(
    invoke: Invoke, make_ctx: MakeContext, ingatan_home: Path
) -> None:
    src = make_ctx(business="toko-a")
    saved = facts.remember(src, TEXT, tier="business")
    assert saved.fact_id is not None

    result = invoke("move", saved.fact_id, "-b", "toko-a", "--to", "toko-bb", "--yes")

    assert result.exit_code == 1
    assert "toko-bb" in result.stderr and str(ingatan_home) in result.stderr
    assert "ingatan init --business toko-bb" in result.stderr
    assert not (ingatan_home / "toko-bb.db").exists()
    assert _open_facts(src) == [TEXT]


def test_move_to_an_existing_business_still_works(invoke: Invoke, make_ctx: MakeContext) -> None:
    src = make_ctx(business="toko-a")
    dst = make_ctx(business="toko-b")
    saved = facts.remember(src, TEXT, tier="business")
    assert saved.fact_id is not None

    result = invoke("move", saved.fact_id, "-b", "toko-a", "--to", "toko-b", "--yes")

    assert result.exit_code == 0, result.output
    assert _open_facts(dst) == [TEXT]
    assert _open_facts(src) == []


def test_move_confirmation_says_the_source_fact_is_forgotten_for_good(
    invoke: Invoke, make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_ctx(business="toko-a")
    make_ctx(business="toko-b")
    saved = facts.remember(src, TEXT, tier="business")
    assert saved.fact_id is not None
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)

    result = invoke("move", saved.fact_id, "-b", "toko-a", "--to", "toko-b", input="n\n")

    assert result.exit_code == 1
    assert "for good" in result.output
    assert _open_facts(src) == [TEXT]
