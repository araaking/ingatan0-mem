"""`ingatan review`, answer "update": the new fact keeps what the old one carried."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]


def test_the_replacement_keeps_entities_pin_and_review_interval(
    cli_ctx: Context, invoke: Invoke, frozen_clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = facts.remember(
        cli_ctx,
        "Harga kopi susu Rp 18.000",
        tier="business",
        kind="volatile",
        entities=["kopi susu"],
        pinned=True,
        review_interval_days=14,
    )
    assert old.fact_id is not None
    frozen_clock.advance(days=20)
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)

    result = invoke("review", input="u\nHarga kopi susu Rp 20.000\n")

    assert result.exit_code == 0, result.output
    row = cli_ctx.business.execute(
        "SELECT entities, pinned, review_interval_days FROM facts WHERE text = ?",
        ("Harga kopi susu Rp 20.000",),
    ).fetchone()
    assert row is not None
    assert row["entities"] == '["kopi susu"]'
    assert row["pinned"] == 1
    assert row["review_interval_days"] == 14
