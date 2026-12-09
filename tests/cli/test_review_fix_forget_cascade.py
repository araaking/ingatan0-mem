"""`forget --cascade` survives a "database busy" note on the primary fact or a dependent."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.errors import IngatanError
from ingatan.scope import Context

Invoke = Callable[..., Result]


def _gone(ctx: Context, fact_id: str) -> bool:
    return ctx.business.execute("SELECT 1 FROM facts WHERE id = ?", (fact_id,)).fetchone() is None


@pytest.mark.parametrize("busy_on", ["primary", "dependent"])
def test_cascade_continues_after_a_busy_note(
    cli_ctx: Context, invoke: Invoke, monkeypatch: pytest.MonkeyPatch, busy_on: str
) -> None:
    base = facts.remember(cli_ctx, "Harga kopi susu Rp 18.000", tier="business")
    assert base.fact_id is not None
    dep_a = facts.remember(
        cli_ctx, "Menu andalan toko-a kopi susu", tier="business", derived_from=[base.fact_id]
    )
    dep_b = facts.remember(
        cli_ctx, "Promo toko-a gelas kedua diskon", tier="business", derived_from=[base.fact_id]
    )
    assert dep_a.fact_id is not None and dep_b.fact_id is not None
    real = facts.forget
    noisy = base.fact_id if busy_on == "primary" else dep_a.fact_id

    def forget_then_busy(ctx: Context, fact_id: str, **kwargs: Any) -> Any:
        result = real(ctx, fact_id, **kwargs)
        if fact_id == noisy:
            raise IngatanError("The fact was deleted, but the database was busy.")
        return result

    monkeypatch.setattr(facts, "forget", forget_then_busy)

    result = invoke("forget", base.fact_id, "--cascade", "--yes")

    assert result.exit_code == 1
    assert "database was busy" in result.stderr
    assert "Forgotten" in result.stdout
    for fid in (base.fact_id, dep_a.fact_id, dep_b.fact_id):
        assert _gone(cli_ctx, fid)
