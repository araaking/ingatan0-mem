"""`ingatan recall QUERY [--explain]`: diagnostic search visibility at the terminal."""

from __future__ import annotations

import json
from collections.abc import Callable

from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]


def _fact(ctx: Context) -> str:
    result = facts.remember(
        ctx, "Harga kopi susu Rp 9.000 per botol.", keywords=["harga"], entities=["kopi susu"]
    )
    assert result.fact_id is not None
    return result.fact_id


def test_recall_command_shows_facts(invoke: Invoke, cli_ctx: Context) -> None:
    _fact(cli_ctx)
    result = invoke("recall", "kopi", "--limit", "2")
    assert result.exit_code == 0, result.output
    assert "Harga kopi susu Rp 9.000" in result.output


def test_recall_command_explain_shows_score_breakdown(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = _fact(cli_ctx)
    result = invoke("recall", "kopi", "--explain")
    assert result.exit_code == 0, result.output
    assert fact_id in result.output
    assert "final=0." in result.output or "final=" in result.output
    assert "coverage" in result.output


def test_recall_command_json_is_valid_and_deterministic(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = _fact(cli_ctx)
    first = invoke("recall", "kopi", "--explain", "--json")
    assert first.exit_code == 0, first.output
    data = json.loads(first.stdout)
    assert data["hits"][0]["id"] == fact_id
    assert "signals" in data["hits"][0]
    assert "coverage_bonus" in data["hits"][0]
    second = invoke("recall", "kopi", "--explain", "--json")
    assert second.stdout == first.stdout
