"""An empty MCP recall is logged as a miss even when a token budget defers touching."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    from ingatan.mcp.server import _exec_recall
except ImportError as exc:  # pragma: no cover
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import search
from ingatan.scope import Scope, open_context


def _misses(ctx: object) -> int:
    conn = ctx.business  # type: ignore[attr-defined]
    return int(conn.execute("SELECT count(*) FROM recall_misses").fetchone()[0])


@pytest.mark.parametrize("budget", [500, None])
def test_empty_mcp_recall_is_recorded_with_a_token_budget(
    ingatan_home: Path, budget: int | None
) -> None:
    scope = Scope(
        "tokoku", "claude-a", ingatan_home, record_misses=True, recall_token_budget=budget
    )
    with open_context(scope) as ctx:
        _exec_recall(ctx, "resep rahasia martabak", max_tokens=budget)
        assert _misses(ctx) == 1
        # The skip_served path defers touching too.
        _exec_recall(ctx, "harga mesin espresso baru", skip_served=True)
        assert _misses(ctx) == 2


def test_read_only_scope_records_no_miss(ingatan_home: Path) -> None:
    with open_context(Scope("tokoku", "claude-a", ingatan_home)):
        pass
    scope = Scope(
        "tokoku",
        "claude-a",
        ingatan_home,
        record_misses=True,
        read_only=True,
        recall_token_budget=500,
    )
    with open_context(scope) as ctx:
        _exec_recall(ctx, "resep rahasia martabak", max_tokens=500)
        assert _misses(ctx) == 0


def test_diagnostic_recall_still_records_nothing_by_default(ingatan_home: Path) -> None:
    with open_context(Scope("tokoku", "claude-a", ingatan_home, record_misses=True)) as ctx:
        search.recall(ctx, "kue lapis legit", touch=False)
        assert _misses(ctx) == 0
        search.recall(ctx, "kue lapis legit", touch=False, record_miss=True)
        assert _misses(ctx) == 1
