"""A pass that fails (`--llm`) counts against its groups, so a stuck group is released."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ingatan import facts, timeutil
from ingatan.errors import IngatanError
from ingatan.extract import llm
from ingatan.extract.consolidate import consolidate_with_llm
from ingatan.facts.consolidate import MAX_ABANDONED_HOLDS, abandon_pass, start_pass
from ingatan.scope import ConsolidateConfig, Scope, open_context

T0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)


def _group(ctx: Any, entity: str, n: int, tag: str) -> list[str]:
    ids: list[str] = []
    for i in range(n):
        r = facts.remember(
            ctx,
            f"Catatan {tag} pelanggan {entity} nomor {i} tentang pesanan kopi.",
            keywords=[tag, f"k{i}"],
            entities=[entity],
            tier="business",
            check_conflicts=False,
        )
        assert r.fact_id
        ids.append(r.fact_id)
    return ids


def test_failed_llm_runs_release_a_stuck_group_after_the_limit(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeutil.set_now(T0)

    def chat(*_a: Any, **_k: Any) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(llm, "ensure_configured", lambda _cfg: None)
    monkeypatch.setattr(llm, "model_label", lambda _cfg: "fake-model")
    monkeypatch.setattr(llm, "chat", chat)
    scope = Scope(
        "tokoku",
        "claude-a",
        ingatan_home,
        consolidate=ConsolidateConfig(enabled=True, min_new_facts=1, min_hours=0),
    )
    with open_context(scope) as ctx:
        _group(ctx, "Sari", 4, "sari")
        small = _group(ctx, "Dini", 3, "dini")
        for run in range(MAX_ABANDONED_HOLDS):
            with pytest.raises(IngatanError, match="abandoned"):
                consolidate_with_llm(ctx, token_budget=190)
            if run < MAX_ABANDONED_HOLDS - 1:
                assert ctx.business.execute("SELECT max(cursor_seq) FROM passes").fetchone()[0] == 0
        # The third failure released the group: the cursor moved and the carried one comes next.
        nxt = start_pass(ctx)
        assert nxt.cursor_seq > 0
        assert [g.label for g in nxt.groups] == ["Dini"]
        assert set(nxt.groups[0].fact_ids) == set(small)


def test_abandon_pass_ignores_a_pass_that_is_not_open(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        work = start_pass(ctx)
        abandon_pass(ctx, work.pass_id)
        abandon_pass(ctx, work.pass_id)  # already abandoned: nothing changes, nothing raised
        rows = ctx.business.execute("SELECT status FROM passes").fetchall()
        assert [r["status"] for r in rows] == ["abandoned"]
