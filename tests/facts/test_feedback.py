"""Tests for F12: helpful/misleading feedback ratings, decay, two-session rule, undo, forget."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ingatan import audit, facts, search, timeutil
from ingatan.mcp.server import build_server
from ingatan.scope import Context, Scope, open_context
from ingatan.search.feedback import FEEDBACK_CLAMP, feedback_for_fact


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def test_feedback_decay_clamp_and_two_session_rule(ctx: Context) -> None:
    t0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    r1 = facts.remember(
        ctx,
        "Aturan pengemasan kopi cabang utara memakai kotak lapis ganda.",
        keywords=["aturan", "pengemasan", "kopi", "kotak"],
        tier="business",
        kind="stable",
    )
    r2 = facts.remember(
        ctx,
        "Aturan pengemasan kopi cabang selatan memakai kotak lapis tunggal.",
        keywords=["aturan", "pengemasan", "kopi", "kotak"],
        tier="business",
        kind="stable",
    )
    assert r1.fact_id and r2.fact_id

    # One agent rating r1 helpful 10 times in one session -> clamped to +3, but ONLY 1 session!
    for _ in range(10):
        facts.rate(ctx, r1.fact_id, "helpful", reason="jelas", session="sess-1")
    summary = feedback_for_fact(ctx, r1.fact_id)
    assert summary.score == FEEDBACK_CLAMP
    assert summary.positive_sessions == 1

    # Ranking does NOT boost r1 yet because positive_sessions < 2.
    res_one_sess = search.recall(ctx, "aturan pengemasan kopi kotak", explain=True)
    assert res_one_sess.explanations[r1.fact_id].feedback_factor == 1.0

    # A second distinct session rates r1 helpful -> now positive boost applies!
    facts.rate(ctx, r1.fact_id, "helpful", reason="membantu lagi", session="sess-2")
    res_two_sess = search.recall(ctx, "aturan pengemasan kopi kotak", explain=True)
    assert res_two_sess.explanations[r1.fact_id].feedback_factor > 1.0
    assert res_two_sess.facts[0].id == r1.fact_id

    # Decay: after 30 days, each rating halves -> a single fresh +1 after 30 days is 0.5.
    r3 = facts.remember(
        ctx, "Tarif kurir malam Rp 25.000.", keywords=["tarif", "kurir"], tier="business"
    )
    assert r3.fact_id
    facts.rate(ctx, r3.fact_id, "helpful", session="s1")
    assert abs(feedback_for_fact(ctx, r3.fact_id).score - 1.0) < 1e-6
    timeutil.set_now(t0 + timedelta(days=30))
    assert abs(feedback_for_fact(ctx, r3.fact_id).score - 0.5) < 1e-6


def test_misleading_ratings_mark_check_first_appear_in_review_and_undo_reverses(
    ctx: Context,
) -> None:
    r = facts.remember(
        ctx,
        "Jam operasional gudang buka 24 jam.",
        keywords=["jam", "operasional", "gudang"],
        tier="business",
        kind="stable",
    )
    assert r.fact_id
    facts.rate(ctx, r.fact_id, "misleading", reason="ternyata tutup jam 17", session="s1")
    # -1 is not yet check first.
    assert search.recall(ctx, "jam operasional gudang").facts[0].status == "valid"

    facts.rate(ctx, r.fact_id, "misleading", reason="masih keliru", session="s2")
    # At -2: reads 'check first' and appears in overdue_facts (`ingatan review`), still open.
    hits = search.recall(ctx, "jam operasional gudang").facts
    assert len(hits) == 1
    assert "check first" in hits[0].status
    overdue_ids = {f.id for f in facts.overdue_facts(ctx)}
    assert r.fact_id in overdue_ids

    # Undo the second rating -> score goes back to -1 -> status returns to 'valid'.
    rate_logs = [e for e in audit.entries(ctx) if e.op == "rate"]
    audit.undo(ctx, rate_logs[-1].id)
    assert search.recall(ctx, "jam operasional gudang").facts[0].status == "valid"


def test_forget_removes_feedback_rows_and_global_single_agent_cannot_promote(
    ingatan_home: Path,
) -> None:
    scope = Scope("tokoku", "agent-1", ingatan_home)
    with open_context(scope) as ctx:
        r = facts.remember(
            ctx, "Selalu pakai format tanggal ISO.", keywords=["tanggal", "iso"], tier="global"
        )
        assert r.fact_id
        for _ in range(5):
            facts.rate(ctx, r.fact_id, "helpful")  # no session -> collapses to 1 per agent
        s = feedback_for_fact(ctx, r.fact_id)
        assert s.positive_sessions == 1
        assert (
            search.recall(ctx, "format tanggal iso", explain=True)
            .explanations[r.fact_id]
            .feedback_factor
            == 1.0
        )

        facts.forget(ctx, r.fact_id, by_user=True)
        left = ctx.glob.execute(
            "SELECT count(*) FROM fact_feedback WHERE fact_id = ?", (r.fact_id,)
        ).fetchone()[0]
        assert left == 0


def test_mcp_rate_tool_registered_only_when_feedback_enabled(ingatan_home: Path) -> None:
    async def list_names(enabled: bool) -> set[str]:
        scope = Scope("tokoku", "claude-a", ingatan_home, feedback_enabled=enabled)
        with open_context(scope) as ctx:
            server = build_server(ctx)
            # Inspect registered tools via MCP client-server memory stream or FastMCP helper
            tools = await server.list_tools()
            return {t.name for t in tools}

    default_names = _run(list_names(False))
    enabled_names = _run(list_names(True))
    assert "rate" not in default_names
    assert "rate" in enabled_names
