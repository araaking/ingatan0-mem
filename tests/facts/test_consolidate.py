"""Tests for F13: consolidation pass ('dreaming'), due rule, cursor, undo, and isolation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ingatan import audit, brief, episodes, facts, search, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.errors import ValidationError
from ingatan.facts.consolidate import finish_pass, is_due, start_pass
from ingatan.mcp.server import build_server
from ingatan.scope import ConsolidateConfig, Scope, open_context


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def test_due_rule_with_frozen_clock_and_brief_notice(ingatan_home: Path) -> None:
    t0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    scope = Scope(
        "tokoku",
        "claude-a",
        ingatan_home,
        consolidate=ConsolidateConfig(enabled=True, min_new_facts=3, min_hours=24),
    )
    with open_context(scope) as ctx:
        for i in range(3):
            facts.remember(
                ctx,
                f"Pelanggan Budi memesan paket kopi nomor {i} hari ini.",
                keywords=["pesanan", "kopi", f"n{i}"],
                entities=["Budi"],
                tier="business",
                check_conflicts=False,
            )
        # Enough facts (3), but 0 hours elapsed (< 24h) -> not due yet.
        assert not is_due(ctx)
        assert "Housekeeping is due" not in brief.build(ctx)

        # Advance 25 hours -> due!
        timeutil.set_now(t0 + timedelta(hours=25))
        status = is_due(ctx)
        assert status.due is True
        assert status.groups == 1
        btext = brief.build(ctx)
        assert "Housekeeping is due:" in btext
        assert "consolidate()" in btext


def test_work_list_items_derived_from_enforcement_and_undo_pass(ingatan_home: Path) -> None:
    t0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    scope = Scope(
        "tokoku",
        "claude-a",
        ingatan_home,
        consolidate=ConsolidateConfig(enabled=True, min_new_facts=1, min_hours=0),
    )
    with open_context(scope) as ctx:
        # 1. Conflict pair
        c1 = facts.remember(
            ctx,
            "Ongkir Bandung Rp 15.000 per kg.",
            keywords=["ongkir", "bandung"],
            entities=["Bandung"],
            tier="business",
        )
        c2 = facts.remember(
            ctx,
            "Ongkir Bandung Rp 18.000 per kg.",
            keywords=["ongkir", "bandung"],
            entities=["Bandung"],
            tier="business",
        )
        # 2. Overdue fact
        facts.remember(
            ctx,
            "Stok robusta tersisa 10 kg.",
            keywords=["stok", "robusta"],
            tier="business",
            kind="volatile",
            review_after="2026-10-20",
        )
        # 3. Same-slot multi-open
        facts.remember(
            ctx, "Tarif kurir A Rp 10.000.", keywords=["tarif"], tier="business", slot="kurir:a"
        )
        facts.remember(
            ctx, "Tarif kurir A Rp 12.000.", keywords=["tarif"], tier="business", slot="kurir:a"
        )
        # 4. Undigested correction episode
        episodes.record(ctx, "Bukan begitu, jam tutup jam 20.00.", "Baik, dicatat.")
        # 5. Entity group of >= 3 facts
        g_ids: list[str] = []
        for i in range(3):
            r = facts.remember(
                ctx,
                f"Catatan pelanggan Sari ke-{i}: pesan arabika.",
                keywords=["catatan", "sari", f"k{i}"],
                entities=["Sari"],
                tier="business",
                check_conflicts=False,
            )
            assert r.fact_id
            g_ids.append(r.fact_id)

        work = start_pass(ctx, token_budget=2000)
        assert work.conflicts
        assert work.check_first
        assert work.twins
        assert work.corrections
        assert work.groups

        # Inside an open pass, saving a fact WITHOUT derived_from is refused.
        with pytest.raises(ValidationError, match="derived_from"):
            facts.remember(ctx, "Ringkasan tanpa sumber.", keywords=["ringkasan"], tier="business")

        # Saving WITH derived_from succeeds and carries pass_id in the audit log.
        summary = facts.remember(
            ctx,
            "Ringkasan pelanggan Sari: rutin memesan arabika.",
            keywords=["ringkasan", "sari", "arabika"],
            entities=["Sari"],
            tier="business",
            derived_from=g_ids,
        )
        assert summary.fact_id is not None
        assert c1.fact_id and c2.fact_id
        facts.supersede(ctx, c1.fact_id, c2.fact_id)

        finish_pass(ctx, work.pass_id)

        # Outside the pass, saving without derived_from works again.
        normal = facts.remember(
            ctx, "Catatan biasa di luar pass.", keywords=["catatan"], tier="business"
        )
        assert normal.fact_id is not None

        # `audit.entries(..., pass_id=...)` lists pass actions; `undo_pass` reverses them cleanly.
        pass_entries = audit.entries(ctx, pass_id=work.pass_id)
        assert len(pass_entries) >= 2
        undone = audit.undo_pass(ctx, work.pass_id).undone
        assert len(undone) == len(pass_entries)
        # Summary is now closed and c1 is reopened!
        recalled_sum = search.recall(ctx, "ringkasan pelanggan sari")
        assert summary.fact_id not in {h.id for h in recalled_sum.facts}
        recalled_c = search.recall(ctx, "ongkir bandung")
        assert {h.id for h in recalled_c.facts} >= {c1.fact_id, c2.fact_id}


def test_cursor_advances_after_done_and_after_three_abandoned_passes(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        for i in range(3):
            facts.remember(
                ctx,
                f"Riwayat pengiriman pelanggan Dini nomor {i}.",
                keywords=["riwayat", "dini", f"d{i}"],
                entities=["Dini"],
                tier="business",
                check_conflicts=False,
            )

        # Pass 1, 2, 3 opened and abandoned (never finished): same group listed each time.
        w1 = start_pass(ctx)
        assert len(w1.groups) == 1
        w2 = start_pass(ctx)
        assert len(w2.groups) == 1
        w3 = start_pass(ctx)
        assert len(w3.groups) == 1
        # Starting pass 4 abandons pass 3 -> 3 abandoned passes -> cursor advances!
        w4 = start_pass(ctx)
        assert len(w4.groups) == 0
        finish_pass(ctx, w4.pass_id)


def test_budget_limits_work_list_and_agents_are_strictly_isolated(ingatan_home: Path) -> None:
    ctx_a = open_context(Scope("tokoku", "agent-a", ingatan_home))
    ctx_b = open_context(Scope("tokoku", "agent-b", ingatan_home))
    try:
        # Agent A creates private facts and private correction episode.
        for i in range(3):
            facts.remember(
                ctx_a,
                f"Rahasia pribadi A nomor {i} untuk proyek rahasia.",
                keywords=["rahasia", f"p{i}"],
                entities=["RahasiaA"],
                tier="agent",
                check_conflicts=False,
            )
        episodes.record(ctx_a, "Bukan begitu, sandi pintu privat A adalah 99.", "Baik.")

        # Agent B's consolidation pass sees ZERO of Agent A's private facts or episodes.
        wb = start_pass(ctx_b)
        assert "Rahasia" not in wb.text
        assert "99" not in wb.text
        assert wb.groups == ()
        assert wb.corrections == ()
        finish_pass(ctx_b, wb.pass_id)

        # Tight token budget truncates large work list cleanly.
        wa_small = start_pass(ctx_a, token_budget=100)
        assert len(wa_small.text) <= 600
        finish_pass(ctx_a, wa_small.pass_id)
    finally:
        ctx_a.close()
        ctx_b.close()


def test_mcp_consolidate_tools_opt_in_and_cli_log_undo_pass(ingatan_home: Path) -> None:
    async def list_names(enabled: bool) -> set[str]:
        scope = Scope(
            "tokoku", "claude-a", ingatan_home, consolidate=ConsolidateConfig(enabled=enabled)
        )
        with open_context(scope) as ctx:
            tools = await build_server(ctx).list_tools()
            return {t.name for t in tools}

    assert "consolidate" not in _run(list_names(False))
    assert "consolidate_done" not in _run(list_names(False))
    assert {"consolidate", "consolidate_done"} <= _run(list_names(True))

    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        r1 = facts.remember(ctx, "Fakta sumber 1.", keywords=["sumber"], tier="business")
        assert r1.fact_id
        w = start_pass(ctx)
        facts.remember(
            ctx,
            "Ringkasan sumber.",
            keywords=["ringkasan"],
            tier="business",
            derived_from=[r1.fact_id],
        )
        finish_pass(ctx, w.pass_id)
        pid = w.pass_id

    runner = CliRunner()
    log_res = runner.invoke(
        cli_app, ["log", "--pass", str(pid), "--business", "tokoku", "--agent", "claude-a"]
    )
    assert log_res.exit_code == 0, log_res.output
    assert "create" in log_res.output

    undo_res = runner.invoke(
        cli_app, ["undo", "--pass", str(pid), "--business", "tokoku", "--agent", "claude-a"]
    )
    assert undo_res.exit_code == 0, undo_res.output
    assert f"Undid consolidation pass #{pid}" in undo_res.output
