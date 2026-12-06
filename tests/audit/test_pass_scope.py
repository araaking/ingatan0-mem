"""Pass ids are local to a business: `log --pass` and `undo --pass` never cross businesses (A5),
and `undo --pass` can be resumed (A6)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ingatan import audit, facts, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.errors import ValidationError
from ingatan.facts.consolidate import finish_pass, start_pass
from ingatan.scope import Context, Scope, open_context


def _global_fact(ctx: Context, text: str, **kw: Any) -> str:
    res = facts.remember(ctx, text, keywords=["kebijakan"], tier="global", **kw)
    assert res.fact_id
    return res.fact_id


def _open_state(ctx: Context, fact_id: str) -> bool:
    row = ctx.glob.execute("SELECT valid_to FROM facts WHERE id = ?", (fact_id,)).fetchone()
    return row is not None and row["valid_to"] is None


def _pass_with_global_supersede(ctx: Context, label: str) -> tuple[int, str, str]:
    source = _global_fact(ctx, f"Sumber kebijakan {label}.")
    work = start_pass(ctx)
    old = _global_fact(ctx, f"Kebijakan {label} versi lama.", derived_from=[source])
    new = _global_fact(ctx, f"Kebijakan {label} versi baru.", derived_from=[source])
    facts.supersede(ctx, old, new)
    return work.pass_id, old, new


def test_pass_log_and_undo_stay_inside_their_business(ingatan_home: Path) -> None:
    timeutil.set_now(datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc))
    with (
        open_context(Scope("toko-a", "claude-a", ingatan_home)) as a,
        open_context(Scope("toko-b", "claude-a", ingatan_home)) as b,
    ):
        pid_a, old_a, new_a = _pass_with_global_supersede(a, "alfa")
        pid_b, old_b, new_b = _pass_with_global_supersede(b, "beta")
        assert pid_a == pid_b == 1

        for ctx, business, mine in ((a, "toko-a", {old_a, new_a}), (b, "toko-b", {old_b, new_b})):
            found = audit.entries(ctx, pass_id=1)
            assert {e.fact_id for e in found} == mine
            assert {e.op for e in found} == {"create", "supersede"}
            assert all(e.change and e.change["pass_business"] == business for e in found)

        finish_pass(a, pid_a)
        undone = audit.undo_pass(a, 1).undone
        assert len(undone) == 3
        # toko-b's global facts are untouched: still the same open/closed state as before.
        assert _open_state(b, new_b) and not _open_state(b, old_b)
        assert len(audit.entries(b, pass_id=1)) == 3
        # toko-a's three entries (two creates and the supersede) were all reversed.
        assert not _open_state(a, old_a) and not _open_state(a, new_a)
        ops = sorted(
            e.change["after"]["undone_op"] for e in audit.entries(a) if e.op == "undo" and e.change
        )
        assert ops == ["create", "create", "supersede"]


# ---- A6 ------------------------------------------------------------------------------------


def test_undo_pass_stops_with_a_report_and_can_be_resumed(ingatan_home: Path) -> None:
    timeutil.set_now(datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc))
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        src = facts.remember(ctx, "Fakta sumber.", keywords=["sumber"], tier="business")
        assert src.fact_id
        work = start_pass(ctx)
        f1 = facts.remember(
            ctx,
            "Ringkasan satu.",
            keywords=["ringkas"],
            tier="business",
            derived_from=[src.fact_id],
        )
        f2 = facts.remember(
            ctx, "Ringkasan dua.", keywords=["ringkas"], tier="business", derived_from=[src.fact_id]
        )
        assert f1.fact_id and f2.fact_id
        finish_pass(ctx, work.pass_id)
        # A later change to f1 (outside the pass) blocks undoing f1's create.
        facts.confirm(ctx, f1.fact_id, "masih benar")
        later = audit.entries(ctx, fact_id=f1.fact_id)[-1]
        assert later.op == "confirm"

        with pytest.raises(ValidationError) as err:
            audit.undo_pass(ctx, work.pass_id)
        message = str(err.value)
        assert "Undid 1 entry" in message and "undo --pass" in message
        row = ctx.business.execute("SELECT valid_to FROM facts WHERE id = ?", (f2.fact_id,))
        assert row.fetchone()["valid_to"] is not None  # f2 was undone before the stop

        # Resume: undo the blocker, run again; f2 is skipped, only f1 is undone now.
        audit.undo(ctx, later.id)
        resumed = audit.undo_pass(ctx, work.pass_id).undone
        assert len(resumed) == 1
        # Nothing left: a third run does nothing and does not fail.
        assert audit.undo_pass(ctx, work.pass_id).undone == []


def _cli_undo(pass_id: int) -> Any:
    return CliRunner().invoke(
        cli_app, ["undo", "--pass", str(pass_id), "--business", "tokoku", "--agent", "claude-a"]
    )


def test_undo_pass_skips_proposals_and_reports_them(ingatan_home: Path) -> None:
    timeutil.set_now(datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc))
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        old = facts.remember(ctx, "Catatan lama.", keywords=["catatan"], tier="agent")
        assert old.fact_id
        work = start_pass(ctx)
        new = facts.remember(
            ctx, "Catatan baru.", keywords=["catatan"], tier="agent", derived_from=[old.fact_id]
        )
        assert new.fact_id
        facts.supersede(ctx, old.fact_id, new.fact_id)
        prop = facts.remember(
            ctx,
            "Ringkasan usulan.",
            keywords=["ringkas"],
            tier="business",
            derived_from=[old.fact_id],
            as_proposal=True,
        )
        assert prop.proposal_id
        finish_pass(ctx, work.pass_id)
        pid = work.pass_id
    res = _cli_undo(pid)
    assert res.exit_code == 0, res.output
    assert "Undid consolidation pass" in res.output
    assert "1 entries of this pass cannot be undone (propose x1)" in res.output
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        row = ctx.business.execute(
            "SELECT valid_to FROM facts WHERE id = ?", (old.fact_id,)
        ).fetchone()
        assert row is not None
        ops = sorted(
            e.change["after"]["undone_op"]
            for e in audit.entries(ctx)
            if e.op == "undo" and e.change
        )
        assert ops == ["create", "supersede"]


def test_undo_pass_with_only_proposals_undoes_nothing(ingatan_home: Path) -> None:
    timeutil.set_now(datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc))
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        src = facts.remember(ctx, "Fakta sumber.", keywords=["sumber"], tier="business")
        assert src.fact_id
        work = start_pass(ctx)
        facts.remember(
            ctx,
            "Ringkasan usulan.",
            keywords=["ringkas"],
            tier="business",
            derived_from=[src.fact_id],
            as_proposal=True,
        )
        finish_pass(ctx, work.pass_id)
        pid = work.pass_id
    res = _cli_undo(pid)
    assert res.exit_code == 0, res.output
    assert "Nothing to undo" in res.output
    assert "cannot be undone (propose x1)" in res.output
