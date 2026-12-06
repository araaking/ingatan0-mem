"""F3: approving a proposal never pins past `[brief] max_pinned`."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from ingatan import facts, proposals
from ingatan.cli.commands import app as cli_app
from ingatan.scope import Scope, open_context


def test_approve_saves_unpinned_when_tier_is_at_cap(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, max_pinned=1, require_approval=True)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Aturan satu berlaku.", tier="business", pinned=True)
        facts.remember(ctx, "Aturan dua berlaku.", tier="business", pinned=True)
        first, second = sorted(proposals.pending(ctx), key=lambda p: str(p.payload["text"]))

        id_one = proposals.approve(ctx, first.id)
        assert proposals.pin_capped(ctx, id_one) is None
        id_two = proposals.approve(ctx, second.id)

        pinned = {
            r["id"]: r["pinned"]
            for r in ctx.business.execute("SELECT id, pinned FROM facts").fetchall()
        }
        assert pinned == {id_one: 1, id_two: 0}
        note = proposals.pin_capped(ctx, id_two)
        assert note is not None
        assert "Saved unpinned" in note


def test_pin_cap_note_keeps_no_fact_text_in_the_log_after_forget(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, max_pinned=1, require_approval=True)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Kode rahasia gudang zebra.", tier="business", pinned=True)
        facts.remember(ctx, "Aturan dua berlaku.", tier="business", pinned=True)
        first, second = sorted(
            proposals.pending(ctx), key=lambda p: str(p.payload["text"]), reverse=True
        )
        id_one = proposals.approve(ctx, first.id)
        id_two = proposals.approve(ctx, second.id)
        assert proposals.pin_capped(ctx, id_two)

        facts.forget(ctx, id_one, by_user=True)
        rows = ctx.business.execute("SELECT change FROM log").fetchall()
        assert rows
        leaks = [r["change"] for r in rows if "zebra" in str(r["change"])]
        assert not leaks, leaks


def test_cli_approve_says_when_the_fact_was_saved_unpinned(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[brief]\nmax_pinned = 1\n", encoding="utf-8")
    scope = Scope("tokoku", "claude-a", ingatan_home, max_pinned=1, require_approval=True)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Aturan satu berlaku.", tier="business", pinned=True)
        facts.remember(ctx, "Aturan dua berlaku.", tier="business", pinned=True)
    res = CliRunner().invoke(
        cli_app,
        ["proposals", "approve", "--all", "--business", "tokoku", "--agent", "claude-a"],
    )
    assert res.exit_code == 0, res.output
    assert res.output.count("Saved unpinned") == 1
    assert "already has 1 pinned fact(s) (limit 1)" in res.output
