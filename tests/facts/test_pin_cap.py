"""F3: per-tier cap on pinned facts (`[brief] max_pinned`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingatan import audit, brief, facts
from ingatan.cli import doctor as doctor_checks
from ingatan.errors import ValidationError
from ingatan.scope import Scope, open_context


def test_pin_cap_enforced_per_tier_and_per_agent(ingatan_home: Path) -> None:
    scope_a = Scope("tokoku", "agent-a", ingatan_home, max_pinned=2)
    scope_b = Scope("tokoku", "agent-b", ingatan_home, max_pinned=2)
    with open_context(scope_a) as ctx_a, open_context(scope_b) as ctx_b:
        f1 = facts.remember(ctx_a, "Aturan satu", tier="business", pinned=True).fact_id
        f2 = facts.remember(ctx_a, "Aturan dua", tier="business", pinned=True).fact_id
        assert f1 and f2

        # Third pinned fact in business tier via remember is saved UNPINNED and names real ids.
        r3 = facts.remember(ctx_a, "Aturan tiga", tier="business", pinned=True)
        assert r3.fact_id is not None
        assert "Saved unpinned" in r3.message
        assert "Ask the user to unpin" in r3.message
        assert f1 in r3.message or f2 in r3.message
        row3 = ctx_a.business.execute(
            "SELECT pinned FROM facts WHERE id = ?", (r3.fact_id,)
        ).fetchone()
        assert row3["pinned"] == 0

        # Direct set_pinned beyond cap raises ValidationError listing real ids.
        with pytest.raises(ValidationError) as exc_info:
            facts.set_pinned(ctx_a, r3.fact_id, True)
        assert f1 in exc_info.value.message
        assert "ingatan unpin" in exc_info.value.message

        # Agent tier has its own independent cap per agent.
        a1 = facts.remember(ctx_a, "Catatan A1", tier="agent", pinned=True).fact_id
        a2 = facts.remember(ctx_a, "Catatan A2", tier="agent", pinned=True).fact_id
        assert a1 and a2
        b1 = facts.remember(ctx_b, "Catatan B1", tier="agent", pinned=True)
        assert b1.fact_id is not None
        assert "Saved unpinned" not in b1.message

        # Global tier also has its own independent cap.
        g1 = facts.remember(ctx_a, "Pref global 1", tier="global", pinned=True)
        assert g1.fact_id is not None and "Saved unpinned" not in g1.message

        # Undoing a pin frees a slot.
        f_extra = facts.remember(ctx_a, "Aturan empat", tier="business", pinned=False).fact_id
        assert f_extra is not None
        facts.set_pinned(ctx_a, f2, False)
        facts.set_pinned(ctx_a, f_extra, True)
        # Undo the pin of f_extra -> frees a slot again.
        pin_entries = [
            e for e in audit.entries(ctx_a, limit=20) if e.op == "pin" and e.fact_id == f_extra
        ]
        assert pin_entries
        audit.undo(ctx_a, pin_entries[0].id)
        facts.set_pinned(ctx_a, r3.fact_id, True)
        row3_after = ctx_a.business.execute(
            "SELECT pinned FROM facts WHERE id = ?", (r3.fact_id,)
        ).fetchone()
        assert row3_after["pinned"] == 1


def test_store_already_over_cap_limits_brief_and_reports_in_doctor_deep(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wide = Scope("tokoku", "claude-code", ingatan_home, max_pinned=10)
    ids: list[str] = []
    with open_context(wide) as ctx:
        for i in range(5):
            r = facts.remember(ctx, f"Fakta penting nomor {i}", tier="business", pinned=True)
            assert r.fact_id is not None
            ids.append(r.fact_id)

    # Lower cap to 2: existing pins stay in DB, brief shows top 2, doctor --deep reports it.
    tight = Scope("tokoku", "claude-code", ingatan_home, max_pinned=2)
    with open_context(tight) as ctx:
        text = brief.build(ctx, offer_episodes=False)
        shown = [fid for fid in ids if fid in text]
        assert len(shown) == 2
        assert "more fact(s) are not shown" in text
        report = facts.inspect_hygiene(ctx)
        assert report.tiers_over_pin_cap == {"business": 5}

    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    (ingatan_home / "config.toml").write_text("[brief]\nmax_pinned = 2\n", encoding="utf-8")
    checks = doctor_checks.run_checks(deep=True)
    rendered = doctor_checks.render(checks)
    assert "Tiers over [brief] max_pinned: business (5 > 2)" in rendered
