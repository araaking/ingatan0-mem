"""G4 tool receipts + G7 trust/CRT."""

from __future__ import annotations

from ingatan import episodes, facts
from ingatan.search.trust import crt_score, effective_trust, load_trust


def test_receipt_stored_only_for_verification(ctx) -> None:
    assert episodes.capture_receipt(ctx, command="echo hi", exit_code=0) is None
    eid = episodes.capture_receipt(ctx, command="pytest -q", exit_code=0)
    assert eid is not None
    found = episodes.find(ctx, eid)
    assert found is not None and found.actor_role == "tool" and found.verified is True
    failed = episodes.capture_receipt(
        ctx, command="pytest -q", exit_code=1, error="FAILED test_x " + "x" * 500
    )
    assert failed is not None
    row = episodes.find(ctx, failed)
    assert row is not None and row.actor_role == "tool_error"
    assert len(row.assistant_text) <= 2000


def test_confirm_sets_user_confirmed_and_trust(ctx) -> None:
    fid = facts.remember(ctx, "Harga kopi susu 18.000.", keywords=["kopi"], tier="business").fact_id
    assert fid
    facts.confirm(ctx, fid, reason="cek struk kasir")
    row = ctx.business.execute("SELECT evidence FROM facts WHERE id = ?", (fid,)).fetchone()
    assert row["evidence"] == "user_confirmed"
    trust = load_trust(ctx.business, "claude-code", "fact")
    assert trust > 0.50


def test_effective_trust_decays_toward_baseline() -> None:
    assert effective_trust(0.90, 0) == 0.90
    assert effective_trust(0.90, 30) < 0.90
    assert effective_trust(0.90, 1000) < 0.55


def test_crt_tau_band() -> None:
    # Same evidence+trust: recency decides; a fresh fact outscores an old one.
    assert crt_score(evidence="unverified", trust=0.5, age_days=0) > crt_score(
        evidence="unverified", trust=0.5, age_days=60
    )
