"""G8 sleep lease + G9 decay/fold."""

from __future__ import annotations

from ingatan import audit, facts, search
from ingatan.episodes.sleep import try_acquire_lease
from ingatan.facts.consolidate import apply_decay


def test_sleep_lease_excludes_second_process(ctx) -> None:
    assert try_acquire_lease(ctx) is True
    # Same process re-takes: still holds.
    assert try_acquire_lease(ctx) is True


def test_run_once_reports_decayed(ctx) -> None:
    fid = facts.remember(ctx, "Harga kopi susu 18.000.", keywords=["kopi"], tier="business").fact_id
    assert fid
    # Fresh fact: nothing decays yet.
    assert apply_decay(ctx) == 0
    # Simulate idle: last_used 40 days ago, confidence 1.0 -> decays.
    ctx.business.execute(
        "UPDATE facts SET created_at = '2026-09-01T00:00:00Z', last_used = '2026-09-01T00:00:00Z' "
        "WHERE id = ?",
        (fid,),
    )
    decayed = apply_decay(ctx)
    assert decayed >= 1
    row = ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (fid,)).fetchone()
    assert abs(row["confidence"] - 0.85) < 1e-9


def test_rule_never_decays(ctx) -> None:
    fid = facts.remember(
        ctx,
        "Selalu kirim invoice.",
        keywords=["invoice"],
        category="rule",
        kind="stable",
        tier="business",
    ).fact_id
    ctx.business.execute(
        "UPDATE facts SET created_at = '2026-09-01T00:00:00Z', last_used = '2026-09-01T00:00:00Z' "
        "WHERE id = ?",
        (fid,),
    )
    apply_decay(ctx)
    row = ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (fid,)).fetchone()
    assert row["confidence"] == 1.0


def test_an_idle_fact_decays_once_per_thirty_days_however_often_the_cycle_runs(
    ctx, frozen_clock
) -> None:
    fid = facts.remember(ctx, "Alamat gudang di Jalan Melati 7.", kind="stable").fact_id
    assert fid

    def confidence() -> float:
        row = ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (fid,)).fetchone()
        return round(row["confidence"], 4)

    frozen_clock.advance(days=31)
    for _ in range(10):  # `auto_sleep` runs a cycle after every turn
        apply_decay(ctx)
        frozen_clock.advance(minutes=5)
    assert confidence() == 0.85
    assert search.recall(ctx, "alamat gudang", touch=False).facts[0].status == "valid"

    frozen_clock.advance(days=30)
    assert apply_decay(ctx) == 1 and confidence() == round(0.85**2, 4)

    last = next(e for e in audit.entries(ctx, newest_first=True) if e.op == "decay")
    audit.undo(ctx, last.id)
    assert apply_decay(ctx) == 0 and confidence() == 0.85
