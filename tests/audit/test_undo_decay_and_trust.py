"""Tests for P0.2 & P0.4: confidence decay lifecycle, last_accessed_at, and undo of decay/trust."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ingatan import audit, brief, facts, search, timeutil
from ingatan.errors import ValidationError
from ingatan.facts.consolidate import apply_decay, finish_pass, start_pass
from ingatan.scope import Context, Scope, open_context
from ingatan.search.trust import TRUST_BASELINE, load_trust


def _trust_row(conn: object, agent: str, category: str) -> tuple[float, int, int, str] | None:
    row = conn.execute(  # type: ignore[attr-defined]
        "SELECT score, verified, failures, updated_at FROM agent_trust "
        "WHERE agent = ? AND category = ?",
        (agent, category),
    ).fetchone()
    if row is None:
        return None
    return (float(row["score"]), int(row["verified"]), int(row["failures"]), str(row["updated_at"]))


def test_decay_on_business_and_global_dbs_and_undo(ingatan_home: Path) -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    scope = Scope("tokoku", "asisten", ingatan_home)
    with open_context(scope) as ctx:
        biz = facts.remember(
            ctx,
            "Ongkir ke Bogor Rp 14.000 per kg.",
            keywords=["ongkir", "bogor"],
            tier="business",
            kind="volatile",
        ).fact_id
        glob = facts.remember(
            ctx,
            "Format kode cabang memakai awalan ID-01.",
            keywords=["format", "cabang"],
            tier="global",
            kind="volatile",
        ).fact_id
        rule = facts.remember(
            ctx,
            "Selalu lampirkan nomor resi pada setiap pengiriman.",
            keywords=["resi", "pengiriman"],
            category="rule",
            kind="stable",
            tier="business",
        ).fact_id
        pinned = facts.remember(
            ctx,
            "Gudang pusat berada di Jalan Melati nomor 8.",
            keywords=["gudang", "melati"],
            pinned=True,
            tier="business",
        ).fact_id
        assert biz and glob and rule and pinned

        # Advance 40 days without accessing any fact -> volatile unpinned facts decay.
        timeutil.set_now(t0 + timedelta(days=40))
        decayed = apply_decay(ctx)
        assert decayed == 2

        biz_row = ctx.business.execute(
            "SELECT confidence FROM facts WHERE id = ?", (biz,)
        ).fetchone()
        glob_row = ctx.glob.execute("SELECT confidence FROM facts WHERE id = ?", (glob,)).fetchone()
        rule_row = ctx.business.execute(
            "SELECT confidence FROM facts WHERE id = ?", (rule,)
        ).fetchone()
        pin_row = ctx.business.execute(
            "SELECT confidence FROM facts WHERE id = ?", (pinned,)
        ).fetchone()
        assert biz_row is not None and abs(float(biz_row["confidence"]) - 0.85) < 1e-9
        assert glob_row is not None and abs(float(glob_row["confidence"]) - 0.85) < 1e-9
        assert rule_row is not None and float(rule_row["confidence"]) == 1.0
        assert pin_row is not None and float(pin_row["confidence"]) == 1.0

        decay_entries = [e for e in audit.entries(ctx) if e.op == "decay"]
        assert len(decay_entries) == 2
        for entry in decay_entries:
            assert entry.change is not None
            assert entry.change["before"] == {"confidence": 1.0}
            assert abs(entry.change["after"]["confidence"] - 0.85) < 1e-9
            assert entry.change["after"]["idle_days"] == 30

        # Undo both decay entries individually (business & global).
        for entry in decay_entries:
            audit.undo(ctx, entry.id)

        assert (
            float(
                ctx.business.execute(
                    "SELECT confidence FROM facts WHERE id = ?", (biz,)
                ).fetchone()["confidence"]
            )
            == 1.0
        )
        assert (
            float(
                ctx.glob.execute("SELECT confidence FROM facts WHERE id = ?", (glob,)).fetchone()[
                    "confidence"
                ]
            )
            == 1.0
        )


def test_decay_undo_pass_and_low_confidence_check_first(ingatan_home: Path) -> None:
    t0 = datetime(2026, 2, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    scope = Scope("tokoku", "asisten", ingatan_home)
    with open_context(scope) as ctx:
        fid = facts.remember(
            ctx,
            "Stok biji arabika tersisa 25 karung.",
            keywords=["stok", "arabika"],
            tier="business",
            kind="volatile",
            review_interval_days=365,
        ).fact_id
        assert fid

        # Lower confidence just above threshold so one decay pushes it < 0.35.
        ctx.business.execute("UPDATE facts SET confidence = 0.40 WHERE id = ?", (fid,))
        timeutil.set_now(t0 + timedelta(days=35))

        work = start_pass(ctx)
        assert apply_decay(ctx) == 1
        finish_pass(ctx, work.pass_id)

        conf = float(
            ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (fid,)).fetchone()[
                "confidence"
            ]
        )
        assert abs(conf - 0.34) < 1e-9

        # Confidence < 0.35 -> `check first` in recall AND brief, plus scoring penalty.
        hits = search.recall(ctx, "stok arabika", touch=False, explain=True)
        assert len(hits.facts) == 1
        assert "check first" in hits.facts[0].status
        assert hits.explanations[fid].overdue_factor < 1.0

        brief_text = brief.build(ctx)
        assert "## Check first" in brief_text
        assert "low confidence, idle" in brief_text

        # Consolidation work list also surfaces the decayed low-confidence fact in `check_first`.
        check_pass = start_pass(ctx)
        assert any(
            item.fact_id == fid and "low confidence, idle" in item.reason
            for item in check_pass.check_first
        )
        finish_pass(ctx, check_pass.pass_id)

        # `ingatan undo --pass N` reverses the `decay` entry and restores confidence = 0.40.
        res = audit.undo_pass(ctx, work.pass_id)
        assert len(res.undone) == 1
        restored_conf = float(
            ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (fid,)).fetchone()[
                "confidence"
            ]
        )
        assert abs(restored_conf - 0.40) < 1e-9


def test_recall_updates_last_accessed_at_and_confirm_resets_confidence(ctx: Context) -> None:
    t0 = datetime(2026, 3, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    fid = facts.remember(
        ctx,
        "Jam kirim kurir pagi pukul 08.00.",
        keywords=["kurir", "pagi"],
        tier="business",
        kind="volatile",
        review_interval_days=365,
    ).fact_id
    assert fid

    # Advance 25 days and recall -> last_accessed_at is updated to day 25.
    t_recall = t0 + timedelta(days=25)
    timeutil.set_now(t_recall)
    hits = search.recall(ctx, "kurir pagi", touch=True)
    assert [h.id for h in hits.facts] == [fid]
    row = ctx.business.execute(
        "SELECT last_accessed_at, last_used FROM facts WHERE id = ?", (fid,)
    ).fetchone()
    assert row is not None
    assert row["last_accessed_at"] == timeutil.iso(t_recall)
    assert row["last_used"] == timeutil.iso(t_recall)

    # At day 40 (15 days after last recall, even though 40 days since creation), NOT idle!
    timeutil.set_now(t0 + timedelta(days=40))
    assert apply_decay(ctx) == 0

    # Simulate low confidence and confirm -> resets confidence to 1.0 and updates last_accessed_at.
    ctx.business.execute("UPDATE facts SET confidence = 0.25 WHERE id = ?", (fid,))
    assert "check first" in search.recall(ctx, "kurir pagi", touch=False).facts[0].status
    facts.confirm(ctx, fid, "masih jam 08.00")
    after_confirm = ctx.business.execute(
        "SELECT confidence, last_accessed_at, evidence FROM facts WHERE id = ?", (fid,)
    ).fetchone()
    assert float(after_confirm["confidence"]) == 1.0
    assert after_confirm["last_accessed_at"] == timeutil.iso(t0 + timedelta(days=40))
    assert after_confirm["evidence"] == "user_confirmed"


def test_undo_confirm_retract_and_rate_restore_agent_trust(ctx: Context) -> None:
    t0 = datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)

    # 1. Confirm raises trust from absent -> >0.50; undo confirm deletes the trust row.
    f1 = facts.remember(
        ctx, "Harga teh melati Rp 12.000.", keywords=["teh"], tier="business"
    ).fact_id
    assert f1
    assert _trust_row(ctx.business, "claude-code", "fact") is None
    ctx.business.execute("UPDATE facts SET confidence = 0.30 WHERE id = ?", (f1,))
    facts.confirm(ctx, f1, "cek daftar harga")
    assert (
        float(
            ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (f1,)).fetchone()[
                "confidence"
            ]
        )
        == 1.0
    )
    assert load_trust(ctx.business, "claude-code", "fact") > TRUST_BASELINE

    confirm_log = [e for e in audit.entries(ctx, fact_id=f1) if e.op == "confirm"][-1]
    audit.undo(ctx, confirm_log.id)
    assert _trust_row(ctx.business, "claude-code", "fact") is None
    assert (
        abs(
            float(
                ctx.business.execute("SELECT confidence FROM facts WHERE id = ?", (f1,)).fetchone()[
                    "confidence"
                ]
            )
            - 0.30
        )
        < 1e-9
    )

    # 2. Seed trust, then retract lowers trust; undo retract restores exact trust row.
    facts.confirm(ctx, f1, "konfirmasi ulang")
    snap_after_confirm = _trust_row(ctx.business, "claude-code", "fact")
    assert snap_after_confirm is not None

    f2 = facts.remember(
        ctx, "Gudang tutup hari Senin.", keywords=["gudang"], tier="business"
    ).fact_id
    assert f2
    facts.retract(ctx, f2, "keliru catat", by_user=True)
    snap_after_retract = _trust_row(ctx.business, "claude-code", "fact")
    assert snap_after_retract is not None
    assert snap_after_retract[0] < snap_after_confirm[0]
    assert snap_after_retract[2] == snap_after_confirm[2] + 1

    retract_log = [e for e in audit.entries(ctx, fact_id=f2) if e.op == "retract"][-1]
    audit.undo(ctx, retract_log.id)
    assert _trust_row(ctx.business, "claude-code", "fact") == snap_after_confirm

    # 3. Two misleading ratings transition needs_check False -> True, lowering trust;
    #    undoing the 2nd rate restores exact trust row.
    f3 = facts.remember(
        ctx, "Kurir gratis di atas Rp 500.000.", keywords=["kurir"], tier="business"
    ).fact_id
    assert f3
    facts.rate(ctx, f3, "misleading", reason="salah", session="s1")
    assert _trust_row(ctx.business, "claude-code", "fact") == snap_after_confirm
    facts.rate(ctx, f3, "misleading", reason="masih salah", session="s2")
    snap_after_rate = _trust_row(ctx.business, "claude-code", "fact")
    assert snap_after_rate is not None
    assert snap_after_rate[0] < snap_after_confirm[0]
    assert snap_after_rate[2] == snap_after_confirm[2] + 1

    rate_logs = [e for e in audit.entries(ctx, fact_id=f3) if e.op == "rate"]
    audit.undo(ctx, rate_logs[-1].id)
    assert _trust_row(ctx.business, "claude-code", "fact") == snap_after_confirm

    # Refusing undo of decay if fact was already closed.
    ctx.business.execute("UPDATE facts SET confidence = 0.85 WHERE id = ?", (f1,))
    with pytest.raises(ValidationError):
        # Verify undo_decay refuses when current confidence doesn't match log entry.
        from ingatan.db import transaction

        with transaction(ctx.business):
            bad_decay_id = audit.write(
                ctx.business,
                agent="claude-code",
                op="decay",
                fact_id=f1,
                tier="business",
                owner="claude-code",
                before={"confidence": 1.0},
                after={"confidence": 0.50, "idle_days": 30},
            )
        audit.undo(ctx, bad_decay_id)
