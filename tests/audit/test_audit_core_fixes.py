"""Regression tests for audit.undo inline link checks and undo_pass NULL ord guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingatan import audit
from ingatan.errors import ValidationError
from ingatan.facts.create import remember
from ingatan.scope import Scope, open_context


def test_undo_blocks_when_later_create_linked_inline(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        r1 = remember(ctx, "Harga bahan baku naik 10 persen", tier="business")
        assert r1.fact_id is not None
        r2 = remember(
            ctx,
            "Margin produk diperkirakan turun 4 persen",
            tier="business",
            derived_from=[r1.fact_id],
        )
        assert r2.fact_id is not None

        log1 = audit.entries(ctx, fact_id=r1.fact_id)[0].id
        log2 = audit.entries(ctx, fact_id=r2.fact_id)[0].id

        with pytest.raises(ValidationError, match="later entries changed the same fact"):
            audit.undo(ctx, log1)

        # Unwinding newest first succeeds and removes the derived_from edge cleanly.
        audit.undo(ctx, log2)
        audit.undo(ctx, log1)
        assert ctx.business.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == 0


def test_undo_pass_handles_null_ord(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        # Insert a synthetic legacy-style pass entry with ord = NULL.
        ctx.business.execute(
            "INSERT INTO log (ts, agent, op, fact_id, tier, owner, change, ord) "
            "VALUES ('2026-11-01T00:00:00Z', 'asisten', 'propose', 'p_legacy0001', 'business', "
            "'asisten', '{\"before\": null, \"after\": {\"id\": \"p_legacy0001\"}, \"pass_id\": 7}', NULL)"
        )
        res = audit.undo_pass(ctx, 7)
        assert res.undone == []
        assert res.skipped == {"propose": 1}


def test_undo_confirm_verifies_and_restores_confidence_and_evidence(tmp_path: Path) -> None:
    from ingatan.db import transaction

    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        r1 = remember(ctx, "Jadwal kirim tiap Senin pagi", tier="business")
        assert r1.fact_id is not None
        row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r1.fact_id,)).fetchone()
        assert row is not None
        old_conf = float(row["confidence"])
        new_conf = old_conf * 0.85

        with transaction(ctx.business):
            ctx.business.execute(
                "UPDATE facts SET confidence = ?, evidence = 'user_confirmed' WHERE id = ?",
                (new_conf, r1.fact_id),
            )
            decay_log_id = audit.write(
                ctx.business,
                agent="asisten",
                op="confirm",
                fact_id=r1.fact_id,
                tier="business",
                owner="asisten",
                before={
                    "review_after": row["review_after"],
                    "pending_proposal": row["pending_proposal"],
                    "confidence": old_conf,
                    "evidence": "unverified",
                },
                after={
                    "review_after": row["review_after"],
                    "pending_proposal": row["pending_proposal"],
                    "confidence": new_conf,
                    "evidence": "user_confirmed",
                    "reason": "sleep decay: idle 30+ days",
                    "resolved_conflicts": [],
                },
            )

        # If confidence drifted since the confirm entry, undo must refuse.
        with transaction(ctx.business):
            ctx.business.execute(
                "UPDATE facts SET confidence = ? WHERE id = ?", (0.5, r1.fact_id)
            )
        with pytest.raises(ValidationError, match="changed since the confirm"):
            audit.undo(ctx, decay_log_id)

        # Restore expected post-confirm state, then undo restores confidence & evidence.
        with transaction(ctx.business):
            ctx.business.execute(
                "UPDATE facts SET confidence = ? WHERE id = ?", (new_conf, r1.fact_id)
            )
        audit.undo(ctx, decay_log_id)
        after_undo = ctx.business.execute(
            "SELECT confidence, evidence FROM facts WHERE id = ?", (r1.fact_id,)
        ).fetchone()
        assert after_undo is not None
        assert float(after_undo["confidence"]) == old_conf
        assert str(after_undo["evidence"]) == "unverified"

