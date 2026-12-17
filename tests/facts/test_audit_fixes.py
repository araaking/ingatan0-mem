"""Regression tests for facts security, concurrency, pin-cap, and query fixes."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ingatan import audit, facts, proposals
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts import backfill, consolidate
from ingatan.facts._util import record_conflicts
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import embed

MakeContext = Callable[..., Context]


def test_fold_day_notes_isolates_agents_tiers_and_handles_approval_mode(
    make_ctx: MakeContext,
) -> None:
    alice = make_ctx(agent="agent-a", business="toko-a")
    bob = make_ctx(agent="agent-b", business="toko-a")
    today = alice.business.execute("SELECT substr(datetime('now'), 1, 10)").fetchone()[0]

    # One business fact + two private agent-a facts + two private agent-b facts sharing entity.
    biz1 = facts.remember(
        alice,
        "Pesanan toko-a batch satu selesai.",
        tier="business",
        entities=["batch"],
        check_conflicts=False,
    ).fact_id
    priv_a1 = facts.remember(
        alice,
        "Catatan pribadi alice satu.",
        tier="agent",
        entities=["batch"],
        check_conflicts=False,
    ).fact_id
    priv_a2 = facts.remember(
        alice,
        "Catatan pribadi alice dua.",
        tier="agent",
        entities=["batch"],
        check_conflicts=False,
    ).fact_id
    priv_b1 = facts.remember(
        bob,
        "Rahasia pribadi bob satu.",
        tier="agent",
        entities=["batch"],
        check_conflicts=False,
    ).fact_id
    priv_b2 = facts.remember(
        bob,
        "Rahasia pribadi bob dua.",
        tier="agent",
        entities=["batch"],
        check_conflicts=False,
    ).fact_id
    assert all(fid is not None for fid in (biz1, priv_a1, priv_a2, priv_b1, priv_b2))

    # None of the single-(tier, owner, entity) groups has >= 3 facts, so nothing should fold!
    assert consolidate.fold_day_notes(alice, today) == 0
    biz_rows = alice.business.execute(
        "SELECT text FROM facts WHERE tier = 'business' AND superseded_by IS NULL"
    ).fetchall()
    assert all("pribadi" not in str(r["text"]).lower() for r in biz_rows)
    assert all("rahasia" not in str(r["text"]).lower() for r in biz_rows)

    # Adding a 3rd private agent-a fact folds ONLY agent-a's private facts into agent tier.
    facts.remember(
        alice,
        "Catatan pribadi alice tiga.",
        tier="agent",
        entities=["batch"],
        check_conflicts=False,
    )
    assert consolidate.fold_day_notes(alice, today) == 1
    biz_rows_after = alice.business.execute(
        "SELECT id, text, superseded_by FROM facts WHERE tier = 'business'"
    ).fetchall()
    assert len(biz_rows_after) == 1
    assert biz_rows_after[0]["superseded_by"] is None
    assert "pribadi" not in str(biz_rows_after[0]["text"]).lower()

    # Retracted facts must never be folded.
    r1 = facts.remember(alice, "Draft salah satu.", tier="business", entities=["draft"]).fact_id
    r2 = facts.remember(alice, "Draft salah dua.", tier="business", entities=["draft"]).fact_id
    r3 = facts.remember(alice, "Draft salah tiga.", tier="business", entities=["draft"]).fact_id
    assert r1 and r2 and r3
    facts.retract(alice, r1, "Tidak pernah benar", by_user=True)
    assert consolidate.fold_day_notes(alice, today) == 0

    # Approval mode must not crash on business groups (previously hit AssertionError).
    approved_ctx = make_ctx(agent="agent-a", business="toko-b", require_approval=False)
    for idx in range(3):
        facts.remember(
            approved_ctx,
            f"Laporan harian cabang nomor {idx}.",
            tier="business",
            entities=["cabang"],
        )
    ro_approval = open_context(dataclasses.replace(approved_ctx.scope, require_approval=True))
    try:
        assert consolidate.fold_day_notes(ro_approval, today) == 0
    finally:
        ro_approval.close()


def test_apply_decay_respects_read_only_retracted_and_writes_audit(
    make_ctx: MakeContext,
) -> None:
    alice = make_ctx(agent="agent-a", business="toko-a")
    bob = make_ctx(agent="agent-b", business="toko-a")

    open_biz = facts.remember(alice, "Harga kopi biasa.", tier="business").fact_id
    retracted_biz = facts.remember(alice, "Harga salah.", tier="business").fact_id
    bob_priv = facts.remember(bob, "Catatan bob lama.", tier="agent").fact_id
    assert open_biz and retracted_biz and bob_priv

    facts.retract(alice, retracted_biz, "Keliru", by_user=True)
    alice.business.execute(
        "UPDATE facts SET created_at = '2020-01-01T00:00:00Z', last_used = '2020-01-01T00:00:00Z'"
    )

    ro_ctx = open_context(dataclasses.replace(alice.scope, read_only=True))
    try:
        assert consolidate.apply_decay(ro_ctx) == 0
    finally:
        ro_ctx.close()

    before_logs = alice.business.execute("SELECT count(*) FROM log").fetchone()[0]
    decayed = consolidate.apply_decay(alice)
    assert decayed == 1
    after_logs = alice.business.execute("SELECT count(*) FROM log").fetchone()[0]
    assert after_logs == before_logs + 1

    # Bob's private fact and the retracted fact were untouched.
    bob_conf = bob.business.execute(
        "SELECT confidence FROM facts WHERE id = ?", (bob_priv,)
    ).fetchone()["confidence"]
    ret_conf = alice.business.execute(
        "SELECT confidence FROM facts WHERE id = ?", (retracted_biz,)
    ).fetchone()["confidence"]
    assert bob_conf == 1.0
    assert ret_conf == 1.0


def test_render_work_list_caps_group_ids_and_reports_truncation() -> None:
    huge_ids = tuple(f"f_{i:012x}" for i in range(60))
    huge_texts = tuple(f"Teks fakta ke-{i}" for i in range(60))
    group = consolidate.GroupWorkItem(
        kind="entity",
        label="produk-utama",
        fact_ids=huge_ids,
        texts=huge_texts,
        key="abc123",
    )
    _, _, _, _, kept_groups, _truncated, text = consolidate.render_work_list(
        1, [], [], [], [], [group], token_budget=250
    )
    assert len(kept_groups) == 1
    assert "(+50 more)" in text

    # Even with an ultra-tiny budget where nothing fits, never claim "No consolidation work".
    _, _, _, _, kept_tiny, trunc_tiny, text_tiny = consolidate.render_work_list(
        1, [], [], [], [], [group], token_budget=1
    )
    assert trunc_tiny is True
    assert kept_tiny == []
    assert "No consolidation work is pending." not in text_tiny
    assert "truncated" in text_tiny.lower()


def test_pin_cap_enforced_on_promote_and_scheduled_facts(ingatan_home: Path) -> None:
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home, max_pinned=2)
    with open_context(scope) as ctx:
        # Fill cap with 1 active pinned fact + 1 future-scheduled pinned fact.
        f1 = facts.remember(ctx, "Aturan aktif satu.", tier="business", pinned=True).fact_id
        f2 = facts.remember(
            ctx,
            "Aturan terjadwal dua.",
            tier="business",
            pinned=True,
            valid_from="2099-01-01",
        ).fact_id
        assert f1 and f2
        # Third pinned fact in business must be saved unpinned because scheduled pin counts.
        f3 = facts.remember(ctx, "Aturan ketiga.", tier="business", pinned=True).fact_id
        assert f3
        row3 = ctx.business.execute("SELECT pinned FROM facts WHERE id = ?", (f3,)).fetchone()
        assert row3["pinned"] == 0

        # Promoting a pinned private agent fact to supersede an UNPINNED business fact must
        # NOT bypass max_pinned.
        priv_pin = facts.remember(
            ctx,
            "Aturan baru dari agen.",
            tier="agent",
            pinned=True,
            valid_from="2099-06-01",
        ).fact_id
        assert priv_pin
        sup = facts.supersede(ctx, f3, priv_pin)
        assert sup.closed
        promoted = ctx.business.execute(
            "SELECT pinned, valid_from FROM facts WHERE id = ?", (sup.new_id,)
        ).fetchone()
        assert promoted["pinned"] == 0
        assert str(promoted["valid_from"]).startswith("2099-06-01")


def test_link_facts_rejects_cycles_and_propagates_inline_resolved_conflicts(ctx: Context) -> None:
    a = facts.remember(ctx, "Sumber dasar A.", tier="business").fact_id
    assert a
    b = facts.remember(ctx, "Turunan B.", tier="business", derived_from=[a]).fact_id
    assert b
    c = facts.remember(ctx, "Turunan C.", tier="business", derived_from=[b]).fact_id
    assert c

    with pytest.raises(ValidationError, match="cycle"):
        facts.link_facts(ctx, a, c, relation="derived_from")
    with pytest.raises(ValidationError, match="cycle"):
        facts.link_facts(ctx, a, b, relation="derived_from")

    p1 = facts.remember(ctx, "Bagian satu.", tier="business").fact_id
    assert p1
    p2 = facts.remember(ctx, "Bagian dua.", tier="business", part_of=[p1]).fact_id
    assert p2
    with pytest.raises(ValidationError, match="cycle"):
        facts.link_facts(ctx, p1, p2, relation="part_of")

    # Inline link resolving an open same-slot conflict records resolved_conflicts in create log.
    s1 = facts.remember(ctx, "Tarif utama Rp 10.000.", tier="business", slot="tarif-utama").fact_id
    assert s1
    s2 = facts.remember(
        ctx,
        "Tarif utama Rp 12.000.",
        tier="business",
        slot="tarif-utama",
        related_to=[s1],
    ).fact_id
    assert s2
    entries = [e for e in audit.entries(ctx, fact_id=s2) if e.op == "create"]
    assert len(entries) == 1
    assert entries[0].change is not None
    assert entries[0].change["after"].get("resolved_conflicts")


def test_queue_change_rejects_withdrawn_promotion(approval_ctx: Context) -> None:
    old_p = facts.remember(approval_ctx, "Ongkir lama Rp 10.000.", tier="business").proposal_id
    assert old_p
    old_id = proposals.approve(approval_ctx, old_p)

    bad_p = facts.remember(approval_ctx, "Ongkir palsu Rp 50.000.", tier="business").proposal_id
    assert bad_p
    bad_id = proposals.approve(approval_ctx, bad_p)
    facts.retract(approval_ctx, bad_id, "Tidak pernah berlaku", by_user=True)

    priv = facts.remember(approval_ctx, "Ongkir palsu Rp 50.000.", tier="agent").fact_id
    assert priv
    with pytest.raises(ValidationError, match="Not promoted"):
        facts.supersede(approval_ctx, old_id, priv)
    row = approval_ctx.business.execute(
        "SELECT pending_proposal FROM facts WHERE id = ?", (old_id,)
    ).fetchone()
    assert row["pending_proposal"] is None


def test_forget_scrubs_retire_to_proposal_when_supersedes_target_is_forgotten(
    approval_ctx: Context,
) -> None:
    p1 = facts.remember(approval_ctx, "Alamat gudang lama.", tier="business").proposal_id
    p2 = facts.remember(approval_ctx, "Alamat gudang baru.", tier="business").proposal_id
    assert p1 and p2
    f1 = proposals.approve(approval_ctx, p1)
    f2 = proposals.approve(approval_ctx, p2)

    retire_prop = facts.supersede(approval_ctx, f1, f2).proposal_id
    assert retire_prop
    facts.forget(approval_ctx, f1, by_user=True)

    row = approval_ctx.business.execute(
        "SELECT status, payload, supersedes FROM proposals WHERE id = ?", (retire_prop,)
    ).fetchone()
    assert row["status"] == "rejected"
    assert row["payload"] == "{}"
    assert row["supersedes"] is None


def test_pending_twin_distinguishes_entities_and_resolve_links_rejects_closed(
    approval_ctx: Context,
) -> None:
    p_a = facts.remember(approval_ctx, "Diskon 10 persen.", tier="business", entities=["toko-a"])
    p_b = facts.remember(approval_ctx, "Diskon 10 persen.", tier="business", entities=["toko-b"])
    assert p_a.proposal_id and p_b.proposal_id
    assert p_a.proposal_id != p_b.proposal_id
    assert not p_b.already_pending

    # Exact same text + entities still deduplicates against pending twin.
    p_a2 = facts.remember(approval_ctx, "Diskon 10 persen.", tier="business", entities=["toko-a"])
    assert p_a2.already_pending
    assert p_a2.proposal_id == p_a.proposal_id

    # Queuing a proposal linked to a closed fact is rejected upfront.
    closed = facts.remember(approval_ctx, "Fakta sementara.", tier="agent").fact_id
    assert closed
    facts.retract(approval_ctx, closed, "Keliru")
    with pytest.raises(ValidationError, match="closed"):
        facts.remember(
            approval_ctx,
            "Fakta baru terkait.",
            tier="business",
            related_to=[closed],
            as_proposal=True,
        )


def test_rate_rechecks_existence_under_lock(ctx: Context) -> None:
    fid = facts.remember(ctx, "Fakta untuk rating.", tier="agent").fact_id
    assert fid
    facts.forget(ctx, fid)
    with pytest.raises(NotFoundError):
        facts.rate(ctx, fid, "helpful")
    count = ctx.business.execute(
        "SELECT count(*) FROM fact_feedback WHERE fact_id = ?", (fid,)
    ).fetchone()[0]
    assert count == 0


def test_backfill_keeps_queue_on_store_failure_and_skips_closed_conflicts(
    make_ctx: MakeContext, monkeypatch: Any
) -> None:
    cfg = EmbeddingConfig(provider="local", defer=True)
    ctx = make_ctx(embeddings=cfg)
    f1 = facts.remember(ctx, "Ongkir Bandung Rp 15.000.", tier="business").fact_id
    f2 = facts.remember(ctx, "Ongkir Jakarta Rp 12.000.", tier="business").fact_id
    assert f1 and f2
    facts.retract(ctx, f2, "Sudah tidak berlaku", by_user=True)

    # record_conflicts must skip closed facts.
    assert record_conflicts(ctx, f1, [f2]) == []

    # If store_fact_embedding returns False for a live fact, embed_queue row stays for retry.
    monkeypatch.setattr(embed, "embed_batch", lambda *a, **kw: [[1.0, 0.0, 0.0]])
    monkeypatch.setattr(embed, "store_fact_embedding", lambda *a, **kw: False)
    report = backfill.fill_pending(ctx, queued_only=True)
    assert report.embedded == 0
    remaining = ctx.business.execute(
        "SELECT fact_id FROM embed_queue WHERE fact_id = ?", (f1,)
    ).fetchall()
    assert len(remaining) == 1


def test_export_preserves_future_valid_to_and_batch_queries_work(ctx: Context) -> None:
    sched = facts.remember(ctx, "Promo terbatas.", tier="business", valid_from="2099-01-01").fact_id
    assert sched
    ctx.business.execute(
        "UPDATE facts SET valid_to = '2099-02-01T00:00:00Z' WHERE id = ?", (sched,)
    )
    exported = {r["id"]: r for r in facts.export_facts(ctx)}
    assert exported[sched]["status"] == "scheduled"
    assert exported[sched]["valid_to"] == "2099-02-01T00:00:00Z"

    # Hygiene batch stale-conflict check & GC batch delete.
    a = facts.remember(ctx, "Stok kopi 10 kg.", tier="business").fact_id
    b = facts.remember(ctx, "Stok kopi 20 kg.", tier="business").fact_id
    assert a and b
    record_conflicts(ctx, a, [b])
    ctx.business.execute("UPDATE facts SET valid_to = '2020-01-01T00:00:00Z' WHERE id = ?", (b,))
    rep = facts.inspect_hygiene(ctx)
    assert rep.stale_open_conflicts >= 1
    ctx.business.execute(
        "INSERT INTO edges (src_id, dst_id, relation, created_at) "
        "VALUES ('f_dead1', 'f_dead2', 'related_to', '2026-01-01T00:00:00Z')"
    )
    gc = facts.collect_garbage(ctx, dry_run=False)
    assert gc.removed_edges == 1
