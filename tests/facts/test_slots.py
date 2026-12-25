"""Tests for F11: slot keys (one current value per named thing, D5)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ingatan import audit, facts, proposals, search, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.errors import ValidationError
from ingatan.facts.export import export_facts
from ingatan.facts.review import open_pairs
from ingatan.scope import Context, Scope, open_context


def test_invalid_slots_are_refused(ctx: Context) -> None:
    for bad in ("Harga:Paket-A", "harga paket", "a" * 81, "harga/paket", "harga@a"):
        with pytest.raises(ValidationError):
            facts.remember(ctx, "Harga Rp 10.000", keywords=["harga"], slot=bad)


def test_same_slot_surfaces_first_opens_conflict_and_never_auto_closes(ctx: Context) -> None:
    r1 = facts.remember(
        ctx,
        "Harga paket A adalah Rp 50.000.",
        keywords=["harga", "paket"],
        tier="business",
        slot="harga:paket-a",
    )
    r2 = facts.remember(
        ctx,
        "Biaya baru paket A menjadi Rp 60.000.",
        keywords=["biaya", "paket"],
        tier="business",
        slot="harga:paket-a",
    )
    assert r1.fact_id and r2.fact_id
    assert r2.similar[0]["id"] == r1.fact_id
    assert r2.similar[0].get("reason") == "same slot"
    assert "same slot" in r2.message.lower()

    # Neither fact was auto-closed (D5): both are open with 'possible conflict'.
    res = search.recall(ctx, "paket A", limit=5)
    by_id = {h.id: h for h in res.facts}
    assert by_id[r1.fact_id].slot == "harga:paket-a"
    assert by_id[r2.fact_id].slot == "harga:paket-a"
    assert by_id[r1.fact_id].status == "possible conflict"
    assert by_id[r2.fact_id].status == "possible conflict"

    # Superseding r1 with r2 closes r1 cleanly; undo reopens it.
    facts.supersede(ctx, r1.fact_id, r2.fact_id)
    res_after = search.recall(ctx, "paket A", limit=5)
    assert [h.id for h in res_after.facts] == [r2.fact_id]
    assert res_after.facts[0].status == "valid"

    supersede_log = [e for e in audit.entries(ctx) if e.op == "supersede"][-1]
    audit.undo(ctx, supersede_log.id)
    res_undone = search.recall(ctx, "paket A", limit=5)
    assert {h.id for h in res_undone.facts} == {r1.fact_id, r2.fact_id}


def test_slot_isolation_across_tiers_and_agents(ingatan_home: Path) -> None:
    ctx_a = open_context(Scope("tokoku", "agent-a", ingatan_home))
    ctx_b = open_context(Scope("tokoku", "agent-b", ingatan_home))
    try:
        # Agent A private slot vs business slot vs Agent B private slot.
        ra = facts.remember(
            ctx_a, "Catatan privat A.", keywords=["catatan"], tier="agent", slot="status:stok"
        )
        rb = facts.remember(
            ctx_b, "Catatan privat B.", keywords=["catatan"], tier="agent", slot="status:stok"
        )
        rbiz = facts.remember(
            ctx_a, "Status bisnis.", keywords=["status"], tier="business", slot="status:stok"
        )
        assert ra.fact_id and rb.fact_id and rbiz.fact_id
        # None of these cross-reported each other.
        assert rb.similar == []
        assert rbiz.similar == []
    finally:
        ctx_a.close()
        ctx_b.close()


def test_slot_export_import_and_cli_slots_command(ingatan_home: Path, tmp_path: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        facts.remember(
            ctx,
            "Tarif paket A Rp 50.000.",
            keywords=["tarif"],
            tier="business",
            slot="harga:paket-a",
        )
        facts.remember(
            ctx,
            "Tarif paket A Rp 55.000.",
            keywords=["tarif"],
            tier="business",
            slot="harga:paket-a",
        )
        exported = export_facts(ctx)
        assert all(rec.get("slot") == "harga:paket-a" for rec in exported)

    runner = CliRunner()
    res = runner.invoke(cli_app, ["slots", "--business", "tokoku", "--agent", "claude-a"])
    assert res.exit_code == 0
    assert "harga:paket-a" in res.output
    assert "2 open facts" in res.output

    # Round-trip import into a second business.
    dump = tmp_path / "dump.jsonl"
    dump.write_text("\n".join(json.dumps(r) for r in exported), encoding="utf-8")
    imp = runner.invoke(
        cli_app, ["import", str(dump), "--business", "toko-b", "--agent", "claude-a"]
    )
    assert imp.exit_code == 0, imp.output
    with open_context(Scope("toko-b", "claude-a", ingatan_home)) as ctx2:
        hits = search.recall(ctx2, "tarif paket A", limit=5).facts
        assert len(hits) == 2
        assert all(h.slot == "harga:paket-a" for h in hits)


def test_two_proposals_for_one_slot_open_a_conflict_when_both_are_approved(
    approval_ctx: Context,
) -> None:
    ctx = approval_ctx
    ids: list[str] = []
    for text in ("Ongkos antar barang dalam kota 15 ribu", "Pengiriman gratis mulai bulan ini"):
        queued = facts.remember(ctx, text, tier="business", slot="tarif:kirim")
        assert queued.proposal_id is not None
        ids.append(queued.proposal_id)
    first, second = (proposals.approve(ctx, proposal_id) for proposal_id in ids)

    (pair,) = open_pairs(ctx)

    assert {pair.fact_a, pair.fact_b} == {first, second}


def test_a_repeat_with_a_slot_gives_the_open_fact_that_slot(ctx: Context) -> None:
    holder = facts.remember(ctx, "Ongkos antar 15 ribu", tier="business", slot="tarif:kirim")
    plain = facts.remember(ctx, "Pengiriman gratis bulan ini", tier="business")
    assert plain.fact_id is not None and holder.fact_id is not None and open_pairs(ctx) == []

    again = facts.remember(ctx, "pengiriman gratis bulan ini.", tier="business", slot="tarif:kirim")

    assert again.fact_id == plain.fact_id
    assert f"already held by {holder.fact_id}" in again.message
    (pair,) = open_pairs(ctx)
    assert {pair.fact_a, pair.fact_b} == {holder.fact_id, plain.fact_id}

    other = facts.remember(ctx, "Pengiriman gratis bulan ini", tier="business", slot="promo")
    assert "It keeps its slot 'tarif:kirim'" in other.message
    for entry in audit.entries(ctx, fact_id=plain.fact_id, newest_first=True)[:2]:
        audit.undo(ctx, entry.id)
    row = ctx.business.execute("SELECT slot FROM facts WHERE id = ?", (plain.fact_id,)).fetchone()
    assert row["slot"] is None and open_pairs(ctx) == []


def test_a_repeat_with_a_review_date_moves_the_review_there(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, tzinfo=timezone.utc))
    fact_id = facts.remember(ctx, "Promo ongkir masih berlaku").fact_id
    assert fact_id is not None

    def review() -> tuple[str, int]:
        query = "SELECT review_after, review_interval_days FROM facts WHERE id = ?"
        return tuple(ctx.business.execute(query, (fact_id,)).fetchone())

    before = review()
    facts.remember(ctx, "Promo ongkir masih berlaku", review_after="2026-11-16")
    assert review() == ("2026-11-16T00:00:00Z", 5)
    audit.undo(ctx, audit.entries(ctx, newest_first=True)[0].id)
    assert review() == before


@pytest.mark.parametrize("secret", ["ghp_" + "a1b2c3d4e5f6" * 3, "sk-" + "a1b2c3d4" * 6])
def test_a_secret_is_not_a_slot_and_is_not_repeated(ctx: Context, secret: str) -> None:
    """Both fit the slot pattern: lower case, digits, `-` and `_`."""
    for tier in ("agent", "business"):
        with pytest.raises(ValidationError, match="looks like a secret") as refused:
            facts.remember(ctx, "kunci deploy ada di brankas", tier=tier, slot=secret)
        assert secret not in str(refused.value)
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    saved = facts.remember(ctx, "kunci deploy ada di brankas", slot="password-reset")
    assert saved.fact_id is not None
