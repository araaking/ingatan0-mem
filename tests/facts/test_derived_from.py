"""F6: `derived_from` provenance, supersede/retract/forget propagation, confirm, undo, cascade."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ingatan import audit, brief, facts, search
from ingatan.cli.commands import app
from ingatan.errors import NotFoundError
from ingatan.scope import Context, Scope, open_context

MakeContext = Callable[..., Context]


def test_derived_from_supersede_confirm_and_undo(ctx: Context) -> None:
    s1 = facts.remember(
        ctx, "Harga kopi Rp 18.000", keywords=["kopi"], tier="business", kind="stable"
    ).fact_id
    assert s1 is not None
    d1 = facts.remember(
        ctx,
        "Ringkasan menu kopi mulai Rp 18.000",
        keywords=["ringkasan", "menu"],
        tier="business",
        kind="stable",
        derived_from=[s1],
    ).fact_id
    assert d1 is not None
    d2 = facts.remember(
        ctx,
        "Laporan bulanan berdasarkan ringkasan menu",
        keywords=["laporan", "bulanan"],
        tier="business",
        kind="stable",
        derived_from=[d1],
    ).fact_id
    assert d2 is not None

    # Basis is inferred and recall shows provenance.
    hit = search.recall(ctx, "ringkasan menu kopi").facts[0]
    assert hit.basis == "inferred"
    assert hit.derived_from == (s1,)
    assert hit.status == "valid"

    # Superseding s1 marks direct dependant d1 only (NOT second hop d2).
    s2 = facts.remember(
        ctx, "Harga kopi Rp 20.000", keywords=["kopi"], tier="business", kind="stable"
    ).fact_id
    assert s2 is not None
    sup = facts.supersede(ctx, s1, s2)
    assert d1 in sup.message
    assert d2 not in sup.message

    d1_hit = search.recall(ctx, "ringkasan menu kopi").facts[0]
    d2_hit = search.recall(ctx, "laporan bulanan ringkasan").facts[0]
    assert d1_hit.status == "check first"
    assert d1_hit.sources_changed is True
    assert d2_hit.status == "valid"
    assert "a fact this was derived from changed" in brief.build(ctx, offer_episodes=False)

    # Confirm clears the mark; undo of confirm restores it; undo of supersede clears it.
    facts.confirm(ctx, d1, "Ringkasan masih sesuai")
    assert search.recall(ctx, "ringkasan menu kopi").facts[0].status == "valid"

    confirm_log = next(
        e for e in audit.entries(ctx, limit=10) if e.op == "confirm" and e.fact_id == d1
    )
    audit.undo(ctx, confirm_log.id)
    assert search.recall(ctx, "ringkasan menu kopi").facts[0].status == "check first"

    sup_log = next(
        e for e in audit.entries(ctx, limit=10) if e.op == "supersede" and e.fact_id == s1
    )
    audit.undo(ctx, sup_log.id)
    assert search.recall(ctx, "ringkasan menu kopi").facts[0].status == "valid"


def test_derived_from_retract_forget_global_source_and_visibility(make_ctx: MakeContext) -> None:
    alice = make_ctx(agent="alice")
    bob = make_ctx(agent="bob")

    # Private fact of alice cannot be cited by bob (reveals nothing).
    secret = facts.remember(alice, "Catatan pribadi alice", tier="agent").fact_id
    assert secret is not None
    with pytest.raises(NotFoundError, match=secret):
        facts.remember(bob, "Mencoba merujuk", derived_from=[secret])

    # Global source with a business dependant.
    g1 = facts.remember(
        alice, "Preferensi global pemasok lokal", tier="global", kind="stable"
    ).fact_id
    assert g1 is not None
    dep = facts.remember(
        alice,
        "Ringkasan pengadaan pakai pemasok lokal",
        keywords=["pengadaan"],
        tier="business",
        kind="stable",
        derived_from=[g1],
    ).fact_id
    assert dep is not None

    # Retracting global source marks business dependant and names it; undo clears it.
    ret = facts.retract(alice, g1, "Keliru sumber", by_user=True)
    assert dep in ret.message
    assert search.recall(alice, "ringkasan pengadaan").facts[0].status == "check first"
    ret_log = next(
        e for e in audit.entries(alice, limit=10) if e.op == "retract" and e.fact_id == g1
    )
    audit.undo(alice, ret_log.id)
    assert search.recall(alice, "ringkasan pengadaan").facts[0].status == "valid"

    # Forgetting global source returns dep in ForgetResult.derived_facts and marks it check first.
    fres = facts.forget(alice, g1, by_user=True)
    assert fres.derived_facts == (dep,)
    assert search.recall(alice, "ringkasan pengadaan").facts[0].status == "check first"


def test_forget_cascade_cli_and_export_import_roundtrip(
    ingatan_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    scope = Scope("tokoku", "claude-code", ingatan_home)
    with open_context(scope) as ctx:
        src = facts.remember(ctx, "Sumber rahasia zzsrczz", tier="business", kind="stable").fact_id
        assert src is not None
        dep = facts.remember(
            ctx,
            "Ringkasan turunan zzdepzz",
            tier="business",
            kind="stable",
            derived_from=[src],
        ).fact_id
        assert dep is not None
        exported = facts.export_facts(ctx)
        dep_rec = next(r for r in exported if r["id"] == dep)
        assert dep_rec["basis"] == "inferred"
        assert dep_rec["derived_from"] == [src]

    runner = CliRunner()
    res = runner.invoke(app, ["forget", src, "--cascade", "--yes"])
    assert res.exit_code == 0, res.output
    assert dep in res.output
    with open_context(scope) as ctx:
        assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
