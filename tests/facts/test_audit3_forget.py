from __future__ import annotations

import importlib
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from ingatan import facts, proposals
from ingatan.scope import Context

from .test_forget import present, raw_bytes

MakeContext = Callable[..., Context]

MARK = "zzaudittigazz"


def _two_same_text_proposals(make_ctx: MakeContext, text: str) -> tuple[Context, str, str]:
    """Two agents propose the same text (one agent's repeat is deduplicated while pending)."""
    ctx = make_ctx(require_approval=True)
    other = make_ctx(agent="hermes", require_approval=True)
    first = facts.remember(ctx, text, keywords=["gudang"], tier="business")
    second = facts.remember(other, text + ".", keywords=["gudang"], tier="business")
    assert first.proposal_id and second.proposal_id
    assert first.proposal_id != second.proposal_id
    return ctx, first.proposal_id, second.proposal_id


def test_forget_empties_a_rejected_proposal_with_the_same_text(
    make_ctx: MakeContext, ingatan_home: Path
) -> None:
    ctx, p1, p2 = _two_same_text_proposals(make_ctx, f"Kode gudang {MARK} ada di rak belakang")
    fact_id = proposals.approve(ctx, p1)
    proposals.reject(ctx, p2)
    # Rejection keeps the payload, so the twin still holds the text before the forget.
    assert present(raw_bytes(ingatan_home, "tokoku"), [MARK])

    facts.forget(ctx, fact_id, by_user=True)

    for proposal_id in (p1, p2):
        row = ctx.business.execute(
            "SELECT payload FROM proposals WHERE id = ?", (proposal_id,)
        ).fetchone()
        assert row["payload"] == "{}"
        entries = ctx.business.execute(
            "SELECT change FROM log WHERE fact_id = ?", (proposal_id,)
        ).fetchall()
        assert entries
        assert all(e["change"] is None for e in entries)
    ctx.close()
    assert present(raw_bytes(ingatan_home, "tokoku"), [MARK]) == []
    assert present(raw_bytes(ingatan_home, "global"), [MARK]) == []


def test_forget_rejects_and_empties_a_pending_twin(
    make_ctx: MakeContext, ingatan_home: Path
) -> None:
    ctx, p1, p2 = _two_same_text_proposals(make_ctx, f"Kode gudang {MARK} ada di rak belakang")
    fact_id = proposals.approve(ctx, p1)

    facts.forget(ctx, fact_id, by_user=True)

    assert proposals.pending_count(ctx) == 0
    row = ctx.business.execute("SELECT status FROM proposals WHERE id = ?", (p2,)).fetchone()
    assert row["status"] == "rejected"
    ctx.close()
    assert present(raw_bytes(ingatan_home, "tokoku"), [MARK]) == []


def test_forget_leaves_a_proposal_with_other_text_alone(make_ctx: MakeContext) -> None:
    ctx, p1, _ = _two_same_text_proposals(make_ctx, f"Kode gudang {MARK} ada di rak belakang")
    other = facts.remember(ctx, "Jam buka toko 09.00", keywords=["jam"], tier="business")
    assert other.proposal_id
    fact_id = proposals.approve(ctx, p1)

    facts.forget(ctx, fact_id, by_user=True)

    row = ctx.business.execute(
        "SELECT payload, status FROM proposals WHERE id = ?", (other.proposal_id,)
    ).fetchone()
    assert "Jam buka" in row["payload"]
    assert row["status"] == "pending"


def test_an_agent_forget_only_scrubs_its_own_same_text_proposals(
    make_ctx: MakeContext, ingatan_home: Path
) -> None:
    mine = make_ctx(require_approval=True)
    theirs = make_ctx(agent="hermes", require_approval=True)
    text = f"Kode gudang {MARK} ada di rak belakang"
    fact_id = facts.remember(mine, text, keywords=["gudang"]).fact_id
    assert fact_id is not None
    own = facts.remember(mine, text, keywords=["gudang"], tier="business").proposal_id
    foreign = facts.remember(theirs, text, keywords=["gudang"], tier="business").proposal_id
    assert own and foreign

    facts.forget(mine, fact_id)

    rows = {
        r["id"]: r["payload"]
        for r in mine.business.execute("SELECT id, payload FROM proposals").fetchall()
    }
    assert rows[own] == "{}"
    assert MARK in rows[foreign]


def test_forget_reports_same_text_facts_that_remain(ctx: Context) -> None:
    text = f"Kode gudang {MARK} ada di rak belakang"
    private = facts.remember(ctx, text, keywords=["gudang"], tier="agent").fact_id
    shared = facts.remember(ctx, text, keywords=["gudang"], tier="business").fact_id
    assert private and shared and private != shared

    result = facts.forget(ctx, shared, by_user=True)

    assert result is not None
    assert result.same_text_facts == (private,)


def test_forget_reports_nothing_when_no_twin_is_left(ctx: Context) -> None:
    fact_id = facts.remember(ctx, f"Kode {MARK}", keywords=["kode"]).fact_id
    assert fact_id is not None
    result = facts.forget(ctx, fact_id)
    assert result is not None
    assert result.same_text_facts == ()


def test_the_report_leaves_out_facts_the_caller_cannot_see(make_ctx: MakeContext) -> None:
    mine = make_ctx()
    other = make_ctx(agent="hermes")
    text = f"Kode gudang {MARK} ada di rak belakang"
    secret = facts.remember(other, text, keywords=["gudang"], tier="agent").fact_id
    shared = facts.remember(mine, text, keywords=["gudang"], tier="business").fact_id
    assert secret and shared

    result = facts.forget(mine, shared, by_user=True)

    assert result is not None
    assert result.same_text_facts == ()


def test_forget_is_one_unit_when_the_fact_cannot_be_deleted(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    forget_module = importlib.import_module("ingatan.facts.forget")
    first = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    second = facts.remember(
        ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"]
    )
    assert first.fact_id and second.fact_id
    assert ctx.business.execute("SELECT count(*) FROM conflicts").fetchone()[0] == 1

    def boom(conn: sqlite3.Connection, fact_id: str) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(forget_module.audit, "scrub", boom)
    with pytest.raises(sqlite3.OperationalError):
        facts.forget(ctx, first.fact_id)

    # Nothing was half done: the fact, its conflict pair and its log are all still there.
    assert ctx.business.execute("SELECT count(*) FROM conflicts").fetchone()[0] == 1
    assert (
        ctx.business.execute(
            "SELECT count(*) FROM facts WHERE id = ?", (first.fact_id,)
        ).fetchone()[0]
        == 1
    )
    assert not ctx.business.in_transaction
    assert not ctx.glob.in_transaction


def test_an_approved_twin_whose_fact_is_alive_is_left_intact(make_ctx: MakeContext) -> None:
    from ingatan import audit

    first = make_ctx(require_approval=True)
    second = make_ctx(agent="hermes", require_approval=True)
    text = f"Kode gudang {MARK} ada di rak belakang"
    p1 = facts.remember(first, text, entities=["rak"], tier="business").proposal_id
    p2 = facts.remember(second, text, entities=["rak", "gudang"], tier="business").proposal_id
    assert p1 and p2
    f1 = proposals.approve(first, p1)
    f2 = proposals.approve(first, p2)
    assert f1 != f2

    result = facts.forget(first, f1, by_user=True)

    # f2 still holds the text, so its proposal keeps its payload...
    row = first.business.execute("SELECT payload FROM proposals WHERE id = ?", (p2,)).fetchone()
    assert MARK in row["payload"]
    assert result.same_text_facts == (f2,)
    # ... and undoing f2's approval puts it back to pending and it can be approved again.
    approval = next(e for e in audit.entries(first, fact_id=f2) if e.op == "approve")
    audit.undo(first, approval.id)
    assert [p.id for p in proposals.pending(first)] == [p2]
    assert proposals.approve(first, p2)
