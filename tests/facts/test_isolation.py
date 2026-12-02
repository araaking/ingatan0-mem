from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ingatan import facts, search
from ingatan.errors import NotFoundError
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def snapshot(ctx: Context) -> list[Any]:
    out: list[Any] = []
    for conn in ctx.connections():
        for table in ("facts", "log", "conflicts", "proposals", "facts_fts"):
            out.append([tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY 1")])
    return out


@pytest.fixture
def two_agents(make_ctx: MakeContext) -> tuple[Context, Context, str, str]:
    a = make_ctx(agent="agent-a")
    b = make_ctx(agent="agent-b")
    secret = facts.remember(
        a, "Margin rahasia agen A", keywords=["margin"], entities=["Rahasia"]
    ).fact_id
    own = facts.remember(b, "Catatan milik agen B", keywords=["catatan"]).fact_id
    assert secret and own
    return a, b, secret, own


def test_agent_b_cannot_recall_agent_a_fact(
    two_agents: tuple[Context, Context, str, str],
) -> None:
    a, b, secret, _ = two_agents
    assert search.recall(b, "margin rahasia").facts == []
    assert [h.id for h in search.recall(a, "margin rahasia").facts] == [secret]


def test_agent_b_cannot_supersede_agent_a_fact_in_either_position(
    two_agents: tuple[Context, Context, str, str],
) -> None:
    _, b, secret, own = two_agents
    before = snapshot(b)
    with pytest.raises(NotFoundError):
        facts.supersede(b, secret, own)
    with pytest.raises(NotFoundError):
        facts.supersede(b, own, secret)
    assert snapshot(b) == before


def test_agent_b_cannot_confirm_agent_a_fact(
    two_agents: tuple[Context, Context, str, str],
) -> None:
    _, b, secret, _ = two_agents
    before = snapshot(b)
    with pytest.raises(NotFoundError):
        facts.confirm(b, secret, "saya yakin")
    assert snapshot(b) == before


@pytest.mark.parametrize("by_user", [False, True])
def test_agent_b_cannot_forget_agent_a_fact(
    two_agents: tuple[Context, Context, str, str], by_user: bool
) -> None:
    a, b, secret, _ = two_agents
    before = snapshot(b)
    with pytest.raises(NotFoundError):
        facts.forget(b, secret, by_user=by_user)
    assert snapshot(b) == before
    assert [h.id for h in search.recall(a, "margin").facts] == [secret]


def test_agent_b_cannot_see_the_history_of_agent_a_fact(
    two_agents: tuple[Context, Context, str, str],
) -> None:
    a, b, secret, _ = two_agents
    with pytest.raises(NotFoundError):
        facts.history(b, secret)
    assert facts.history(b, "Rahasia") == []  # by entity: nothing visible
    assert [e.op for e in facts.history(a, secret)] == ["create"]
    assert [e.op for e in facts.history(a, "rahasia")] == ["create"]


def test_agent_b_cannot_see_the_forget_entry_of_agent_a_fact(
    two_agents: tuple[Context, Context, str, str],
) -> None:
    a, b, secret, _ = two_agents
    facts.forget(a, secret)
    with pytest.raises(NotFoundError):
        facts.history(b, secret)


def test_a_conflict_with_another_agents_fact_is_not_revealed(
    make_ctx: MakeContext,
) -> None:
    a = make_ctx(agent="agent-a")
    b = make_ctx(agent="agent-b")
    shared_res = facts.remember(
        a, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"], tier="business"
    )
    assert shared_res.fact_id
    shared = shared_res.fact_id
    facts.remember(a, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"])
    assert search.recall(a, "supplier Budi").facts[0].status == "possible conflict"
    # Agent B sees the shared fact, but not that a private fact of A disagrees with it.
    seen = search.recall(b, "supplier Budi").facts
    assert [(h.id, h.status) for h in seen] == [(shared, "valid")]


def test_business_x_cannot_touch_business_y_by_id(make_ctx: MakeContext) -> None:
    x = make_ctx(business="usaha-x")
    y = make_ctx(business="usaha-y")
    fid = facts.remember(y, "Data Y", keywords=["data"]).fact_id
    biz = facts.remember(y, "Aturan Y", keywords=["aturan"], tier="business").fact_id
    assert biz
    mine = facts.remember(x, "Data X", keywords=["data"]).fact_id
    assert fid and mine
    before = snapshot(x)
    for target in (fid, biz):
        with pytest.raises(NotFoundError):
            facts.supersede(x, target, mine)
        with pytest.raises(NotFoundError):
            facts.confirm(x, target, "ok")
        with pytest.raises(NotFoundError):
            facts.forget(x, target, by_user=True)
        with pytest.raises(NotFoundError):
            facts.history(x, target)
    assert snapshot(x) == before


def test_approval_never_pairs_a_shared_fact_with_another_agents_private_fact(
    make_ctx: MakeContext,
) -> None:
    from ingatan import audit, proposals

    writer = make_ctx(agent="agent-a", require_approval=True)
    user = make_ctx(agent="agent-b", require_approval=True)
    private = facts.remember(
        writer, "Ongkir ke Bandung Rp 15.000", keywords=["ongkir"], entities=["Bandung"]
    ).fact_id
    pid = facts.remember(
        writer,
        "Ongkir ke Bandung Rp 18.000",
        keywords=["ongkir"],
        entities=["Bandung"],
        tier="business",
    ).proposal_id
    assert private is not None and pid is not None
    stored = writer.business.execute("SELECT similar FROM proposals WHERE id = ?", (pid,))
    assert private in stored.fetchone()["similar"]  # the writer saw its own note as similar

    fact_id = proposals.approve(user, pid)  # decided by someone who cannot see that note

    pairs = user.business.execute("SELECT fact_a, fact_b FROM conflicts").fetchall()
    assert [tuple(p) for p in pairs] == []
    entry = next(e for e in audit.entries(user, fact_id=fact_id) if e.op == "approve")
    assert entry.change is not None and private not in str(entry.change)
