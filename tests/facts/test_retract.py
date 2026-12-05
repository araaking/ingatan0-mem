"""Retraction: "this was recorded, and it was never true" (docs/RETRACTION.md)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ingatan import audit, brief, episodes, facts, proposals, search
from ingatan.errors import NotFoundError, ValidationError
from ingatan.scope import Context

MakeContext = Callable[..., Context]

WRONG = "Harga grosir kopi susu literan Rp 85.000 per botol"
RIGHT = "Harga grosir kopi susu literan Rp 58.000 per botol"
REASON = "Pemilik bilang daftar harga PDF bulan lalu salah cetak"
SHARED: dict[str, Any] = {"entities": ["kopi susu"], "keywords": ["harga", "grosir"]}


def rem(ctx: Context, text: str = WRONG, tier: str = "business", **kw: Any) -> str:
    result = facts.remember(ctx, text, tier=tier, **{**SHARED, **kw})
    if result.proposal_id is not None:
        return proposals.approve(ctx, result.proposal_id)
    assert result.fact_id is not None, result.message
    return result.fact_id


def row(ctx: Context, fact_id: str) -> Any:
    for conn in ctx.connections():
        found = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if found is not None:
            return found
    raise AssertionError(fact_id)


def statuses(ctx: Context, query: str, **kw: Any) -> dict[str, str]:
    return {h.id: h.status for h in search.recall(ctx, query, touch=False, **kw).facts}


# ---- retract itself ------------------------------------------------------------------


def test_retract_closes_the_fact_sets_both_columns_resolves_pairs_and_logs_once(
    ctx: Context, frozen_clock: Any
) -> None:
    wrong = rem(ctx)
    other = rem(ctx, RIGHT)
    pair = ctx.business.execute("SELECT id FROM conflicts WHERE resolved_at IS NULL").fetchone()
    assert pair is not None
    frozen_clock.advance(hours=1)

    result = facts.retract(ctx, wrong, REASON)

    assert result.retracted and result.proposal_id is None
    stored = row(ctx, wrong)
    assert stored["valid_to"] == stored["retracted_at"] == "2026-11-11T10:00:00Z"
    assert stored["retract_reason"] == REASON
    resolved = ctx.business.execute(
        "SELECT resolved_at, resolution FROM conflicts WHERE id = ?", (pair["id"],)
    ).fetchone()
    assert tuple(resolved) == ("2026-11-11T10:00:00Z", "retract")
    entries = [e for e in audit.entries(ctx, fact_id=wrong) if e.op == "retract"]
    assert len(entries) == 1 and entries[0].change is not None
    assert entries[0].change["before"]["valid_to"] is None
    assert entries[0].change["after"]["retract_reason"] == REASON
    assert entries[0].change["after"]["resolved_conflicts"] == [pair["id"]]
    assert row(ctx, other)["valid_to"] is None


@pytest.mark.parametrize("reason", ["", "   ", "\x1b\x00"])
def test_retract_needs_a_reason(ctx: Context, reason: str) -> None:
    wrong = rem(ctx)
    with pytest.raises(ValidationError, match="reason"):
        facts.retract(ctx, wrong, reason)
    assert row(ctx, wrong)["retracted_at"] is None


def test_retract_refuses_a_reason_over_the_limit_and_a_missing_fact(ctx: Context) -> None:
    wrong = rem(ctx)
    with pytest.raises(ValidationError, match="too long"):
        facts.retract(ctx, wrong, "x" * 2001)
    with pytest.raises(NotFoundError):
        facts.retract(ctx, "f_000000000000", "x" * 50_000)


def test_a_closed_fact_cannot_be_retracted_twice(ctx: Context) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    with pytest.raises(ValidationError, match="already closed"):
        facts.retract(ctx, wrong, REASON)
    assert len([e for e in audit.entries(ctx, fact_id=wrong) if e.op == "retract"]) == 1


def test_the_reason_is_cleaned_of_control_characters(ctx: Context) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, "salah\r\x1b[2K cetak‮")
    assert row(ctx, wrong)["retract_reason"] == "salah\n[2K cetak"


def test_another_agents_private_fact_cannot_be_retracted(make_ctx: MakeContext) -> None:
    owner = make_ctx(agent="agent-a")
    other = make_ctx(agent="agent-b")
    private = rem(owner, tier="agent")
    with pytest.raises(NotFoundError):
        facts.retract(other, private, REASON)


# ---- a later remember of the same statement ----------------------------------------------


def test_remember_of_the_same_statement_is_answered_and_not_saved(
    ctx: Context, frozen_clock: Any
) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    frozen_clock.advance(days=7)
    before = ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0]

    result = facts.remember(
        ctx,
        "harga grosir kopi SUSU literan rp 85.000 per botol.",
        **{**SHARED, "tier": "business", "entities": ["Kopi Susu"]},
    )

    assert result.fact_id is None and result.proposal_id is None
    assert result.similar == [{"id": wrong, "text": WRONG, "status": "retracted"}]
    assert result.message.startswith("Not saved.")
    assert "withdrawn on 2026-11-11" in result.message and REASON in result.message
    assert wrong in result.message
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == before


@pytest.mark.parametrize(
    "entities",
    [[], ["kopi susu", "botol"], ["botol"]],
)
def test_retracted_statement_is_blocked_even_with_different_or_empty_entities(
    ctx: Context, entities: list[str]
) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    result = facts.remember(ctx, WRONG, tier="business", entities=entities, keywords=["harga"])
    assert result.fact_id is None and result.proposal_id is None
    assert result.similar[0]["id"] == wrong


@pytest.mark.parametrize(
    "change",
    [
        {"text": RIGHT},
        {"tier": "agent"},
        {"tier": "global"},
        {"category": "rule"},
    ],
)
def test_a_changed_value_other_entities_tier_or_category_is_saved(
    ctx: Context, change: dict[str, Any]
) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    args: dict[str, Any] = {**SHARED, "tier": "business", **change}
    text = args.pop("text", WRONG)
    result = facts.remember(ctx, text, **args)
    assert result.fact_id is not None, result.message


def test_a_proposal_of_the_same_statement_is_refused_too(approval_ctx: Context) -> None:
    wrong = rem(approval_ctx)
    facts.retract(approval_ctx, wrong, REASON, by_user=True)
    result = facts.remember(approval_ctx, WRONG, tier="business", as_proposal=True, **SHARED)
    assert result.fact_id is None and result.proposal_id is None
    assert proposals.pending(approval_ctx) == []


def test_a_retracted_business_fact_blocks_every_agent_of_the_business(
    make_ctx: MakeContext,
) -> None:
    first = make_ctx(agent="agent-a")
    second = make_ctx(agent="agent-b")
    wrong = rem(first)
    facts.retract(first, wrong, REASON)
    result = facts.remember(second, WRONG, tier="business", **SHARED)
    assert result.fact_id is None and result.similar[0]["id"] == wrong


def test_a_retracted_global_fact_blocks_the_global_tier_of_every_business(
    make_ctx: MakeContext,
) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    wrong = rem(toko_a, tier="global")
    facts.retract(toko_a, wrong, REASON)
    assert facts.remember(toko_b, WRONG, tier="global", **SHARED).fact_id is None
    assert facts.remember(toko_b, WRONG, tier="business", **SHARED).fact_id is not None


def test_a_retracted_business_fact_blocks_nothing_in_another_business(
    make_ctx: MakeContext,
) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    facts.retract(toko_a, rem(toko_a), REASON)
    result = facts.remember(toko_b, WRONG, tier="business", **SHARED)
    assert result.fact_id is not None and result.similar == []


def test_another_agents_retracted_private_fact_blocks_nothing_and_is_not_named(
    make_ctx: MakeContext,
) -> None:
    owner = make_ctx(agent="agent-a")
    other = make_ctx(agent="agent-b")
    private = rem(owner, tier="agent")
    facts.retract(owner, private, REASON)
    assert facts.remember(owner, WRONG, tier="agent", **SHARED).fact_id is None
    result = facts.remember(other, WRONG, tier="agent", **SHARED)
    assert result.fact_id is not None
    assert private not in result.message and private not in json.dumps(result.similar)
    assert REASON not in result.message


def test_a_refused_remember_marks_its_episode_read(ctx: Context) -> None:
    facts.retract(ctx, rem(ctx), REASON)
    episode = episodes.record(ctx, f"Kata PDF lama: {WRONG}", "Dicatat.")
    result = facts.remember(ctx, WRONG, tier="business", episode=episode, **SHARED)
    assert result.fact_id is None
    status = ctx.business.execute("SELECT status FROM episodes WHERE id = ?", (episode,))
    assert status.fetchone()["status"] == "processed"


def test_a_retraction_made_meanwhile_by_another_process_is_seen_under_the_lock(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import create

    other = make_ctx()  # its own connections, like a second process
    victim = rem(ctx)
    real_similar = create.similar_facts
    raced: list[bool] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        # Runs after the first look for a tombstone and before the write lock.
        if not raced:
            raced.append(True)
            facts.retract(other, victim, REASON)
        return real_similar(*args, **kwargs)

    monkeypatch.setattr(create, "similar_facts", similar_then_race)
    # `dedup=False`: no repeat check, so the remember goes on to save a new fact.
    result = facts.remember(ctx, WRONG, tier="business", dedup=False, **SHARED)
    assert raced
    assert result.fact_id is None and result.similar[0]["id"] == victim


# ---- where a retracted fact shows --------------------------------------------------------


def test_recall_shows_retracted_only_with_include_closed_and_brief_never(ctx: Context) -> None:
    wrong = rem(ctx)
    right = rem(ctx, RIGHT)
    facts.retract(ctx, wrong, REASON)
    assert wrong not in statuses(ctx, "harga grosir kopi susu")
    closed = statuses(ctx, "harga grosir kopi susu", include_closed=True)
    assert closed[wrong] == "retracted" and closed[right] == "valid"
    text = brief.build(ctx)
    assert wrong not in text and "85.000" not in text


def test_the_reason_is_in_history_and_not_in_recall(ctx: Context) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    ops = [
        (e.op, (e.change or {}).get("after", {}).get("retract_reason"))
        for e in facts.history(ctx, wrong)
    ]
    assert ops == [("create", None), ("retract", REASON)]
    hits = search.recall(ctx, "harga grosir kopi susu", include_closed=True, touch=False).facts
    assert all(REASON not in json.dumps(h.__dict__, default=str) for h in hits)
    assert [e.id for e in facts.history(ctx, "kopi susu")]  # by entity, too


def test_time_travel_recall_never_shows_a_retracted_fact_as_valid(
    ctx: Context, frozen_clock: Any
) -> None:
    wrong = rem(ctx)
    frozen_clock.advance(days=2)
    facts.retract(ctx, wrong, REASON)
    as_of = "2026-11-12"
    found = statuses(ctx, "harga grosir kopi susu", as_of=as_of)
    assert wrong not in found


# ---- undo, and what is not a retraction ------------------------------------------------


def test_undo_of_a_retract_reopens_the_fact_and_its_pairs(ctx: Context) -> None:
    wrong = rem(ctx)
    rem(ctx, RIGHT)
    pair_id = ctx.business.execute("SELECT id FROM conflicts").fetchone()["id"]
    facts.retract(ctx, wrong, REASON)
    entry = next(e for e in audit.entries(ctx, fact_id=wrong) if e.op == "retract")

    audit.undo(ctx, entry.id)

    stored = row(ctx, wrong)
    assert (stored["valid_to"], stored["retracted_at"], stored["retract_reason"]) == (
        None,
        None,
        None,
    )
    reopened = ctx.business.execute("SELECT resolved_at FROM conflicts WHERE id = ?", (pair_id,))
    assert reopened.fetchone()["resolved_at"] is None
    again = facts.remember(ctx, WRONG, tier="business", **SHARED)
    assert again.fact_id == wrong and "Already remembered" in again.message
    with pytest.raises(ValidationError, match="already undone"):
        audit.undo(ctx, entry.id)


def test_undo_of_a_create_is_not_a_retraction(ctx: Context) -> None:
    wrong = rem(ctx)
    create = next(e for e in audit.entries(ctx, fact_id=wrong) if e.op == "create")
    audit.undo(ctx, create.id)
    again = facts.remember(ctx, WRONG, tier="business", **SHARED)
    assert again.fact_id is not None and again.fact_id != wrong


def test_a_retracted_fact_blocks_the_undo_of_its_create(ctx: Context) -> None:
    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON)
    create = next(e for e in audit.entries(ctx, fact_id=wrong) if e.op == "create")
    with pytest.raises(ValidationError, match="later entries"):
        audit.undo(ctx, create.id)


# ---- forget leaves no tombstone --------------------------------------------------------


def _raw(home: Path, name: str) -> bytes:
    blob = b""
    for suffix in ("", "-wal", "-shm"):
        path = home / f"{name}.db{suffix}"
        if path.exists():
            blob += path.read_bytes()
    return blob


def _present(blob: bytes, marker: str) -> bool:
    return any(
        enc in blob
        for enc in (marker.encode("utf-8"), marker.encode("utf-16-le"), marker.encode("utf-16-be"))
    )


@pytest.mark.parametrize("queued", [False, True])
def test_forget_of_a_retracted_fact_leaves_no_byte_of_text_or_reason(
    make_ctx: MakeContext, ingatan_home: Path, queued: bool
) -> None:
    text_mark, reason_mark = "zzharganyasalahzz", "zzalasantarikzz"
    user = make_ctx(require_approval=queued)
    fact_id = rem(user, f"Harga {text_mark} Rp 85.000")
    if queued:
        agent = make_ctx(agent="kasir", require_approval=True)
        queued_result = facts.retract(agent, fact_id, f"salah cetak {reason_mark}")
        assert queued_result.proposal_id is not None
        proposals.approve(user, queued_result.proposal_id)
    else:
        facts.retract(user, fact_id, f"salah cetak {reason_mark}")
    assert row(user, fact_id)["retracted_at"] is not None
    blob = _raw(ingatan_home, "tokoku")
    assert _present(blob, text_mark) and _present(blob, reason_mark)  # the test guards itself

    facts.forget(user, fact_id, by_user=True)

    for name in ("tokoku", "global"):
        blob = _raw(ingatan_home, name)
        assert not _present(blob, text_mark), name
        assert not _present(blob, reason_mark), name
    again = facts.remember(user, f"Harga {text_mark} Rp 85.000", tier="business", **SHARED)
    assert again.message.startswith(("Saved as", "Proposal")), again.message


# ---- approval mode: an agent's retraction of a shared fact waits for the user -----------


def test_in_approval_mode_an_agent_queues_the_retraction_of_a_shared_fact(
    approval_ctx: Context,
) -> None:
    wrong = rem(approval_ctx)
    result = facts.retract(approval_ctx, wrong, REASON)
    assert not result.retracted and result.proposal_id is not None
    assert row(approval_ctx, wrong)["pending_proposal"] == result.proposal_id
    assert statuses(approval_ctx, "harga grosir kopi susu")[wrong].startswith("check first")
    assert row(approval_ctx, wrong)["retracted_at"] is None

    assert proposals.approve(approval_ctx, result.proposal_id) == wrong

    stored = row(approval_ctx, wrong)
    assert stored["retracted_at"] is not None and stored["retract_reason"] == REASON
    assert stored["pending_proposal"] is None
    entry = next(e for e in audit.entries(approval_ctx, fact_id=wrong) if e.op == "retract")
    assert entry.change is not None and entry.change["after"]["proposal_id"] == result.proposal_id


def test_an_agent_retracts_its_own_agent_fact_at_once_in_approval_mode(
    approval_ctx: Context,
) -> None:
    mine = rem(approval_ctx, tier="agent")
    assert facts.retract(approval_ctx, mine, REASON).retracted


def test_the_user_retracts_a_shared_fact_at_once_in_approval_mode(approval_ctx: Context) -> None:
    wrong = rem(approval_ctx)
    result = facts.retract(approval_ctx, wrong, REASON, by_user=True)
    assert result.retracted and proposals.pending(approval_ctx) == []


def test_a_rejected_retraction_leaves_the_fact_open(approval_ctx: Context) -> None:
    wrong = rem(approval_ctx)
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    assert pid is not None
    proposals.reject(approval_ctx, pid)
    stored = row(approval_ctx, wrong)
    assert stored["valid_to"] is None and stored["pending_proposal"] is None
    assert statuses(approval_ctx, "harga grosir kopi susu")[wrong] == "valid"


def test_a_queued_retraction_blocks_a_second_change_and_vice_versa(
    approval_ctx: Context,
) -> None:
    wrong = rem(approval_ctx)
    replacement = rem(approval_ctx, RIGHT, tier="agent")
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    with pytest.raises(ValidationError, match=f"waiting for approval \\({pid}\\)"):
        facts.supersede(approval_ctx, wrong, replacement)
    with pytest.raises(ValidationError, match="waiting for approval"):
        facts.retract(approval_ctx, wrong, REASON)
    other = rem(approval_ctx, "Harga eceran kopi susu literan Rp 90.000 per botol")
    waiting = facts.supersede(approval_ctx, other, replacement).proposal_id
    with pytest.raises(ValidationError, match=f"waiting for approval \\({waiting}\\)"):
        facts.retract(approval_ctx, other, REASON)


def test_a_queued_retraction_of_a_fact_closed_meanwhile_is_refused(
    approval_ctx: Context,
) -> None:
    wrong = rem(approval_ctx)
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    assert pid is not None
    facts.retract(approval_ctx, wrong, "langsung oleh pengguna", by_user=True)
    with pytest.raises(ValidationError, match="already closed"):
        proposals.approve(approval_ctx, pid)
    assert [p.id for p in proposals.pending(approval_ctx)] == [pid]


def test_a_queued_retraction_is_approved_once_even_by_two_processes(
    make_ctx: MakeContext, approval_ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = make_ctx(require_approval=True)
    wrong = rem(approval_ctx)
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    assert pid is not None
    raced: list[bool] = []
    # The other process commits before this one takes the write lock.
    real_transaction = proposals.transaction

    def race_then_lock(conn: Any) -> Any:
        if not raced:
            raced.append(True)
            proposals.approve(other, pid)
        return real_transaction(conn)

    monkeypatch.setattr(proposals, "transaction", race_then_lock)
    with pytest.raises(ValidationError, match="already approved"):
        proposals.approve(approval_ctx, pid)
    assert len([e for e in audit.entries(approval_ctx, fact_id=wrong) if e.op == "retract"]) == 1


def test_undo_of_an_approved_retraction_puts_the_proposal_back(approval_ctx: Context) -> None:
    wrong = rem(approval_ctx)
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    assert pid is not None
    proposals.approve(approval_ctx, pid)
    entry = next(e for e in audit.entries(approval_ctx, fact_id=wrong) if e.op == "retract")
    audit.undo(approval_ctx, entry.id)
    stored = row(approval_ctx, wrong)
    assert stored["valid_to"] is None and stored["retracted_at"] is None
    assert stored["pending_proposal"] == pid
    assert [p.id for p in proposals.pending(approval_ctx)] == [pid]
    proposals.reject(approval_ctx, pid)
    assert row(approval_ctx, wrong)["pending_proposal"] is None


def test_forget_of_a_fact_with_a_queued_retraction_rejects_and_empties_it(
    approval_ctx: Context,
) -> None:
    wrong = rem(approval_ctx)
    pid = facts.retract(approval_ctx, wrong, REASON).proposal_id
    facts.forget(approval_ctx, wrong, by_user=True)
    stored = approval_ctx.business.execute(
        "SELECT status, payload FROM proposals WHERE id = ?", (pid,)
    ).fetchone()
    assert tuple(stored) == ("rejected", "{}")
    entries = approval_ctx.business.execute(
        "SELECT change FROM log WHERE fact_id = ?", (pid,)
    ).fetchall()
    assert entries and all(e["change"] is None for e in entries)


# ---- a superseded statement is saved, with one sentence more ---------------------------


def test_remember_of_a_superseded_statement_is_saved_and_says_so(
    ctx: Context, frozen_clock: Any
) -> None:
    old = rem(ctx)
    new = rem(ctx, RIGHT)
    facts.supersede(ctx, old, new)
    frozen_clock.advance(days=3)
    result = facts.remember(ctx, WRONG, tier="business", **SHARED)
    assert result.fact_id is not None
    assert f"The same statement was replaced by {new} on 2026-11-11." in result.message


def test_a_fresh_statement_gets_no_replaced_note(ctx: Context) -> None:
    result = facts.remember(ctx, WRONG, tier="business", **SHARED)
    assert "replaced" not in result.message


@pytest.mark.parametrize("bad_ts", ["2099-01-01", "2099-01-01T00:00:00Z", "besok", ""])
def test_retract_rejects_future_or_malformed_retracted_at(
    ctx: Context, frozen_clock: Any, bad_ts: str
) -> None:
    from ingatan.db import transaction
    from ingatan.facts.retract import apply_retraction

    wrong = rem(ctx)
    with pytest.raises(ValidationError):
        facts.retract(ctx, wrong, REASON, retracted_at=bad_ts)
    assert row(ctx, wrong)["retracted_at"] is None

    with pytest.raises(ValidationError), transaction(ctx.business):
        apply_retraction(ctx, ctx.business, wrong, REASON, retracted_at=bad_ts)
    assert row(ctx, wrong)["retracted_at"] is None


def test_retract_normalizes_past_retracted_at_and_closes_fact(
    ctx: Context, frozen_clock: Any
) -> None:
    from ingatan.facts._util import is_closed

    wrong = rem(ctx)
    facts.retract(ctx, wrong, REASON, retracted_at="2026-05-01")
    stored = row(ctx, wrong)
    assert stored["retracted_at"] == "2026-05-01T00:00:00Z"
    assert stored["valid_to"] == "2026-05-01T00:00:00Z"
    assert is_closed(stored)
    assert wrong not in statuses(ctx, "harga grosir kopi susu")
    assert "85.000" not in brief.build(ctx)

    # Defence in depth: `is_closed` treats a non-null `retracted_at` as closed even alone.
    ctx.business.execute("UPDATE facts SET valid_to = NULL WHERE id = ?", (wrong,))
    assert is_closed(row(ctx, wrong))
