from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from ingatan import audit, facts, proposals, search
from ingatan.errors import NotFoundError, ValidationError
from ingatan.scope import Context

MakeContext = Callable[..., Context]


@pytest.fixture
def ctx(make_ctx: MakeContext) -> Context:
    """Proposal queue tests exercise the opt-in `require_approval=True` workflow."""
    return make_ctx(require_approval=True)


def propose(ctx: Context, text: str, tier: str = "business", **kw: Any) -> str:
    result = facts.remember(ctx, text, keywords=kw.pop("keywords", ["x"]), tier=tier, **kw)
    assert result.proposal_id is not None
    return result.proposal_id


def row(ctx: Context, fact_id: str) -> Any:
    for conn in ctx.connections():
        found = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if found is not None:
            return found
    raise AssertionError(fact_id)


def count(conn: Any, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# ---- the queue (FR-21, FR-23, FR-26) ------------------------------------------------


def test_business_remember_returns_a_proposal_id_and_creates_no_fact(ctx: Context) -> None:
    result = facts.remember(ctx, "Retur maksimal 7 hari", keywords=["retur"], tier="business")
    assert result.proposal_id and result.fact_id is None
    assert count(ctx.business, "facts") == 0 and count(ctx.glob, "facts") == 0
    assert search.recall(ctx, "retur").facts == []


def test_pending_text_is_never_returned_by_recall(ctx: Context) -> None:
    propose(ctx, "Teks rahasia zzusulanzz", keywords=["zzusulanzz"])
    propose(ctx, "Teks global zzusulanzz", "global", keywords=["zzusulanzz"])
    for query in ("zzusulanzz", "Teks rahasia", "global"):
        result = search.recall(ctx, query, include_closed=True)
        assert result.facts == [] and result.notes == []


def test_pending_lists_both_files_oldest_first_with_the_writing_agent(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    a = make_ctx(agent="agent-a", require_approval=True)
    b = make_ctx(agent="agent-b", require_approval=True)
    first = propose(a, "Satu", "global")
    frozen_clock.advance(minutes=1)
    second = propose(b, "Dua", "business")
    frozen_clock.advance(minutes=1)
    third = propose(a, "Tiga", "business")
    queue = proposals.pending(a)
    assert [p.id for p in queue] == [first, second, third]
    assert [(p.tier, p.agent, p.text, p.status) for p in queue] == [
        ("global", "agent-a", "Satu", "pending"),
        ("business", "agent-b", "Dua", "pending"),
        ("business", "agent-a", "Tiga", "pending"),
    ]
    assert queue[0].created_at == "2026-11-11T09:00:00Z"
    assert proposals.pending_count(a) == 3 == proposals.pending_count(b)


def test_pending_count_drops_when_a_proposal_is_decided(ctx: Context) -> None:
    one = propose(ctx, "Satu")
    two = propose(ctx, "Dua", "global")
    assert proposals.pending_count(ctx) == 2
    proposals.approve(ctx, one)
    assert proposals.pending_count(ctx) == 1
    proposals.reject(ctx, two)
    assert proposals.pending_count(ctx) == 0 and proposals.pending(ctx) == []


def test_business_x_does_not_see_the_pending_proposals_of_business_y(
    make_ctx: MakeContext,
) -> None:
    x = make_ctx(business="usaha-x", require_approval=True)
    y = make_ctx(business="usaha-y", require_approval=True)
    propose(y, "Usulan Y")
    assert proposals.pending(x) == [] and proposals.pending_count(x) == 0


# ---- approve (FR-24) ----------------------------------------------------------------


@pytest.mark.parametrize(("tier", "file"), [("business", "business"), ("global", "glob")])
def test_approve_creates_the_fact_in_the_requested_tier(
    make_ctx: MakeContext, frozen_clock: Any, tier: str, file: str
) -> None:
    writer = make_ctx(agent="agent-a", require_approval=True)
    user = make_ctx(agent="owner", require_approval=True)
    pid = propose(
        writer,
        "Aturan retur 7 hari",
        tier,
        keywords=["retur"],
        entities=["Retur"],
        kind="stable",
    )
    frozen_clock.advance(days=2)
    fact_id = proposals.approve(user, pid)
    created = row(user, fact_id)
    conn = getattr(user, file)
    assert conn.execute("SELECT count(*) FROM facts WHERE id = ?", (fact_id,)).fetchone()[0] == 1
    assert created["tier"] == tier
    assert created["agent"] == "agent-a"
    assert json.loads(created["source"])["agent"] == "agent-a"
    assert created["valid_from"] == "2026-11-13T09:00:00Z"
    assert json.loads(created["entities"]) == ["Retur"] and created["kind"] == "stable"
    assert [h.id for h in search.recall(writer, "retur").facts] == [fact_id]
    decided = conn.execute("SELECT * FROM proposals WHERE id = ?", (pid,)).fetchone()
    assert (decided["status"], decided["fact_id"]) == ("approved", fact_id)
    assert decided["decided_at"] == "2026-11-13T09:00:00Z"


def test_approved_volatile_fact_gets_its_review_date_from_the_approval(
    ctx: Context, frozen_clock: Any
) -> None:
    pid = propose(ctx, "Harga bahan 50 ribu", keywords=["harga"])
    frozen_clock.advance(days=5)
    fact_id = proposals.approve(ctx, pid)
    created = row(ctx, fact_id)
    assert created["kind"] == "volatile" and created["review_interval_days"] == 30
    assert created["review_after"] == "2026-12-16T09:00:00Z"  # approval day + 30


def test_approve_logs_the_proposal_id_the_created_fact_and_what_was_closed(
    ctx: Context,
) -> None:
    old_prop = propose(ctx, "Jam buka 09.00", keywords=["jam"])
    old = proposals.approve(ctx, old_prop)
    mine = facts.remember(ctx, "Jam buka 08.00", keywords=["jam"]).fact_id
    assert mine
    queued = facts.supersede(ctx, old, mine)
    new = proposals.approve(ctx, queued.proposal_id or "")
    entry = next(e for e in audit.entries(ctx, fact_id=new) if e.op == "approve")
    assert (entry.tier, entry.owner, entry.agent) == ("business", "claude-code", "claude-code")
    assert entry.change is not None and entry.change["before"] is None
    after = entry.change["after"]
    assert after["proposal_id"] == queued.proposal_id
    assert after["id"] == new and after["text"] == "Jam buka 08.00"
    assert after["keywords"] == ["jam"] and after["tier"] == "business"
    assert after["closed"]["fact_id"] == old
    assert after["closed"]["before"] == {
        "valid_to": None,
        "superseded_by": None,
        "pending_proposal": queued.proposal_id,
    }
    assert after["closed"]["after"]["superseded_by"] == new
    assert after["closed"]["after"]["pending_proposal"] is None
    assert after["affects"] == [old]


def test_approve_closes_the_superseded_fact_and_clears_check_first(ctx: Context) -> None:
    old = proposals.approve(ctx, propose(ctx, "Jam buka 09.00", keywords=["jam"]))
    mine = facts.remember(ctx, "Jam buka 08.00", keywords=["jam"]).fact_id
    assert mine
    queued = facts.supersede(ctx, old, mine)
    assert {h.id: h.status for h in search.recall(ctx, "jam buka").facts}[old] == "check first"
    new = proposals.approve(ctx, queued.proposal_id or "")
    closed = row(ctx, old)
    assert closed["superseded_by"] == new and closed["valid_to"] is not None
    assert closed["pending_proposal"] is None
    visible = {h.id: h.status for h in search.recall(ctx, "jam buka").facts}
    assert old not in visible and visible[new] in ("valid", "possible conflict")
    everything = {h.id: h.status for h in search.recall(ctx, "jam buka", include_closed=True).facts}
    assert everything[old] == "superseded"


def test_approve_closes_a_global_fact_in_the_global_file(ctx: Context) -> None:
    old = proposals.approve(ctx, propose(ctx, "Pemilik di Medan", "global", keywords=["pemilik"]))
    queued = facts.supersede(
        ctx, old, propose(ctx, "Pemilik di Bandung", "global", keywords=["pemilik"])
    )
    new = proposals.approve(ctx, queued.proposal_id or "")
    assert (
        ctx.glob.execute("SELECT superseded_by FROM facts WHERE id = ?", (old,)).fetchone()[0]
        == new
    )
    assert count(ctx.business, "facts") == 0


def test_approve_records_conflict_pairs_from_the_similar_list(ctx: Context) -> None:
    mine = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    ).fact_id
    pid = propose(ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"])
    new = proposals.approve(ctx, pid)
    pair = ctx.business.execute("SELECT * FROM conflicts").fetchall()
    assert len(pair) == 1 and {pair[0]["fact_a"], pair[0]["fact_b"]} == {mine, new}
    assert {h.status for h in search.recall(ctx, "supplier Budi").facts} == {"possible conflict"}


def test_approve_skips_similar_facts_that_no_longer_exist(ctx: Context) -> None:
    mine = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    ).fact_id
    assert mine
    pid = propose(ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"])
    facts.forget(ctx, mine)
    proposals.approve(ctx, pid)
    assert count(ctx.business, "conflicts") == 0


def test_approve_unknown_or_decided_proposals_fail(ctx: Context) -> None:
    with pytest.raises(NotFoundError):
        proposals.approve(ctx, "p_000000000000")
    pid = propose(ctx, "Satu")
    proposals.approve(ctx, pid)
    facts_before = count(ctx.business, "facts")
    log_before = count(ctx.business, "log")
    with pytest.raises(ValidationError, match="already approved"):
        proposals.approve(ctx, pid)
    with pytest.raises(ValidationError, match="already approved"):
        proposals.reject(ctx, pid)
    assert count(ctx.business, "facts") == facts_before
    assert count(ctx.business, "log") == log_before


def test_approve_does_not_close_a_target_that_was_closed_meanwhile(ctx: Context) -> None:
    old = proposals.approve(ctx, propose(ctx, "Jam buka 09.00", keywords=["jam"]))
    mine = facts.remember(ctx, "Jam buka 08.00", keywords=["jam"]).fact_id
    assert mine
    queued = facts.supersede(ctx, old, mine)
    facts.forget(ctx, old, by_user=True)  # the target is gone before the user decides
    new = proposals.approve(ctx, queued.proposal_id or "")
    assert row(ctx, new)["valid_to"] is None


# ---- reject (FR-25) -----------------------------------------------------------------


def test_reject_creates_no_fact_and_logs_it(ctx: Context) -> None:
    pid = propose(ctx, "Usulan ditolak")
    proposals.reject(ctx, pid)
    assert count(ctx.business, "facts") == 0
    assert search.recall(ctx, "usulan").facts == []
    stored = ctx.business.execute("SELECT status, decided_at FROM proposals").fetchone()
    assert stored["status"] == "rejected" and stored["decided_at"] is not None
    ops = [e.op for e in audit.entries(ctx, fact_id=pid)]
    assert ops == ["propose", "reject"]


def test_reject_clears_the_pending_mark_on_the_fact_it_wanted_to_replace(ctx: Context) -> None:
    old = proposals.approve(ctx, propose(ctx, "Jam buka 09.00", keywords=["jam"]))
    mine = facts.remember(ctx, "Jam buka 08.00", keywords=["jam"]).fact_id
    assert mine
    queued = facts.supersede(ctx, old, mine)
    assert row(ctx, old)["pending_proposal"] == queued.proposal_id
    proposals.reject(ctx, queued.proposal_id or "")
    after = row(ctx, old)
    assert after["pending_proposal"] is None and after["valid_to"] is None
    entry = audit.entries(ctx, fact_id=queued.proposal_id)[-1]
    assert entry.op == "reject" and entry.change is not None
    assert entry.change["after"]["affects"] == [old]
    assert "reject" in [e.op for e in facts.history(ctx, old)]
    # The old fact can be replaced again afterwards.
    again = facts.remember(ctx, "Jam buka 07.00", keywords=["jam"]).fact_id
    assert again and facts.supersede(ctx, old, again).closed is False


def test_reject_leaves_a_fact_with_another_pending_mark_alone(ctx: Context) -> None:
    old = proposals.approve(ctx, propose(ctx, "Jam buka 09.00", keywords=["jam"]))
    first = propose(ctx, "Jam buka 08.00", keywords=["jam"])
    facts.supersede(ctx, old, first)
    # Confirming cleared nothing here; a stray proposal pointing at old must not clear it.
    other = propose(ctx, "Jam buka 07.00", keywords=["jam"])
    ctx.business.execute("UPDATE proposals SET supersedes = ? WHERE id = ?", (old, other))
    proposals.reject(ctx, other)
    assert row(ctx, old)["pending_proposal"] == first


def test_reject_unknown_proposal_fails(ctx: Context) -> None:
    with pytest.raises(NotFoundError):
        proposals.reject(ctx, "p_000000000000")


# ---- relations that ride on a proposal ------------------------------------------------------


def edges(ctx: Context) -> list[tuple[str, str, str]]:
    return [
        (str(r["src_id"]), str(r["dst_id"]), str(r["relation"]))
        for r in ctx.business.execute("SELECT src_id, dst_id, relation FROM edges ORDER BY id")
    ]


def existing(make_ctx: MakeContext, text: str, **kw: Any) -> str:
    """A valid business fact, written without the approval queue."""
    result = facts.remember(make_ctx(), text, keywords=["x"], tier="business", **kw)
    assert result.fact_id is not None
    return result.fact_id


def test_links_are_kept_in_the_proposal_and_created_on_approval(
    ctx: Context, make_ctx: MakeContext
) -> None:
    supplier = existing(make_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"])
    gudang = existing(make_ctx, "Gudang utama ada di cabang dua.", entities=["gudang"])
    proposal_id = propose(
        ctx,
        "Toko-a mengantar gula tiap Senin ke gudang utama.",
        entities=["jadwal antar"],
        related_to=[supplier],
        part_of=[gudang],
    )
    assert edges(ctx) == []  # nothing is linked while it is only proposed
    (pending,) = proposals.pending(ctx)
    assert pending.payload["links"] == [
        {"to": supplier, "relation": "related_to"},
        {"to": gudang, "relation": "part_of"},
    ]
    fact_id = proposals.approve(ctx, proposal_id)
    assert edges(ctx) == [(fact_id, supplier, "related_to"), (fact_id, gudang, "part_of")]
    entry = next(e for e in audit.entries(ctx) if e.op == "approve")
    assert entry.change is not None
    assert entry.change["after"]["links"] == {
        "created": [[supplier, "related_to"], [gudang, "part_of"]],
        "skipped": [],
    }
    # The warehouse fact shares no word with the query: it is reached through the link alone.
    found = search.recall(ctx, "toko-a mengantar gula")
    assert gudang in {hit.id for hit in found.related}
    assert {supplier, gudang} <= {hit.id for hit in [*found.facts, *found.related]}


def test_link_to_a_fact_closed_or_forgotten_meanwhile_is_skipped(
    ctx: Context, make_ctx: MakeContext
) -> None:
    kept = existing(make_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"])
    closed = existing(make_ctx, "Gudang utama ada di cabang dua.", entities=["gudang"])
    gone = existing(make_ctx, "Kasir cabang dua dipegang Budi.", entities=["kasir"])
    proposal_id = propose(
        ctx,
        "Toko-a mengantar gula tiap Senin.",
        entities=["jadwal antar"],
        related_to=[kept, closed, gone],
    )
    direct = make_ctx()
    replacement = existing(make_ctx, "Gudang utama pindah ke cabang tiga.", entities=["gudang"])
    facts.supersede(direct, closed, replacement)
    facts.forget(direct, gone, by_user=True)

    fact_id = proposals.approve(ctx, proposal_id)  # approval itself must not fail
    assert edges(ctx) == [(fact_id, kept, "related_to")]
    entry = next(e for e in audit.entries(ctx) if e.op == "approve")
    assert entry.change is not None
    assert entry.change["after"]["links"]["skipped"] == [closed, gone]


def test_rejected_proposal_creates_no_edge(ctx: Context, make_ctx: MakeContext) -> None:
    supplier = existing(make_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"])
    proposal_id = propose(
        ctx, "Toko-a mengantar gula tiap Senin.", entities=["jadwal"], related_to=[supplier]
    )
    proposals.reject(ctx, proposal_id)
    assert edges(ctx) == []


def test_a_proposal_without_links_has_no_links_key(ctx: Context) -> None:
    propose(ctx, "Retur maksimal 7 hari.")
    (pending,) = proposals.pending(ctx)
    assert "links" not in pending.payload
    fact_id = proposals.approve(ctx, pending.id)
    entry = next(e for e in audit.entries(ctx) if e.op == "approve")
    assert entry.change is not None and "links" not in entry.change["after"]
    assert row(ctx, fact_id)["text"] == "Retur maksimal 7 hari."


# ---- a model-proposed link must not silence a conflict (final review) -----------------------

OLD_RATE = "Ongkir ke Bandung Rp 12.000 per kg."
NEW_RATE = "Ongkir ke Bandung Rp 15.000 per kg."


def test_a_model_proposed_link_does_not_silence_a_conflict(
    ctx: Context, make_ctx: MakeContext
) -> None:
    old = existing(make_ctx, OLD_RATE, entities=["ongkir Bandung"])
    result = facts.remember(
        ctx,
        NEW_RATE,
        keywords=["x"],
        entities=["ongkir Bandung"],
        tier="business",
        related_to=[old],
        source={"extracted_by": "ollama/local-model"},
    )
    assert result.proposal_id is not None
    # The approver is shown the fact it resembles, although the model called it "related".
    assert [item["id"] for item in result.similar] == [old]
    fact_id = proposals.approve(ctx, result.proposal_id)
    assert edges(ctx) == []
    statuses = {hit.id: hit.status for hit in search.recall(ctx, "ongkir Bandung").facts}
    assert statuses == {old: "possible conflict", fact_id: "possible conflict"}
    entry = next(e for e in audit.entries(ctx) if e.op == "approve")
    assert entry.change is not None
    assert entry.change["after"]["links"] == {"created": [], "skipped": [old]}
    assert proposals.skipped_links(ctx, fact_id) == [old]


def test_a_hand_made_link_still_declares_two_similar_facts_complementary(
    ctx: Context, make_ctx: MakeContext
) -> None:
    # An agent that passes `related_to` itself says: I know both, they belong together.
    old = existing(make_ctx, OLD_RATE, entities=["ongkir Bandung"])
    proposal_id = propose(ctx, NEW_RATE, entities=["ongkir Bandung"], related_to=[old])
    fact_id = proposals.approve(ctx, proposal_id)
    assert edges(ctx) == [(fact_id, old, "related_to")]
    statuses = {hit.id: hit.status for hit in search.recall(ctx, "ongkir Bandung").facts}
    assert statuses == {old: "valid", fact_id: "valid"}
    assert proposals.skipped_links(ctx, fact_id) == []


# ---- retire-only proposals are checked when they are approved ------------------------


def test_two_retire_proposals_cannot_form_a_supersede_cycle(
    make_ctx: MakeContext, ctx: Context
) -> None:
    direct = make_ctx()
    a = facts.remember(direct, "Jam buka toko 08.00 sampai 17.00", tier="business").fact_id
    b = facts.remember(direct, "Jam buka toko 09.00 sampai 18.00", tier="business").fact_id
    assert a is not None and b is not None
    retire_a = facts.supersede(ctx, a, b).proposal_id
    retire_b = facts.supersede(ctx, b, a).proposal_id
    assert retire_a is not None and retire_b is not None
    proposals.approve(ctx, retire_a)
    with pytest.raises(ValidationError, match="is closed"):
        proposals.approve(ctx, retire_b)
    # One fact stays the current one, and the refused proposal is still there to reject.
    assert row(ctx, a)["superseded_by"] == b
    assert row(ctx, b)["superseded_by"] is None and row(ctx, b)["valid_to"] is None
    assert [p.id for p in proposals.pending(ctx)] == [retire_b]


def test_forgetting_the_fact_to_keep_rejects_the_retire_proposal(
    make_ctx: MakeContext, ctx: Context
) -> None:
    direct = make_ctx()
    old = facts.remember(direct, "Gudang di Jalan Mawar nomor 3", tier="business").fact_id
    keep = facts.remember(direct, "Gudang di Jalan Melati nomor 7", tier="business").fact_id
    assert old is not None and keep is not None
    retire = facts.supersede(ctx, old, keep).proposal_id
    assert row(ctx, old)["pending_proposal"] == retire

    facts.forget(ctx, keep, by_user=True)

    status = ctx.business.execute("SELECT status FROM proposals WHERE id = ?", (retire,))
    assert status.fetchone()["status"] == "rejected"
    assert row(ctx, old)["pending_proposal"] is None
    assert row(ctx, old)["superseded_by"] is None


def test_retire_proposal_to_a_fact_that_is_gone_is_refused(
    make_ctx: MakeContext, ctx: Context
) -> None:
    direct = make_ctx()
    old = facts.remember(direct, "Gudang di Jalan Mawar nomor 3", tier="business").fact_id
    keep = facts.remember(direct, "Gudang di Jalan Melati nomor 7", tier="business").fact_id
    assert old is not None and keep is not None
    retire = facts.supersede(ctx, old, keep).proposal_id
    assert retire is not None
    # Gone by a path that does not clean up after it (a row deleted by hand).
    ctx.business.execute("DELETE FROM facts WHERE id = ?", (keep,))
    with pytest.raises(ValidationError, match="no longer exists"):
        proposals.approve(ctx, retire)
    assert row(ctx, old)["superseded_by"] is None


# ---- the store changed while the proposal waited -------------------------------------


def test_a_proposal_whose_statement_was_retracted_meanwhile_is_refused(
    make_ctx: MakeContext, ctx: Context
) -> None:
    # The same agent asking again is answered with the waiting proposal (test_audit3_dedup);
    # a second proposal with the same text comes from another agent.
    first = propose(ctx, "Ongkir ke Bandung gratis", keywords=["ongkir"])
    second = propose(
        make_ctx(agent="agen-b", require_approval=True),
        "Ongkir ke Bandung gratis",
        keywords=["ongkir"],
    )
    fact_id = proposals.approve(ctx, first)
    facts.retract(ctx, fact_id, "tidak pernah benar", by_user=True)

    with pytest.raises(ValidationError, match="retracted"):
        proposals.approve(ctx, second)
    assert search.recall(ctx, "ongkir Bandung").facts == []
    status = ctx.business.execute("SELECT status FROM proposals WHERE id = ?", (second,))
    assert status.fetchone()["status"] == "pending"


def test_two_proposals_with_the_same_text_make_one_fact(
    make_ctx: MakeContext, ctx: Context
) -> None:
    first = propose(ctx, "Toko buka jam 9 pagi", keywords=["jam"])
    second = propose(
        make_ctx(agent="agen-b", require_approval=True), "Toko buka jam 9 pagi.", keywords=["jam"]
    )
    fact_id = proposals.approve(ctx, first)

    with pytest.raises(ValidationError, match=f"already saved as {fact_id}"):
        proposals.approve(ctx, second)
    assert count(ctx.business, "facts") == 1


def test_approve_all_skips_a_proposal_that_cannot_be_applied_and_goes_on(
    make_ctx: MakeContext, ctx: Context
) -> None:
    direct = make_ctx()
    target = facts.remember(direct, "Admin toko Budi", tier="business").fact_id
    assert target is not None
    blocked = facts.retract(ctx, target, "salah orang").proposal_id
    later = propose(ctx, "Gudang tutup hari Minggu", keywords=["gudang"])
    facts.retract(direct, target, "ditarik langsung", by_user=True)

    skipped: list[tuple[str, str]] = []
    done = proposals.approve_all(ctx, skipped=skipped)

    assert [pid for pid, _fact in done] == [later]
    assert [pid for pid, _reason in skipped] == [blocked]


# ---- a proposal is decided once, also when two processes try -------------------------


def test_a_proposal_approved_meanwhile_by_another_process_is_not_approved_twice(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = make_ctx(require_approval=True)  # its own connections, like a second process
    pid = propose(ctx, "Diskon member 10 persen setiap Jumat", keywords=["diskon"])
    real_similar = proposals.similar_facts
    raced: list[bool] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        # Runs between the first look at the proposal and the write lock.
        if not raced:
            raced.append(True)
            proposals.approve(other, pid)
        return real_similar(*args, **kwargs)

    monkeypatch.setattr(proposals, "similar_facts", similar_then_race)
    with pytest.raises(ValidationError, match="already approved"):
        proposals.approve(ctx, pid)
    texts = ctx.business.execute("SELECT count(*) FROM facts WHERE text LIKE 'Diskon member%'")
    assert texts.fetchone()[0] == 1
    approvals = ctx.business.execute("SELECT count(*) FROM log WHERE op = 'approve'")
    assert approvals.fetchone()[0] == 1


def test_concurrent_remember_during_approve_is_paired(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = make_ctx()  # its own connections, like a second process
    pid = propose(
        ctx, "Supplier Budi kirim Senin", tier="business", keywords=["supplier"], entities=["Budi"]
    )
    real_similar = proposals.similar_facts
    raced: list[bool] = []
    other_id: list[str] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        # The re-check runs, then the second process saves its fact before
        # `approve` takes the write lock.
        seen = real_similar(*args, **kwargs)
        if not raced:
            raced.append(True)
            saved = facts.remember(
                other,
                "Supplier Budi kirim Selasa",
                tier="business",
                keywords=["supplier"],
                entities=["Budi"],
            )
            assert saved.fact_id is not None
            other_id.append(saved.fact_id)
        return seen

    monkeypatch.setattr(proposals, "similar_facts", similar_then_race)
    approved_id = proposals.approve(ctx, pid)
    assert raced and other_id
    pair = ctx.business.execute("SELECT * FROM conflicts WHERE resolved_at IS NULL").fetchall()
    assert len(pair) == 1
    assert {pair[0]["fact_a"], pair[0]["fact_b"]} == {approved_id, other_id[0]}


def test_a_proposal_rejected_meanwhile_is_not_rejected_twice(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = make_ctx(require_approval=True)
    pid = propose(ctx, "Diskon member 10 persen setiap Jumat", keywords=["diskon"])
    real_now = proposals.now_iso
    raced: list[bool] = []

    def now_then_race() -> str:
        # Runs after `reject` looked at the proposal and before it takes the write lock.
        if not raced:
            raced.append(True)
            proposals.reject(other, pid)
        return real_now()

    monkeypatch.setattr(proposals, "now_iso", now_then_race)
    with pytest.raises(ValidationError, match="already rejected"):
        proposals.reject(ctx, pid)
    rejections = ctx.business.execute("SELECT count(*) FROM log WHERE op = 'reject'")
    assert rejections.fetchone()[0] == 1


# ---- purging a rejected proposal ------------------------------------------------------


def _on_disk(ctx: Context, marker: str) -> bool:
    home = ctx.scope.home
    return any(
        marker.encode() in path.read_bytes()
        for path in home.iterdir()
        if path.is_file() and path.name.endswith((".db", ".db-wal"))
    )


def test_purge_removes_the_text_of_a_rejected_proposal_from_disk(ctx: Context) -> None:
    pid = propose(ctx, "PIN brankas kantor zzbrankaszz 4417", keywords=["brankas"])
    proposals.reject(ctx, pid)
    assert _on_disk(ctx, "zzbrankaszz")  # the test guards itself

    assert proposals.purge(ctx, pid) is True

    assert not _on_disk(ctx, "zzbrankaszz")
    stored = ctx.business.execute("SELECT status, payload FROM proposals WHERE id = ?", (pid,))
    assert tuple(stored.fetchone()) == ("rejected", "{}")
    entries = ctx.business.execute(
        "SELECT op, change FROM log WHERE fact_id = ? ORDER BY id", (pid,)
    ).fetchall()
    assert [(e["op"], e["change"]) for e in entries] == [
        ("propose", None),
        ("reject", None),
        ("forget", None),
    ]
    with pytest.raises(ValidationError, match="cannot be undone"):
        audit.undo(ctx, int(ctx.business.execute("SELECT max(id) FROM log").fetchone()[0]))
    assert proposals.purge(ctx, pid) is False  # nothing left: no second entry
    assert ctx.business.execute("SELECT count(*) FROM log WHERE op = 'forget'").fetchone()[0] == 1


def test_purge_refuses_pending_and_approved_proposals(ctx: Context) -> None:
    waiting = propose(ctx, "Retur maksimal 7 hari", keywords=["retur"])
    with pytest.raises(ValidationError, match="Only a rejected proposal"):
        proposals.purge(ctx, waiting)
    proposals.approve(ctx, waiting)
    with pytest.raises(ValidationError, match="Only a rejected proposal"):
        proposals.purge(ctx, waiting)
    with pytest.raises(NotFoundError):
        proposals.purge(ctx, "p_000000000000")


def test_purge_rejected_empties_every_rejected_proposal_of_both_files(ctx: Context) -> None:
    first = propose(ctx, "Teks zzsatuzz", keywords=["satu"])
    second = propose(ctx, "Teks zzduazz", "global", keywords=["dua"])
    kept = propose(ctx, "Teks zztigazz", keywords=["tiga"])
    proposals.reject(ctx, first)
    proposals.reject(ctx, second)

    assert sorted(proposals.purge_rejected(ctx)) == sorted([first, second])

    assert not _on_disk(ctx, "zzsatuzz") and not _on_disk(ctx, "zzduazz")
    assert _on_disk(ctx, "zztigazz")
    assert [p.id for p in proposals.pending(ctx)] == [kept]
    assert proposals.purge_rejected(ctx) == []


def test_in_approval_mode_a_repeat_of_an_open_fact_queues_nothing(ctx: Context) -> None:
    fact_id = proposals.approve(ctx, propose(ctx, "Toko tutup jam 9 malam", keywords=["jam"]))
    again = facts.remember(ctx, "Toko tutup jam 9 malam.", keywords=["jam"], tier="business")
    assert again.fact_id == fact_id and again.proposal_id is None
    assert "no proposal was needed" in again.message
    assert proposals.pending(ctx) == []
