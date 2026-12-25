"""`history` by entity: log entries of every fact linked to an entity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tests.conftest import FrozenClock

from ingatan import facts, proposals
from ingatan.facts.links import link_facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def approved(ctx: Context, text: str, tier: str = "business", **kw: Any) -> str:
    result = facts.remember(ctx, text, tier=tier, **kw)
    if result.proposal_id is not None:
        return proposals.approve(ctx, result.proposal_id)
    assert result.fact_id is not None
    return result.fact_id


def test_history_by_entity_includes_affects_entries(approval_ctx: Context) -> None:
    """The `approve` entry lives on the new fact but names the replaced one in `affects`."""
    old = approved(approval_ctx, "Jam buka 09.00", keywords=["jam"], entities=["Budi"])
    mine = approved(approval_ctx, "Jam buka 08.00", keywords=["jam"], entities=["Budi"])
    queued = facts.supersede(approval_ctx, old, mine)
    assert queued.proposal_id is not None
    proposals.approve(approval_ctx, queued.proposal_id)
    entries = facts.history(approval_ctx, "Budi")
    assert [(e.ts, e.id) for e in entries] == sorted((e.ts, e.id) for e in entries)
    # Each queued fact becomes a fact through its own `approve` entry.
    assert [e.op for e in entries] == ["approve", "approve", "supersede", "approve"]
    assert entries[-1].fact_id == mine


def test_history_by_entity_handles_unicode_punctuation_and_symbolic(
    ctx: Context,
) -> None:
    cafe = facts.remember(ctx, "Kopi Café buka", entities=["Café"], keywords=["kopi"])
    hyphen = facts.remember(ctx, "Toko-a ramai", entities=["toko-a"], keywords=["toko"])
    hyphen2 = facts.remember(ctx, "Toko-a-2 sepi", entities=["toko-a-2"], keywords=["toko"])
    quoted = facts.remember(ctx, 'Promo "Kopi A"', entities=['Kopi "A"'], keywords=["promo"])
    symbolic = facts.remember(ctx, "Tanda tambah berpasangan", entities=["++"], keywords=["tanda"])
    assert all(r.fact_id is not None for r in (cafe, hyphen, hyphen2, quoted, symbolic))
    assert {e.fact_id for e in facts.history(ctx, "café")} == {cafe.fact_id}
    # A hyphenated name is not a substring match: toko-a-2 is another entity.
    assert {e.fact_id for e in facts.history(ctx, "toko-a")} == {hyphen.fact_id}
    assert {e.fact_id for e in facts.history(ctx, 'kopi "a"')} == {quoted.fact_id}
    assert {e.fact_id for e in facts.history(ctx, "++")} == {symbolic.fact_id}


def test_history_by_entity_misses_another_agent_private_fact(
    make_ctx: MakeContext,
) -> None:
    mine = make_ctx(agent="claude-code")
    other = make_ctx(agent="hermes")
    facts.remember(other, "Rahasia gudang", entities=["Budi"], keywords=["gudang"])
    shared = facts.remember(mine, "Gudang buka", entities=["Budi"], keywords=["gudang"])
    entries = facts.history(mine, "Budi")
    assert {e.fact_id for e in entries} == {shared.fact_id}


def test_history_by_entity_matches_cased_symbols_case_insensitively(ctx: Context) -> None:
    saved = facts.remember(ctx, "Simbol lingkaran", entities=["Ⓐ"], keywords=["simbol"])
    assert saved.fact_id is not None
    assert {e.fact_id for e in facts.history(ctx, "ⓐ")} == {saved.fact_id}
    assert {e.fact_id for e in facts.history(ctx, "Ⓐ")} == {saved.fact_id}


def test_history_by_entity_finds_global_affects_without_n_plus_one(
    approval_ctx: Context,
) -> None:
    old = approved(approval_ctx, "Aturan global lama", tier="global", entities=["Budi"])
    new = approved(approval_ctx, "Aturan global baru", tier="global", entities=["Budi"])
    queued = facts.supersede(approval_ctx, old, new)
    assert queued.proposal_id is not None
    proposals.approve(approval_ctx, queued.proposal_id)
    entries = facts.history(approval_ctx, "Budi")
    assert [e.op for e in entries] == ["approve", "approve", "supersede", "approve"]
    assert entries[-1].fact_id == new


def test_entries_of_both_files_keep_their_order_within_one_second(
    ctx: Context, frozen_clock: FrozenClock
) -> None:
    """Ids of global.db are far above those of the business file: they say nothing about time."""
    shared = facts.remember(ctx, "aturan umum semua toko", tier="global").fact_id
    local = facts.remember(ctx, "toko ini ikut aturan umum", tier="business").fact_id
    assert shared is not None and local is not None
    link_facts(ctx, shared, local)
    facts.confirm(ctx, shared, "dicek")
    assert [e.op for e in facts.history(ctx, shared)] == ["create", "link", "confirm"]
