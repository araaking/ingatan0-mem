from __future__ import annotations

import sqlite3

import pytest
from tests.conftest import FrozenClock, InsertFact, MakeContext

from ingatan import brief, episodes
from ingatan.scope import Context

from .test_brief import fill


def _fact_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("- [")]


def test_one_long_pinned_fact_does_not_blank_the_brief(
    ctx: Context, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    for n in range(10):
        insert_fact(ctx.business, text=f"Catatan singkat {n}", tier="business")
    long_id = insert_fact(ctx.business, text="Panjang sekali " * 270, tier="business", pinned=1)

    text = brief.build(ctx)

    assert brief.estimate_tokens(text) <= 1000
    long_lines = [line for line in text.splitlines() if f"[{long_id}]" in line]
    assert len(long_lines) == 1
    assert "…" in long_lines[0]
    assert len(long_lines[0]) < 1000
    # The short facts are all still there, so nothing was left out and no note is added.
    assert sum("Catatan singkat" in line for line in text.splitlines()) == 10
    assert "not shown" not in text


def test_a_long_fact_is_clipped_but_keeps_its_tags(
    ctx: Context, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    fact_id = insert_fact(ctx.business, text="Kata " * 2000, tier="business", pinned=1)
    (line,) = _fact_lines(brief.build(ctx))
    assert line.startswith(f"- [{fact_id}] Kata")
    assert "…" in line
    assert "pinned" in line


def test_a_fact_that_cannot_fit_is_skipped_not_the_end_of_the_list(
    make_ctx: MakeContext, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    # Room for the header and one short line, but not for the clipped pinned fact (which
    # ranks first), so dropping from the least used end would leave nothing at all.
    ctx = make_ctx(token_budget=70)
    big = insert_fact(ctx.business, text="Besar " * 200, tier="business", pinned=1)
    small = insert_fact(ctx.business, text="Kecil", tier="business")
    text = brief.build(ctx)
    assert brief.estimate_tokens(text) <= 70
    assert f"[{small}]" in text
    assert f"[{big}]" not in text
    assert "1 more fact(s) are not shown" in text


def test_the_brief_says_how_many_facts_were_left_out(
    ctx: Context, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    fill(ctx, insert_fact, 300)
    text = brief.build(ctx)
    shown = len(_fact_lines(text))
    assert brief.estimate_tokens(text) <= 1000
    note = [line for line in text.splitlines() if "more fact(s) are not shown" in line]
    assert len(note) == 1
    assert f"- {300 - shown} more fact(s)" in note[0]
    assert "recall" in note[0]
    # The note ends its section, and the section order is unchanged.
    assert [s for s in text.splitlines() if s.startswith("## ")] == [
        "## Global",
        "## Business",
        "## Agent",
    ]


def test_the_note_is_not_added_when_every_fact_fits(
    ctx: Context, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    fill(ctx, insert_fact, 6)
    assert "not shown" not in brief.build(ctx)


def test_a_busy_database_does_not_fail_a_finished_brief(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    episodes.record(ctx, "pesan", "jawaban")

    def busy(*args: object, **kwargs: object) -> list[episodes.Episode]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(episodes, "offer", busy)
    text = brief.build(ctx)
    assert text.startswith("# Ingatan brief")
    assert "## Episodes to digest" not in text


def test_another_error_in_the_offer_is_not_swallowed(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    episodes.record(ctx, "pesan", "jawaban")

    def broken(*args: object, **kwargs: object) -> list[episodes.Episode]:
        raise sqlite3.OperationalError("no such table: episodes")

    monkeypatch.setattr(episodes, "offer", broken)
    with pytest.raises(sqlite3.OperationalError):
        brief.build(ctx)
