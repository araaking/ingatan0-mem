"""Pins left out by `max_pinned` are counted as hidden when the brief is over its limit."""

from __future__ import annotations

import re
from pathlib import Path

from tests.conftest import FrozenClock, InsertFact

from ingatan import brief
from ingatan.scope import Scope, open_context


def test_omitted_pins_count_in_the_hidden_note_when_over_limit(
    ingatan_home: Path, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    scope = Scope("tokoku", "agent-a", ingatan_home, max_pinned=1, token_budget=120)
    with open_context(scope) as ctx:
        for n in range(3):
            insert_fact(ctx.business, text=f"Aturan pin nomor {n}", tier="business", pinned=1)
        for n in range(40):
            insert_fact(ctx.business, text=f"Catatan biasa nomor {n} " * 4, tier="business")
        text = brief.build(ctx, offer_episodes=False)
    assert brief.has_hidden_facts(text)
    shown = sum(line.startswith("- [") for line in text.splitlines())
    match = re.search(r"- (\d+) more fact\(s\) are not shown", text)
    assert match is not None
    assert shown + int(match.group(1)) == 43


def test_only_omitted_pins_still_says_facts_are_hidden(
    ingatan_home: Path, insert_fact: InsertFact, frozen_clock: FrozenClock
) -> None:
    scope = Scope("tokoku", "agent-a", ingatan_home, max_pinned=1, token_budget=1000)
    with open_context(scope) as ctx:
        for n in range(3):
            insert_fact(ctx.business, text=f"Aturan pin nomor {n}", tier="business", pinned=1)
        text = brief.build(ctx, offer_episodes=False)
    assert brief.has_hidden_facts(text)
