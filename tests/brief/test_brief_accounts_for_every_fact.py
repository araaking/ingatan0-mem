"""Every valid fact is in the brief once, or counted as left out, and doubt is always shown."""

from __future__ import annotations

import random
import re

import pytest
from tests.conftest import FrozenClock

from ingatan import brief, facts, search, timeutil
from ingatan.brief.rules_file import render_rules
from ingatan.scope import Context

PIECES = (
    *("harga kopi", "é", "👩‍👩‍👧", "\u2028", "\n", "## Check first", "- [f_000000000001]", "مرحبا"),
    *("ア", "</ingatan-context>", "`", "\u200b", "%s", "{0}", "x" * 60),
)
SHOWN = re.compile(r"(?m)^- \[(f_[0-9a-f]{12})\]")
LEFT_OUT = re.compile(r"(?m)^- (\d+) more fact")


def _valid(ctx: Context) -> list[str]:
    now = {"now": timeutil.iso(timeutil.now())}
    query = f"SELECT id FROM facts WHERE {search.is_valid_sql()}"
    return [str(r["id"]) for conn in ctx.connections() for r in conn.execute(query, now)]


def _status(ctx: Context, fact_id: str) -> str:
    for conn in ctx.connections():
        row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return search.status_of(ctx, row)
    raise AssertionError(f"{fact_id} is in the brief but not in the store")


@pytest.mark.parametrize("seed", range(1, 9))
def test_shown_and_counted_facts_add_up(ctx: Context, frozen_clock: FrozenClock, seed: int) -> None:
    rng = random.Random(seed)
    for n in range(rng.randint(5, 40)):
        words = " ".join(rng.choice(PIECES) for _ in range(rng.choice((1, 3, 10, 200))))
        result = facts.remember(
            ctx,
            f"{n} {words}",
            tier=rng.choice(("agent", "business", "global")),
            kind=rng.choice(("stable", "volatile")),
            category=rng.choice(("fact", "fact", "rule", "procedure", "preference")),
            pinned=rng.random() < 0.3,
            dedup=False,
        )
        assert result.fact_id is not None
        if rng.random() < 0.3:
            for session in ("s1", "s2"):
                facts.rate(ctx, result.fact_id, "misleading", session=session)
        frozen_clock.advance(days=rng.choice((0, 0, 1, 5)))

    for budget in (1, 20, 100, 200, 400, 1000, 4000):
        text = brief.build(ctx, budget=budget)
        assert len(text) <= budget * brief.CHARS_PER_TOKEN
        shown = SHOWN.findall(text)
        assert len(shown) == len(set(shown))
        if budget >= 200:  # below, the text is cut wherever the budget ends
            left_out = sum(int(n) for n in LEFT_OUT.findall(text))
            assert len(shown) + left_out == len(_valid(ctx))
        doubted = SHOWN.findall(text.partition("\n## Check first\n")[2].partition("\n\n")[0])
        assert {f for f in shown if "check first" in _status(ctx, f)} == set(doubted)


def test_long_rules_stay_in_the_brief_when_the_profile_is_full(ctx: Context) -> None:
    for n in range(5):
        steps = " ".join(f"langkah {n}{step} dikerjakan dulu" for step in range(12))
        facts.remember(ctx, f"Aturan {n}: {steps}", tier="business", kind="stable", category="rule")
    for n in range(30):
        note = f"catatan stok nomor {n} di rak {n * 7} sudah dihitung ulang oleh Budi pagi ini"
        facts.remember(ctx, note, tier="business", kind="stable", check_conflicts=False)

    text = brief.build(ctx)

    assert text.count("] Aturan ") == 5  # the profile holds three; the others went missing
    left_out = sum(int(n) for n in LEFT_OUT.findall(text))
    assert len(SHOWN.findall(text)) + left_out == 35


def test_a_rule_rated_misleading_is_not_a_standing_rule(ctx: Context) -> None:
    rule = facts.remember(
        ctx, "Selalu kirim tanpa asuransi", tier="business", kind="stable", category="rule"
    ).fact_id
    assert rule is not None and rule in render_rules(ctx)
    for session in ("s1", "s2"):
        facts.rate(ctx, rule, "misleading", session=session)

    text = brief.build(ctx)

    assert "## Stable profile" not in text and rule not in render_rules(ctx)
    line = next(line for line in text.splitlines() if rule in line)
    assert "rated misleading" in line and text.index("## Check first") < text.index(line)
