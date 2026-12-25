"""One statement in two Unicode forms: "é" as one character, or as "e" plus an accent.

macOS file names, some keyboards and some models write the second form. A retracted statement
came back that way, and an exact repeat was saved twice.
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from pathlib import Path

import pytest
from tests.conftest import MakeContext

from ingatan import db, episodes, facts, proposals, search
from ingatan.scope import Context, db_path, open_context

COMPOSED = "Café Señor buka jam 9 pagi"
DECOMPOSED = unicodedata.normalize("NFD", COMPOSED)


def name_in(text: str) -> str:
    return text.partition(" buka")[0]


_OLD_ROW = (
    "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, source, "
    "created_at, text_key) VALUES (?, ?, ?, '[]', 'business', 'claude-code', 'stable', "
    "'2026-11-01T00:00:00Z', '{}', '2026-11-01T00:00:00Z', ?)"
)


@pytest.mark.parametrize(("first", "second"), [(COMPOSED, DECOMPOSED), (DECOMPOSED, COMPOSED)])
def test_a_repeat_and_a_retraction_are_recognised_in_the_other_form(
    ctx: Context, first: str, second: str
) -> None:
    assert first != second
    saved = facts.remember(ctx, first, entities=[name_in(first)], tier="business", kind="stable")
    assert saved.fact_id is not None
    again = facts.remember(ctx, second, entities=[name_in(second)], tier="business", kind="stable")
    assert again.fact_id == saved.fact_id and not again.created

    facts.retract(ctx, saved.fact_id, "salah baca papan nama")
    refused = facts.remember(ctx, second, tier="business", kind="stable")

    assert refused.fact_id is None and "withdrawn" in refused.message
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 1


def test_a_waiting_proposal_is_recognised_in_the_other_form(make_ctx: MakeContext) -> None:
    ctx = make_ctx(require_approval=True)
    first = facts.remember(ctx, COMPOSED, tier="business")
    second = facts.remember(ctx, DECOMPOSED, tier="business")
    assert second.already_pending and second.proposal_id == first.proposal_id
    assert proposals.pending_count(ctx) == 1


def test_facts_stored_before_are_found_after_the_next_open(ctx: Context) -> None:
    """Rows written as they came, with the key of that time."""
    path = db_path(ctx.scope.home, "tokoku")
    old_key = "0" * 31
    rows = [
        ("f_00000000000a", DECOMPOSED, json.dumps([name_in(DECOMPOSED)], ensure_ascii=False)),
        ("f_00000000000b", "jam buka toko 08.00", "[]"),
    ]
    for n, (fact_id, text, entities) in enumerate(rows):
        ctx.business.execute(_OLD_ROW, (fact_id, text, entities, f"{old_key}{n}"))
    ctx.business.execute("PRAGMA application_id = 0x49474401")  # the dates are filled in
    ctx.close()

    with open_context(ctx.scope) as opened:
        keys = dict(opened.business.execute("SELECT id, text_key FROM facts").fetchall())
        assert keys["f_00000000000a"] == db.fact_text_key(COMPOSED)
        assert keys["f_00000000000b"] == f"{old_key}1"  # composed already: not touched
        again = facts.remember(opened, COMPOSED, entities=[name_in(COMPOSED)], tier="business")
        assert again.fact_id == "f_00000000000a"
        assert search.recall(opened, COMPOSED).facts[0].id == "f_00000000000a"
        opened.business.execute("UPDATE facts SET text_key = 'x' WHERE id = 'f_00000000000a'")
    raw = sqlite3.connect(path)
    marker = raw.execute("PRAGMA application_id").fetchone()[0]
    raw.close()
    with open_context(ctx.scope) as opened:  # done once, not on every open
        assert opened.business.execute("PRAGMA application_id").fetchone()[0] == marker
        key = opened.business.execute("SELECT text_key FROM facts ORDER BY id").fetchone()[0]
        assert key == "x"


@pytest.mark.parametrize(("turn", "fact"), [(DECOMPOSED, COMPOSED), (COMPOSED, DECOMPOSED)])
def test_forget_removes_a_turn_that_quotes_the_fact_in_the_other_form(
    ctx: Context, turn: str, fact: str
) -> None:
    captured = episodes.record(ctx, f"catat ya: {turn}, jangan lupa", "Baik.")
    # A turn from before letters were composed, which holds the text as it was sent.
    ctx.business.execute(
        "INSERT INTO episodes (agent, user_text, assistant_text, created_at, status) "
        "VALUES ('claude-code', 'halo', ?, '2026-11-01T00:00:00Z', 'pending')",
        (f"Dicatat: {turn}.",),
    )
    waiting = ctx.scope.home / "pending"
    waiting.mkdir()
    (waiting / "s.p.json").write_text(json.dumps({"prompt": turn}), encoding="utf-8")
    fact_id = facts.remember(ctx, fact, kind="stable").fact_id
    assert fact_id is not None and captured

    facts.forget(ctx, fact_id)

    assert ctx.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0
    assert list(waiting.iterdir()) == []
    ctx.close()
    marks = [form.encode() for form in (COMPOSED, DECOMPOSED)]
    for file in Path(ctx.scope.home).iterdir():
        if file.is_file():
            assert not any(mark in file.read_bytes() for mark in marks), file.name
