"""A text that already waits as the caller's own proposal is counted apart, not as proposed."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from ingatan import episodes, extract, facts, proposals
from ingatan.extract import llm
from ingatan.scope import Context, LlmConfig

GOOD = "Ongkir ke Bandung Rp 15.000 per kg."


@pytest.fixture
def ctx(make_ctx: Any) -> Context:
    context: Context = make_ctx()
    object.__setattr__(
        context,
        "scope",
        dataclasses.replace(context.scope, llm=LlmConfig(provider="ollama", model="local-model")),
    )
    return context


def test_remember_says_when_the_same_text_already_waits(ctx: Context) -> None:
    first = facts.remember(ctx, GOOD, tier="business", as_proposal=True)
    assert first.proposal_id and not first.already_pending
    again = facts.remember(ctx, GOOD, tier="business", as_proposal=True)
    assert again.proposal_id == first.proposal_id
    assert again.already_pending
    assert len(proposals.pending(ctx)) == 1


def test_extract_counts_an_already_waiting_text_apart_and_adds_no_links(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = facts.remember(
        ctx, "Ongkir dasar ke Bandung Rp 10.000 per kg", tier="business"
    ).fact_id
    assert target
    facts.remember(ctx, GOOD, tier="business", as_proposal=True)
    episodes.record(ctx, "Ongkir ke Bandung sekarang Rp 15.000 per kg.", "Baik, dicatat.")
    # Another process queued the same text between the pass reading the queue and the write.
    monkeypatch.setattr(extract, "_known_keys", lambda _ctx: set())
    answer = json.dumps(
        {
            "facts": [{"text": GOOD, "kind": "volatile"}],
            "relations": [{"fact": 0, "to": target, "relation": "related_to"}],
        }
    )
    asked: list[str] = []

    def chat(_cfg: Any, _system: str, user: str) -> str:
        asked.append(user)
        return answer

    monkeypatch.setattr(llm, "chat", chat)
    report = extract.extract_pending(ctx)
    assert "[0]: Ongkir dasar ke Bandung Rp 10.000 per kg" in asked[0]
    assert target not in asked[0]
    assert (report.proposed, report.already_pending, report.relations) == (0, 1, 0)
    assert report.texts == ()
    assert len(proposals.pending(ctx)) == 1
