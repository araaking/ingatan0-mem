"""Ask the questions of a haystack through `ingatan.search.recall` and rank the sessions."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ingatan import search
from ingatan.scope import Context
from ingatan.search import core

from .datasets import Question

__all__ = ["MAX_TOP", "Asked", "ask", "rank_sessions"]

MAX_TOP = core.MAX_RECALL_LIMIT


@dataclass(frozen=True)
class Asked:
    question: Question
    ranked_sessions: tuple[str, ...]
    hits: int  # facts returned
    recall_ms: float
    context: tuple[dict[str, str], ...]  # the returned facts in rank order, with their text


def rank_sessions(sessions_in_rank_order: list[str]) -> tuple[str, ...]:
    """The sessions of the returned facts in rank order; the first appearance wins."""
    return tuple(dict.fromkeys(s for s in sessions_in_rank_order if s))


def ask(ctx: Context, question: Question, *, top: int = MAX_TOP) -> Asked:
    """One question. Its date, when it has one, is the reference time (`as_of`), so
    "last month" resolves against the conversation's own present."""
    started = time.perf_counter()
    result = search.recall(
        ctx,
        question.text,
        limit=top,
        notes_limit=0,
        include_related=False,
        touch=False,
        as_of=question.date,
    )
    elapsed = (time.perf_counter() - started) * 1000
    returned = [
        {
            "session": str(hit.source.get("session", "")),
            "date": str(hit.source.get("date", "")) or hit.date,
            "text": hit.text,
        }
        for hit in result.facts
    ]
    return Asked(
        question=question,
        ranked_sessions=rank_sessions([h["session"] for h in returned]),
        hits=len(returned),
        recall_ms=round(elapsed, 2),
        context=tuple(returned),
    )
