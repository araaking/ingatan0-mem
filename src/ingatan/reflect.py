"""Natural-language answer over memory (G14, from hindsight `reflect`).

Opt-in MCP tool `reflect(query)`: gathers `recall` hits, asks the
configured `[llm]` model with a system prompt that requires `[f_...]`
citations, and returns the answer with sources. Without an LLM neither
the tool nor a model is ever registered — Ingatan stays usable offline.
"""

from __future__ import annotations

from ingatan import search
from ingatan.scope import Context

__all__ = ["reflect"]

_SYSTEM = (
    "You answer questions using ONLY the facts below. "
    "Every factual claim must end with a citation like [f_0123abcdef]. "
    "If no fact answers the question, say so and abstain."
)


def reflect(ctx: Context, query: str) -> str:
    """Answer `query` from recalled facts, with mandatory citations."""
    from ingatan.extract import llm

    cfg = ctx.scope.llm
    llm.ensure_configured(cfg)
    result = search.recall(ctx, query, touch=False)
    if not result.facts:
        return "No facts found for this query. I abstain: nothing supports an answer."
    block = "\n".join(f"[{h.id}] {h.text} ({h.status})" for h in result.facts)
    answer = llm.chat(cfg, _SYSTEM, f"Facts:\n{block}\n\nQuestion: {query}")
    if "[" not in answer or "f_" not in answer:
        answer += "\n(citations missing — treat with care)"
    return answer
