"""Optional server-side LLM runner for `ingatan consolidate --llm` (F13).

Uses the model configured under `[llm]` to read the consolidation work list and queue
proposals only (`as_proposal=True`), citing `derived_from` on every proposed summary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ingatan import facts
from ingatan.errors import IngatanError, ValidationError
from ingatan.extract import llm
from ingatan.facts.consolidate import (
    DEFAULT_CONSOLIDATE_BUDGET,
    abandon_pass,
    finish_pass,
    start_pass,
)
from ingatan.facts.create import MAX_FIELDS_PER_CALL
from ingatan.scope import Context

__all__ = ["ConsolidateLlmReport", "consolidate_with_llm"]

_SYSTEM = """\
You read a memory consolidation work list and propose concise summary facts for groups of \
related facts. Rules:
- Only summarize facts explicitly listed in the work list; never invent values.
- Every proposed fact MUST list the exact source fact ids in `derived_from`.
- Output one JSON object and nothing else:
  {"summaries": [{"text": "...", "keywords": ["..."],
    "entities": ["..."], "derived_from": ["f_..."]}]}
When no summary is needed, answer {"summaries": []}.
"""


def _parse_json_object(answer: str) -> dict[str, Any]:
    """Decode the JSON object in `answer`, tolerating surrounding prose with `{}`."""
    stripped = answer.strip()
    try:
        parsed: Any = json.loads(stripped)
    except (ValueError, RecursionError):
        parsed = None
    if isinstance(parsed, dict):
        return parsed  # pyright: ignore[reportUnknownVariableType]
    decoder = json.JSONDecoder()
    fallback: dict[str, Any] | None = None
    pos = 0
    while (idx := answer.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(answer, idx)
        except (ValueError, RecursionError):
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            if "summaries" in obj:
                return obj  # pyright: ignore[reportUnknownVariableType]
            if fallback is None:
                fallback = obj  # pyright: ignore[reportUnknownVariableType]
        pos = max(end, idx + 1)
    if fallback is not None:
        return fallback
    raise ValueError("no JSON object found in model answer")


def _clean_str_list(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    cleaned = [item.strip() for item in raw if isinstance(item, str) and item.strip()]  # pyright: ignore[reportUnknownVariableType]
    return cleaned[:MAX_FIELDS_PER_CALL] if cleaned else None


@dataclass(frozen=True)
class ConsolidateLlmReport:
    pass_id: int
    proposed: int
    skipped: int
    model: str


def consolidate_with_llm(
    ctx: Context,
    *,
    token_budget: int = DEFAULT_CONSOLIDATE_BUDGET,
) -> ConsolidateLlmReport:
    """Run one consolidation pass through `[llm]`, queueing all summaries as proposals."""
    cfg = ctx.scope.llm
    llm.ensure_configured(cfg)
    work = start_pass(ctx, token_budget=token_budget)
    proposed = 0
    skipped = 0
    # The pass closes as done only when the model's answer was read to the end. Any error
    # leaves it abandoned (the cursor stays), so the same work is offered again.
    try:
        if work.groups:
            answer = llm.chat(cfg, _SYSTEM, work.text)
            payload = _parse_json_object(answer)
            items = payload.get("summaries")
            allowed_ids = {fid for g in work.groups for fid in g.fact_ids}
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    skipped += 1
                    continue
                raw_text = item.get("text")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                text = raw_text.strip() if isinstance(raw_text, str) else ""
                raw_sources = item.get("derived_from")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                sources = (
                    list(
                        dict.fromkeys(
                            s.strip()
                            for s in raw_sources
                            if isinstance(s, str) and s.strip() in allowed_ids
                        )
                    )[:MAX_FIELDS_PER_CALL]
                    if isinstance(raw_sources, list)
                    else []
                )
                if not text or not sources:
                    skipped += 1
                    continue
                kws = _clean_str_list(item.get("keywords"))  # pyright: ignore[reportUnknownMemberType]
                ents = _clean_str_list(item.get("entities"))  # pyright: ignore[reportUnknownMemberType]
                try:
                    res = facts.remember(
                        ctx,
                        text,
                        keywords=kws,
                        entities=ents,
                        tier="business",
                        derived_from=sources,
                        source={"consolidated_by": llm.model_label(cfg)},
                        as_proposal=True,
                    )
                except IngatanError:
                    skipped += 1
                    continue
                if res.proposal_id is not None and not res.already_pending:
                    proposed += 1
                else:
                    skipped += 1
    except IngatanError:
        abandon_pass(ctx, work.pass_id)
        raise
    except Exception as exc:
        abandon_pass(ctx, work.pass_id)
        raise ValidationError(
            f"Consolidation pass #{work.pass_id} was abandoned: the model's answer could not "
            f"be used ({type(exc).__name__}: {exc}). Nothing was moved; run it again."
        ) from exc
    finish_pass(ctx, work.pass_id)
    return ConsolidateLlmReport(
        pass_id=work.pass_id,
        proposed=proposed,
        skipped=skipped,
        model=llm.model_label(cfg),
    )
