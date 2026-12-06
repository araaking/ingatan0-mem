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
            start, end = answer.find("{"), answer.rfind("}")
            payload: Any = json.loads(answer[start : end + 1] if 0 <= start < end else answer)
            items = payload.get("summaries") if isinstance(payload, dict) else []
            allowed_ids = {fid for g in work.groups for fid in g.fact_ids}
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    skipped += 1
                    continue
                text = str(item.get("text") or "").strip()
                raw_sources = item.get("derived_from")
                sources = (
                    [str(s).strip() for s in raw_sources if str(s).strip() in allowed_ids]
                    if isinstance(raw_sources, list)
                    else []
                )
                if not text or not sources:
                    skipped += 1
                    continue
                kws = item.get("keywords") if isinstance(item.get("keywords"), list) else None
                ents = item.get("entities") if isinstance(item.get("entities"), list) else None
                res = facts.remember(
                    ctx,
                    text,
                    keywords=[str(k) for k in kws] if kws else None,
                    entities=[str(e) for e in ents] if ents else None,
                    tier="business",
                    derived_from=sources,
                    source={"consolidated_by": llm.model_label(cfg)},
                    as_proposal=True,
                )
                if res.proposal_id is not None:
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
