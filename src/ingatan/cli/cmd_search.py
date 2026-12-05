"""`ingatan recall`: diagnostic search over the caller's memory (see `search.recall`)."""

from __future__ import annotations

import json
from typing import Annotated, Any

import typer

from ingatan import search
from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command
from ingatan.cli.render import safe
from ingatan.search.core import RecallExplain


@app.command("recall")
@cli_command
def recall_command(
    query: Annotated[str, typer.Argument(help="Search words.")],
    limit: Annotated[int, typer.Option(help="Maximum number of facts.")] = 5,
    notes: Annotated[int, typer.Option(help="Maximum document excerpts to include.")] = 2,
    include_closed: Annotated[
        bool, typer.Option(help="Also return superseded/expired facts.")
    ] = False,
    as_of: Annotated[
        str | None, typer.Option(help="Optional point-in-time date for time-travel recall.")
    ] = None,
    category: Annotated[
        str | None, typer.Option(help="Optional filter: fact, rule, procedure, or preference.")
    ] = None,
    no_related: Annotated[bool, typer.Option(help="Hide related facts.")] = False,
    explain: Annotated[
        bool, typer.Option(help="Show each hit's per-signal score breakdown.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit deterministic JSON.")] = False,
    touch: Annotated[
        bool,
        typer.Option("--touch/--no-touch", help="Recall touches are diagnostics; off by default."),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Search memory and show what `recall` would return (diagnostic; no use counts by default)."""
    from ingatan.cli import commands

    with commands._open(agent, business) as ctx:
        result = search.recall(
            ctx,
            query,
            limit=limit,
            notes_limit=notes,
            include_closed=include_closed,
            touch=touch,
            as_of=as_of,
            category=category,
            include_related=not no_related,
            explain=explain,
        )
    if json_out:
        payload: dict[str, Any] = {
            "hits": [
                {
                    "id": hit.id,
                    "text": hit.text,
                    "status": hit.status,
                    "final_score": (
                        result.explanations[hit.id].final_score
                        if hit.id in result.explanations
                        else hit.score
                    ),
                    "signals": (
                        {
                            name: {
                                "rank": detail.rank,
                                "raw_score": round(detail.raw_score, 6),
                                "weight": detail.weight,
                                "rrf_delta": round(detail.rrf_delta, 6),
                            }
                            for name, detail in sorted(result.explanations[hit.id].signals.items())
                        }
                        if hit.id in result.explanations
                        else {}
                    ),
                    "coverage_bonus": (
                        result.explanations[hit.id].coverage_bonus
                        if hit.id in result.explanations
                        else 0.0
                    ),
                    "role_boost": (
                        result.explanations[hit.id].role_boost
                        if hit.id in result.explanations
                        else 0.0
                    ),
                    "freshness_factor": (
                        result.explanations[hit.id].freshness_factor
                        if hit.id in result.explanations
                        else 1.0
                    ),
                    "overdue_factor": (
                        result.explanations[hit.id].overdue_factor
                        if hit.id in result.explanations
                        else 1.0
                    ),
                    "usage_factor": (
                        result.explanations[hit.id].usage_factor
                        if hit.id in result.explanations
                        else 1.0
                    ),
                    "conflict_reordered": (
                        result.explanations[hit.id].conflict_reordered
                        if hit.id in result.explanations
                        else False
                    ),
                }
                for hit in result.facts
            ],
            "dropped": result.dropped,
        }
        typer.echo(safe(json.dumps(payload, ensure_ascii=False, sort_keys=True)))
    else:
        for hit in result.facts:
            line = f"{hit.id}\tsafe={hit.score:.4f}\t{hit.status}\t{safe(hit.text)}"
            if explain and hit.id in result.explanations:
                detail: RecallExplain = result.explanations[hit.id]
                contributions = sorted(detail.signals.items(), key=lambda item: -item[1].rrf_delta)
                parts = [
                    f"final={detail.final_score:.4f}",
                    f"coverage={detail.coverage_bonus:.4f}",
                    f"role={detail.role_boost:.4f}",
                    f"fresh={detail.freshness_factor:.3f}",
                    f"overdue={detail.overdue_factor:.3f}",
                    f"usage={detail.usage_factor:.3f}",
                ]
                parts.append(
                    f"signals={','.join(f'{k}:{v.rrf_delta:.4f}' for k, v in contributions)}"
                )
                if detail.conflict_reordered:
                    parts.append("[reordered: newer conflict pair]")
                line += "\n\t" + safe(" ".join(parts))
            typer.echo(line)
        if result.dropped:
            typer.echo(f"{len(result.dropped)} candidate(s) dropped by gates")


__all__ = ["recall_command"]
