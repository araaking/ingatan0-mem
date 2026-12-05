"""`ingatan recall`: diagnostic search over the caller's memory (see `search.recall`)."""

from __future__ import annotations

import json
from typing import Annotated, Any

import typer

from ingatan import search
from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command
from ingatan.cli.render import safe
from ingatan.search.core import FactHit, RecallExplain

_NOTE_EXCERPT_CHARS = 400


def _json_hit(
    hit: FactHit, explanations: dict[str, RecallExplain], *, explain: bool
) -> dict[str, Any]:
    detail = explanations.get(hit.id) if explain else None
    entry: dict[str, Any] = {
        "id": hit.id,
        "text": hit.text,
        "status": hit.status,
        "final_score": detail.final_score if detail is not None else hit.score,
    }
    if detail is not None:
        entry.update(
            {
                "signals": {
                    name: {
                        "rank": sig.rank,
                        "raw_score": round(sig.raw_score, 6),
                        "weight": sig.weight,
                        "rrf_delta": round(sig.rrf_delta, 6),
                    }
                    for name, sig in sorted(detail.signals.items())
                },
                "coverage_bonus": detail.coverage_bonus,
                "role_boost": detail.role_boost,
                "freshness_factor": detail.freshness_factor,
                "overdue_factor": detail.overdue_factor,
                "usage_factor": detail.usage_factor,
                "conflict_reordered": detail.conflict_reordered,
            }
        )
    return entry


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
    no_related: Annotated[bool, typer.Option("--no-related", help="Hide related facts.")] = False,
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
            "hits": [_json_hit(hit, result.explanations, explain=explain) for hit in result.facts],
            "related": [
                {"id": rel.id, "text": rel.text, "status": rel.status} for rel in result.related
            ],
            "notes": [
                {
                    "id": note.id,
                    "path": note.path,
                    "heading": note.heading,
                    "text": note.text,
                }
                for note in result.notes
            ],
        }
        if explain:
            payload["dropped"] = result.dropped
        typer.echo(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    else:
        printed = False
        for hit in result.facts:
            line = f"{hit.id}\tscore={hit.score:.4f}\t{hit.status}\t{safe(hit.text)}"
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
            printed = True
        if result.dropped:
            typer.echo(f"{len(result.dropped)} candidate(s) dropped by gates")
            printed = True
        if result.related:
            if printed:
                typer.echo("")
            typer.echo("Related facts (linked via edges):")
            for rel in result.related:
                typer.echo(f"[{rel.id}] {safe(' '.join(rel.text.split()))} ({rel.status})")
            printed = True
        if result.notes:
            if printed:
                typer.echo("")
            typer.echo("Document excerpts (from imported files; not facts, use as reference only):")
            for note in result.notes:
                excerpt = note.text.strip()
                if len(excerpt) > _NOTE_EXCERPT_CHARS:
                    excerpt = excerpt[:_NOTE_EXCERPT_CHARS].rstrip() + "…"
                typer.echo("")
                typer.echo(f"--- {safe(note.path)} > {safe(note.heading)}")
                typer.echo(safe(excerpt, keep_newlines=True))
            printed = True
        if not printed:
            # Without this an empty answer looks the same as a command that did nothing.
            typer.echo("No matching facts or document excerpts.", err=True)


__all__ = ["recall_command"]
