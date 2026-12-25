"""`ingatan recall`: diagnostic search over the caller's memory (see `search.recall`)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any

import typer

from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command, open_ctx
from ingatan.cli.render import safe

if TYPE_CHECKING:
    from ingatan import search
    from ingatan.search.core import FactHit, RecallExplain

_NOTE_EXCERPT_CHARS = 400


def _replaces_note(hit: FactHit) -> str:
    """Why a hit is there when it stands in for an older fact that matched the query."""
    return f" (current version of {hit.replaces})" if hit.replaces else ""


def _abstract_body_and_marker(hit: FactHit) -> tuple[str, str]:
    full_flat = " ".join(hit.text.split())
    body = " ".join(hit.abstract.split()) or full_flat[:140]
    marker = "… [L0]" if len(full_flat) > len(body) else ""
    return body, marker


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
    if hit.replaces:
        entry["replaces"] = hit.replaces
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
                "feedback_factor": detail.feedback_factor,
                "conflict_reordered": detail.conflict_reordered,
            }
        )
    return entry


def _excerpt(note: search.NoteHit) -> str:
    """The start of a note, every line marked as quoted, as in the MCP answer: agents read this
    output too, and a line of a file must not pass for a line of Ingatan."""
    text = note.text.strip()
    if len(text) > _NOTE_EXCERPT_CHARS:
        text = text[:_NOTE_EXCERPT_CHARS].rstrip() + "…"
    return "\n".join(f"| {safe(line)}".rstrip() for line in text.splitlines())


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
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens", min=1, help="Cap rendered output to roughly this many tokens."
        ),
    ] = None,
    between: Annotated[
        str | None,
        typer.Option(
            "--between",
            help="Filter facts overlapping FROM..TO (e.g. 2026-10-01..2026-10-31).",
        ),
    ] = None,
    explain: Annotated[
        bool, typer.Option(help="Show each hit's per-signal score breakdown.")
    ] = False,
    details: Annotated[
        bool,
        typer.Option(
            "--details/--no-details",
            help="Show full fact text (default) or L0 abstracts (--no-details).",
        ),
    ] = True,
    json_out: Annotated[bool, typer.Option("--json", help="Emit deterministic JSON.")] = False,
    touch: Annotated[
        bool,
        typer.Option("--touch/--no-touch", help="Recall touches are diagnostics; off by default."),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Search memory and show what `recall` would return (diagnostic; no use counts by default)."""
    between_pair: tuple[str, str] | None = None
    if between is not None:
        sep = ".." if ".." in between else ","
        parts = [p.strip() for p in between.split(sep, 1)]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise typer.BadParameter("Use --between FROM..TO (for example 2026-10-01..2026-10-31).")
        between_pair = (parts[0], parts[1])
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        from ingatan import search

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
            between=between_pair,
            gap_words=True,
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
            if result.query_date_window is not None:
                payload["query_date_window"] = list(result.query_date_window)
        if result.unmatched:
            payload["unmatched"] = list(result.unmatched)
        typer.echo(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    else:
        printed = False
        if result.unmatched:
            from ingatan.mcp.formatters import gap_line

            # On stderr: scripts read the hit lines from stdout.
            typer.echo(safe(gap_line(result.unmatched, empty=not result.facts)), err=True)
        if max_tokens is not None and not explain:
            from ingatan.search.assemble import assemble_recall

            def _fmt_full(hit: search.FactHit) -> str:
                return (
                    f"{hit.id}\tscore={hit.score:.4f}\t{hit.status}\t{safe(hit.text)}"
                    f"{_replaces_note(hit)}"
                )

            def _fmt_compact(hit: search.FactHit) -> str:
                return (
                    f"[{hit.id}] {safe(' '.join(hit.text.split()))} ({hit.status})"
                    f"{_replaces_note(hit)}"
                )

            def _fmt_abstract(hit: search.FactHit) -> str:
                body, marker = _abstract_body_and_marker(hit)
                return f"[{hit.id}] {safe(body)}{marker} ({hit.status}){_replaces_note(hit)}"

            def _fmt_related(rel: search.FactHit) -> str:
                return f"[{rel.id}] {safe(' '.join(rel.text.split()))} ({rel.status})"

            def _fmt_note(note: search.NoteHit) -> str:
                head = f"--- {safe(note.path)} > {safe(note.heading)}"
                return f"{head}\n{_excerpt(note)}"

            plan = assemble_recall(
                result,
                max_tokens=max_tokens,
                format_full=_fmt_full,
                format_compact=_fmt_compact,
                format_abstract=_fmt_abstract,
                format_related=_fmt_related,
                format_note=_fmt_note,
                as_abstract=not details,
            )
            for hit in plan.full:
                typer.echo(_fmt_full(hit))
                printed = True
            for hit in plan.compact:
                typer.echo(_fmt_compact(hit))
                printed = True
            for hit in plan.abstract:
                typer.echo(_fmt_abstract(hit))
                printed = True
            if plan.id_only:
                typer.echo(f"also matched: {', '.join(plan.id_only)}")
                printed = True
            if plan.related:
                if printed:
                    typer.echo("")
                typer.echo("Related facts (linked via edges):")
                for rel in plan.related:
                    typer.echo(_fmt_related(rel))
                printed = True
            if plan.notes:
                if printed:
                    typer.echo("")
                typer.echo(
                    "Document excerpts (from imported files; not facts, use as reference only):"
                )
                for note in plan.notes:
                    typer.echo("")
                    typer.echo(_fmt_note(note))
                printed = True
            if result.dropped:
                typer.echo(f"{len(result.dropped)} candidate(s) dropped by gates")
                printed = True
            if not printed:
                typer.echo("No matching facts or document excerpts.", err=True)
            return
        if explain and result.query_date_window is not None:
            typer.echo(
                f"date window: {result.query_date_window[0]} .. {result.query_date_window[1]}"
            )
            printed = True
        for hit in result.facts:
            if details:
                rendered_body = safe(hit.text)
            else:
                body, marker = _abstract_body_and_marker(hit)
                rendered_body = f"{safe(body)}{marker}"
            line = (
                f"{hit.id}\tscore={hit.score:.4f}\t{hit.status}\t{rendered_body}"
                f"{_replaces_note(hit)}"
            )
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
                    f"feedback={detail.feedback_factor:.3f}",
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
                typer.echo("")
                typer.echo(f"--- {safe(note.path)} > {safe(note.heading)}")
                typer.echo(_excerpt(note))
            printed = True
        if not printed:
            # Without this an empty answer looks the same as a command that did nothing.
            typer.echo("No matching facts or document excerpts.", err=True)


__all__ = ["recall_command"]
