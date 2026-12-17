from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    cli_command,
    open_ctx,
    proposals_app,
)
from ingatan.cli.render import one_line, safe, shorten
from ingatan.errors import ValidationError

if TYPE_CHECKING:
    from ingatan.scope import Context

# ---- proposals, forget ---------------------------------------------------------------


def _replaced_text(ctx: Context, fact_id: str) -> str | None:
    for conn in ctx.connections():
        row = conn.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return str(row["text"])
    return None


@proposals_app.command("list")
@cli_command
def proposals_list(business: BusinessOption = None, agent: AgentOption = None) -> None:
    """List pending proposals from every agent of this business and of the global tier."""
    from ingatan import proposals
    from ingatan.scope import find_fact

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        pending = proposals.pending(ctx)
        if not pending:
            typer.echo("No pending proposals.")
        for p in pending:
            typer.echo(safe(f"{p.id}  [{p.tier}]  {p.agent}  {p.created_at[:10]}"))
            typer.echo(f"    {one_line(p.text)}")
            source = p.payload.get("source")
            if isinstance(source, dict) and source.get("extracted_by"):  # pyright: ignore[reportUnknownMemberType]
                by = one_line(str(source["extracted_by"]))  # pyright: ignore[reportUnknownArgumentType]
                typer.echo(f"    extracted by {by}: a model read this out of a text, check it")
            if isinstance(source, dict) and source.get("consolidated_by"):  # pyright: ignore[reportUnknownMemberType]
                by = one_line(str(source["consolidated_by"]))  # pyright: ignore[reportUnknownArgumentType]
                typer.echo(f"    consolidated by {by}: a model summarised facts, check it")
            for link in p.payload.get("links") or []:
                target = str(link.get("to"))
                found = find_fact(ctx, target)
                shown = f': "{shorten(str(found[1]["text"]), 80)}"' if found else " (gone)"
                relation = one_line(str(link.get("relation")))
                typer.echo(f"    would link to {one_line(target)} ({relation}){shown}")
            if p.supersedes:
                old = _replaced_text(ctx, p.supersedes)
                shown = f': "{shorten(old, 80)}"' if old is not None else " (no longer exists)"
                verb = "retract" if p.payload.get("retract") else "supersede"
                typer.echo(f"    would {verb} {one_line(str(p.supersedes))}{shown}")


def _echo_skipped_links(ctx: Context, fact_id: str) -> None:
    from ingatan import proposals

    for target in proposals.skipped_links(ctx, fact_id):
        typer.echo(
            f"  Not linked to {target}: that fact is closed or gone, or the new fact is a "
            "possible conflict with it. A conflict is settled by you, not by a link."
        )


def _echo_pin_capped(ctx: Context, fact_id: str) -> None:
    from ingatan import proposals

    note = proposals.pin_capped(ctx, fact_id)
    if note:
        typer.echo(f"  {note}")


@proposals_app.command("approve")
@cli_command
def proposals_approve(
    proposal_ids: Annotated[
        list[str] | None, typer.Argument(help="One or more proposal ids (omit with --all).")
    ] = None,
    approve_all_flag: Annotated[
        bool, typer.Option("--all", help="Approve every pending proposal in order.")
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Approve one, several, or all pending proposals."""
    ids = list(proposal_ids or [])
    if approve_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not approve_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    with open_ctx(business=business, agent=agent) as ctx:
        from ingatan import proposals

        if approve_all_flag:
            pending_items = proposals.pending(ctx)
            if not pending_items:
                typer.echo("No pending proposals.")
                return
            total = len(pending_items)
            left_pending = 0
            for idx, p in enumerate(pending_items, start=1):
                # One proposal that cannot be applied any more (its target was closed, its
                # statement retracted) stays pending and does not stop the rest.
                try:
                    fact_id = proposals.approve(ctx, p.id)
                except ValidationError as exc:
                    left_pending += 1
                    typer.echo(f"[{idx}/{total}] Skipped {p.id}: {safe(exc.message)}", err=True)
                    continue
                typer.echo(f"[{idx}/{total}] Approved {p.id}. The new fact is {fact_id}.")
                _echo_skipped_links(ctx, fact_id)
                _echo_pin_capped(ctx, fact_id)
            if left_pending:
                typer.echo(f"{left_pending} proposal(s) left pending.", err=True)
                raise typer.Exit(1)
            return
        for pid in ids:
            fact_id = proposals.approve(ctx, pid)
            typer.echo(f"Approved {pid}. The new fact is {fact_id}.")
            _echo_skipped_links(ctx, fact_id)
            _echo_pin_capped(ctx, fact_id)


@proposals_app.command("reject")
@cli_command
def proposals_reject(
    proposal_ids: Annotated[
        list[str] | None, typer.Argument(help="One or more proposal ids (omit with --all).")
    ] = None,
    reject_all_flag: Annotated[
        bool, typer.Option("--all", help="Reject every pending proposal in order.")
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Reject one, several, or all pending proposals: no fact is created."""
    ids = list(proposal_ids or [])
    if reject_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not reject_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    with open_ctx(business=business, agent=agent) as ctx:
        from ingatan import proposals

        if reject_all_flag:
            pending_items = proposals.pending(ctx)
            if not pending_items:
                typer.echo("No pending proposals.")
                return
            total = len(pending_items)
            for idx, p in enumerate(pending_items, start=1):
                proposals.reject(ctx, p.id)
                typer.echo(f"[{idx}/{total}] Rejected {p.id}. No fact was created.")
            return
        for pid in ids:
            proposals.reject(ctx, pid)
            typer.echo(f"Rejected {pid}. No fact was created.")


@proposals_app.command("purge")
@cli_command
def proposals_purge(
    proposal_ids: Annotated[
        list[str] | None,
        typer.Argument(help="One or more rejected proposal ids (omit with --all)."),
    ] = None,
    purge_all_flag: Annotated[
        bool, typer.Option("--all", help="Purge every rejected proposal.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove the text of rejected proposals for good. This cannot be undone.

    A model may propose a purged text again, since nothing of it is kept to compare with.
    """
    ids = list(proposal_ids or [])
    if purge_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not purge_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    if not yes and not typer.confirm(
        "Remove the text of these rejected proposals for good? This cannot be undone."
    ):
        typer.echo("Nothing was purged.")
        raise typer.Exit(1)
    with open_ctx(business=business, agent=agent) as ctx:
        from ingatan import proposals

        if purge_all_flag:
            done = proposals.purge_rejected(ctx)
            if not done:
                typer.echo("No rejected proposals to purge.")
            for pid in done:
                typer.echo(f"Purged {pid}. Its text is gone from the database and the log.")
            return
        for pid in ids:
            if proposals.purge(ctx, pid):
                typer.echo(f"Purged {pid}. Its text is gone from the database and the log.")
            else:
                typer.echo(f"{pid} was already purged.")
