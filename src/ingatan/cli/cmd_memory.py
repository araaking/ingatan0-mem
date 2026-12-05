"""Working with memory as the user: remember, supersede, confirm, brief, status and review.

An agent writes through the MCP tools. These commands are for the person at the terminal,
so they act as the user: a business or global fact is written at once even in approval
mode (the user is the one who would approve it), and every write is logged and can be
undone with `ingatan undo`, as it is for an agent.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Annotated, Any

import typer

from ingatan import brief as brief_store
from ingatan import facts
from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    app,
    cli_command,
    is_interactive,
    open_ctx,
)
from ingatan.cli.render import one_line, safe, shorten
from ingatan.errors import ValidationError
from ingatan.facts._util import loads_list
from ingatan.scope import Context, find_fact

__all__ = ["as_user"]

DEFAULT_CONFIRM_REASON = "Checked by the user: still true."


def as_user(ctx: Context) -> Context:
    """The same files and caller, without the approval queue: the user approves nothing to
    themselves. Shares the open connections of `ctx`."""
    if not ctx.scope.require_approval:
        return ctx
    return Context(dataclasses.replace(ctx.scope, require_approval=False), ctx.business, ctx.glob)


# ---- remember / supersede / confirm ---------------------------------------------------


@app.command()
@cli_command
def remember(
    text: Annotated[str, typer.Argument(help="The fact: one self-contained statement.")],
    keyword: Annotated[
        list[str] | None,
        typer.Option("--keyword", "-k", help="Search word; repeatable. Extracted if omitted."),
    ] = None,
    entity: Annotated[
        list[str] | None,
        typer.Option("--entity", "-e", help="Person, product or place it is about; repeatable."),
    ] = None,
    tier: Annotated[
        str, typer.Option(help="agent (private), business (this project) or global.")
    ] = "business",
    kind: Annotated[str | None, typer.Option(help="stable or volatile (default volatile).")] = None,
    category: Annotated[str, typer.Option(help="fact, rule, procedure or preference.")] = "fact",
    pin: Annotated[bool, typer.Option("--pin", help="Keep it prioritized in brief.")] = False,
    review_after: Annotated[
        str | None, typer.Option(help="Date (YYYY-MM-DD) after which it needs checking.")
    ] = None,
    related_to: Annotated[
        list[str] | None, typer.Option("--related-to", help="Fact id to link; repeatable.")
    ] = None,
    part_of: Annotated[
        list[str] | None,
        typer.Option("--part-of", help="Fact id of the whole it belongs to; repeatable."),
    ] = None,
    dedup: Annotated[
        bool,
        typer.Option(
            "--dedup/--no-dedup", help="Refresh a word-for-word repeat instead of adding it."
        ),
    ] = True,
    check_conflicts: Annotated[
        bool,
        typer.Option("--check-conflicts/--no-check-conflicts", help="Look for similar facts."),
    ] = True,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Save a fact as the user (business tier by default, no approval queue)."""
    with open_ctx(business=business, agent=agent) as ctx:
        result = facts.remember(
            as_user(ctx),
            text,
            keywords=keyword,
            entities=entity,
            tier=tier,
            kind=kind,
            category=category,
            pinned=pin,
            review_after=review_after,
            related_to=related_to,
            part_of=part_of,
            dedup=dedup,
            check_conflicts=check_conflicts,
            source={"session": "cli"},
        )
    typer.echo(one_line(result.message))
    for item in result.similar:
        typer.echo(f"  similar: {item['id']} ({item['status']}) {shorten(item['text'], 120)}")
    if result.fact_id is None and result.proposal_id is None:
        raise typer.Exit(1)  # refused: the statement was retracted


@app.command()
@cli_command
def supersede(
    old: Annotated[str, typer.Argument(help="Id of the outdated fact.")],
    new: Annotated[str, typer.Argument(help="Id of the fact that replaces it.")],
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Replace an outdated fact by a newer one, as the user (no approval queue)."""
    with open_ctx(business=business, agent=agent) as ctx:
        result = facts.supersede(as_user(ctx), old, new)
    typer.echo(one_line(result.message))


@app.command()
@cli_command
def confirm(
    fact_id: Annotated[str, typer.Argument(help="Id of the fact that still holds.")],
    reason: Annotated[
        str,
        typer.Option(
            "--reason", "-r", help="Why it still holds; name the other fact id for a conflict."
        ),
    ] = DEFAULT_CONFIRM_REASON,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Confirm that a fact is still true: its review date moves on, its doubt is cleared."""
    with open_ctx(business=business, agent=agent) as ctx:
        result = facts.confirm(as_user(ctx), fact_id, reason)
    typer.echo(one_line(result.message))


# ---- brief and status -----------------------------------------------------------------


@app.command("brief")
@cli_command
def brief_command(
    budget: Annotated[
        int | None,
        typer.Option(help="Token budget to build it with (default: the configured one)."),
    ] = None,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Print the brief an agent gets at session start (without offering it any episode)."""
    if budget is not None and budget < 1:
        raise ValidationError("--budget must be at least 1.")
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        view = ctx
        if budget is not None:
            view = Context(
                dataclasses.replace(ctx.scope, token_budget=budget), ctx.business, ctx.glob
            )
        text = brief_store.build(view, offer_episodes=False)
        used = brief_store.estimate_tokens(text)
        limit = view.scope.token_budget
    typer.echo(safe(text, keep_newlines=True))
    typer.echo(f"About {used} of {limit} tokens.", err=True)


@app.command()
@cli_command
def status(
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Count what memory holds for this business and agent."""
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        report = facts.memory_status(ctx)
    if json_out:
        typer.echo(json.dumps(dataclasses.asdict(report), sort_keys=True))
        return
    open_total = sum(report.facts.values())
    typer.echo(safe(f"Business {report.business}, agent {report.agent}"))
    typer.echo(
        f"Open facts: {open_total} (agent {report.facts.get('agent', 0)}, business "
        f"{report.facts.get('business', 0)}, global {report.facts.get('global', 0)})"
    )
    typer.echo(f"Closed facts: {report.closed}  retracted: {report.retracted}")
    typer.echo(f"Past their review date: {report.overdue}")
    typer.echo(f"Open conflicts: {report.open_conflicts}")
    typer.echo(f"Pending proposals: {report.pending_proposals}")
    typer.echo(f"Captured turns waiting: {report.pending_episodes}")
    typer.echo(f"Document notes: {report.notes} from {report.note_files} file(s)")
    hints: list[str] = []
    if report.overdue:
        hints.append("`ingatan review` checks the facts past their review date")
    if report.open_conflicts:
        hints.append("`ingatan conflicts review` resolves the open conflicts")
    if report.pending_proposals:
        hints.append("`ingatan proposals list` shows what waits for approval")
    for hint in hints:
        typer.echo(f"Next: {hint}.")


# ---- review: the facts past their review date -------------------------------------------

REVIEW_MENU = (
    "[c]onfirm still true, [u]pdate (type the new text), [r]etract (never true), [s]kip, [q]uit"
)


def _review_one(ctx: Context, fact: facts.OverdueFact) -> bool:
    """Ask about one fact and apply the answer. False when the user quits."""
    while True:
        answer = str(typer.prompt("Answer", default="s", show_default=False)).strip().lower()
        if answer in ("q", "quit"):
            return False
        if answer in ("s", "skip", ""):
            typer.echo("  Skipped.")
            return True
        if answer in ("c", "confirm"):
            reason = str(typer.prompt("  Reason", default=DEFAULT_CONFIRM_REASON))
            typer.echo(f"  {one_line(facts.confirm(ctx, fact.id, reason).message)}")
            return True
        if answer in ("u", "update"):
            text = str(typer.prompt("  New text", default="", show_default=False)).strip()
            if not text:
                typer.echo("  Nothing typed; left as it is.")
                return True
            # What the replacement keeps from the fact it replaces: whom it is about, whether
            # it is pinned, and how often it is to be checked again.
            old = find_fact(ctx, fact.id)
            carried: dict[str, Any] = {}
            if old is not None:
                row = old[1]
                carried = {
                    "entities": loads_list(str(row["entities"])),
                    "pinned": bool(row["pinned"]),
                    "review_interval_days": row["review_interval_days"],
                }
            saved = facts.remember(
                ctx,
                text,
                tier=fact.tier,
                category=fact.category,
                source={"session": "cli"},
                **carried,
            )
            if saved.fact_id is None:
                typer.echo(f"  {one_line(saved.message)}")
                return True
            if saved.fact_id != fact.id:
                result = facts.supersede(ctx, fact.id, saved.fact_id)
                typer.echo(f"  {one_line(result.message)}")
            return True
        if answer in ("r", "retract"):
            reason = str(typer.prompt("  Why was it never true?", default="")).strip()
            if not reason:
                typer.echo("  A retraction needs a reason; left as it is.")
                return True
            result = facts.retract(ctx, fact.id, reason, by_user=True)
            typer.echo(f"  {one_line(result.message)}")
            return True
        typer.echo(f"  {REVIEW_MENU}")


@app.command()
@cli_command
def review(
    list_only: Annotated[
        bool, typer.Option("--list", help="Only list them; change nothing.")
    ] = False,
    limit: Annotated[int, typer.Option(help="At most this many facts.")] = 50,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Walk through the facts past their review date: confirm, update, retract or skip."""
    if limit < 1:
        raise ValidationError("--limit must be at least 1.")
    with open_ctx(business=business, agent=agent) as ctx:
        due = facts.overdue_facts(ctx, limit=limit)
        if not due:
            typer.echo("No fact is past its review date.")
            return
        if list_only or not is_interactive():
            for fact in due:
                typer.echo(
                    f"{fact.id}\t{fact.tier}\tdue {fact.review_after[:10]}\t"
                    f"{shorten(fact.text, 120)}"
                )
            if not list_only:
                typer.echo(
                    "There is no terminal to ask on: listed only. Run `ingatan review` in a "
                    "terminal, or use `ingatan confirm`, `supersede` and `retract`.",
                    err=True,
                )
            return
        user_ctx = as_user(ctx)
        typer.echo(f"{len(due)} fact(s) past their review date. {REVIEW_MENU}.")
        for position, fact in enumerate(due, start=1):
            typer.echo("")
            typer.echo(
                f"[{position}/{len(due)}] {fact.id}  [{fact.tier}]  due {fact.review_after[:10]}"
            )
            typer.echo(f"    {safe(fact.text)}")
            if not _review_one(user_ctx, fact):
                typer.echo("Stopped. Every answer so far is saved and can be undone.")
                return
    typer.echo("Done. `ingatan log` lists what changed; `ingatan undo ID` takes it back.")
