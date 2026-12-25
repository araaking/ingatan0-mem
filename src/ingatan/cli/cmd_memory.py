"""Working with memory as the user: remember, supersede, confirm, brief, status and review.

An agent writes through the MCP tools. These commands are for the person at the terminal,
so they act as the user: a business or global fact is written at once even in approval
mode (the user is the one who would approve it), and every write is logged and can be
undone with `ingatan undo`, as it is for an agent.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Annotated, Any

import typer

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

if TYPE_CHECKING:
    from ingatan import facts as _facts_mod
    from ingatan.scope import Context

__all__ = ["as_user"]

DEFAULT_CONFIRM_REASON = "Checked by the user: still true."


def as_user(ctx: Context) -> Context:
    """The same files and caller, without the approval queue: the user approves nothing to
    themselves. Shares the open connections of `ctx`."""
    from ingatan.scope import Context as _Context

    if not ctx.scope.require_approval:
        return ctx
    return _Context(dataclasses.replace(ctx.scope, require_approval=False), ctx.business, ctx.glob)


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
    valid_until: Annotated[
        str | None,
        typer.Option(help="Last day (YYYY-MM-DD) the fact holds; after it the fact expires."),
    ] = None,
    related_to: Annotated[
        list[str] | None, typer.Option("--related-to", help="Fact id to link; repeatable.")
    ] = None,
    part_of: Annotated[
        list[str] | None,
        typer.Option("--part-of", help="Fact id of the whole it belongs to; repeatable."),
    ] = None,
    derived_from: Annotated[
        list[str] | None,
        typer.Option("--derived-from", help="Source fact id this was inferred from; repeatable."),
    ] = None,
    slot: Annotated[
        str | None,
        typer.Option("--slot", help="Optional exact slot key ([a-z0-9:_-], <=80 chars)."),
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
    as_agent: Annotated[
        bool,
        typer.Option(
            "--as-agent",
            help="Respect require_approval instead of bypassing the queue as the user.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Save a fact (as the user by default, or respecting approval mode with `--as-agent`)."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        target_ctx = ctx if as_agent else as_user(ctx)
        result = facts.remember(
            target_ctx,
            text,
            keywords=keyword,
            entities=entity,
            tier=tier,
            kind=kind,
            category=category,
            pinned=pin,
            review_after=review_after,
            valid_until=valid_until,
            related_to=related_to,
            part_of=part_of,
            derived_from=derived_from,
            slot=slot,
            dedup=dedup,
            check_conflicts=check_conflicts,
            source={"session": "cli"},
        )
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "fact_id": result.fact_id,
                    "proposal_id": result.proposal_id,
                    "similar": result.similar,
                    "message": result.message,
                    "entity_hints": list(result.entity_hints),
                    "refused": result.fact_id is None and result.proposal_id is None,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        if result.fact_id is None and result.proposal_id is None:
            raise typer.Exit(1)
        return
    typer.echo(one_line(result.message))
    for item in result.similar:
        reason = f", {item['reason']}" if item.get("reason") else ""
        typer.echo(
            f"  similar: {item['id']} ({item['status']}{reason}) {shorten(item['text'], 120)}"
        )
    if result.fact_id is None and result.proposal_id is None:
        raise typer.Exit(1)  # refused: the statement was retracted


@app.command()
@cli_command
def supersede(
    old: Annotated[str, typer.Argument(help="Id of the outdated fact.")],
    new: Annotated[str, typer.Argument(help="Id of the fact that replaces it.")],
    as_agent: Annotated[
        bool,
        typer.Option(
            "--as-agent",
            help="Respect require_approval instead of bypassing the queue as the user.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Replace an outdated fact by a newer one."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        result = facts.supersede(ctx if as_agent else as_user(ctx), old, new)
    if json_out:
        typer.echo(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True))
        return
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
    as_agent: Annotated[
        bool,
        typer.Option("--as-agent", help="Run under agent scope instead of forcing user mode."),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Confirm that a fact is still true: its review date moves on, its doubt is cleared."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        result = facts.confirm(ctx if as_agent else as_user(ctx), fact_id, reason)
    if json_out:
        typer.echo(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True))
        return
    typer.echo(one_line(result.message))


# ---- brief and status -----------------------------------------------------------------


@app.command("brief")
@cli_command
def brief_command(
    budget: Annotated[
        int | None,
        typer.Option(help="Token budget to build it with (default: the configured one)."),
    ] = None,
    offer_episodes: Annotated[
        bool,
        typer.Option(
            "--offer-episodes",
            help="Also offer pending captured turns in the brief (marks them offered).",
        ),
    ] = False,
    sync_rules: Annotated[
        bool,
        typer.Option(
            "--sync-rules",
            help="Write the per-business standing-rules file (<business>.AGENTS.md).",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Print the brief an agent gets at session start."""
    from ingatan import brief as brief_store
    from ingatan.scope import Context as _Context

    if budget is not None and budget < 1:
        raise ValidationError("--budget must be at least 1.")
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        view = ctx
        if budget is not None:
            view = _Context(
                dataclasses.replace(ctx.scope, token_budget=budget), ctx.business, ctx.glob
            )
        text = brief_store.build(view, offer_episodes=offer_episodes)
        if (sync_rules or view.scope.sync_rules_file) and not view.scope.read_only:
            from ingatan.brief.rules_file import sync_rules_file

            sync_rules_file(view)
        used = brief_store.estimate_tokens(text)
        limit = view.scope.token_budget
        resolved_business = view.scope.business
        resolved_agent = view.scope.agent
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "business": resolved_business,
                    "agent": resolved_agent,
                    "brief": text,
                    "estimated_tokens": used,
                    "token_budget": limit,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    typer.echo(safe(text, keep_newlines=True))
    typer.echo(f"About {used} of {limit} tokens.", err=True)


@app.command("history")
@cli_command
def history_command(
    id_or_entity: Annotated[str, typer.Argument(help="Fact id, proposal id, or entity name.")],
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="Max entries to show.")] = 50,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Show the change history of one fact/proposal or everything stored about an entity."""
    from ingatan import facts
    from ingatan.cli.render import log_line

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        entries = facts.history(ctx, id_or_entity)[-limit:]
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "target": id_or_entity,
                    "entries": [dataclasses.asdict(entry) for entry in entries],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    if not entries:
        typer.echo(f"No history for {id_or_entity}.")
        return
    for entry in entries:
        typer.echo(log_line(entry))


@app.command()
@cli_command
def status(
    usage: Annotated[
        bool, typer.Option("--usage", help="Include hot/warm/cold recall usage breakdown.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Count what memory holds for this business and agent."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        report = facts.memory_status(ctx)
        bands = facts.usage_bands(ctx) if usage else None
    if json_out:
        payload = dataclasses.asdict(report)
        if bands is not None:
            payload["usage"] = dataclasses.asdict(bands)
        typer.echo(json.dumps(payload, sort_keys=True))
        return
    open_total = sum(report.facts.values())
    typer.echo(safe(f"Business {report.business}, agent {report.agent}"))
    typer.echo(
        f"Open facts: {open_total} (agent {report.facts.get('agent', 0)}, business "
        f"{report.facts.get('business', 0)}, global {report.facts.get('global', 0)})"
    )
    if bands is not None:
        typer.echo(f"Usage bands: hot {bands.hot}, warm {bands.warm}, cold {bands.cold}")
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


def _open_edge_targets(ctx: Context, fact_id: str) -> dict[str, list[str]]:
    """The facts `fact_id` points to (`related_to`, `part_of`, `derived_from`), still open."""
    from ingatan import facts
    from ingatan.facts._util import is_closed
    from ingatan.scope import find_fact

    targets: dict[str, list[str]] = {}
    for relation in facts.RELATIONS:
        found: list[str] = []
        for row in ctx.business.execute(
            "SELECT dst_id FROM edges WHERE src_id = ? AND relation = ?", (fact_id, relation)
        ):
            target = find_fact(ctx, str(row["dst_id"]))
            if target is not None and not is_closed(target[1]):
                found.append(str(row["dst_id"]))
        if found:
            targets[relation] = found
    return targets


def _review_one(ctx: Context, fact: _facts_mod.OverdueFact) -> bool:
    """Ask about one fact and apply the answer. False when the user quits."""
    from ingatan import facts
    from ingatan.facts._util import loads_list
    from ingatan.scope import find_fact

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
            # it is pinned, its basis, and how often it is to be checked again.
            old = find_fact(ctx, fact.id)
            carried: dict[str, Any] = {}
            was_pinned = False
            if old is not None:
                row = old[1]
                was_pinned = bool(row["pinned"])
                row_keys = tuple(row.keys())
                basis = str(row["basis"]) if "basis" in row_keys and row["basis"] else None
                carried = {
                    "entities": loads_list(str(row["entities"])),
                    "pinned": was_pinned,
                    "review_interval_days": row["review_interval_days"],
                    "kind": str(row["kind"]),
                    "slot": row["slot"],
                    "keywords": loads_list(str(row["keywords"])),
                }
                if basis is not None:
                    carried["basis"] = basis
                carried.update(_open_edge_targets(ctx, fact.id))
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
                if was_pinned:
                    new_found = find_fact(ctx, saved.fact_id)
                    if new_found is not None and not bool(new_found[1]["pinned"]):
                        try:
                            facts.set_pinned(ctx, saved.fact_id, True)
                        except ValidationError as exc:
                            typer.echo(
                                f"  Note: replacement {saved.fact_id} stayed unpinned: "
                                f"{one_line(exc.message)}"
                            )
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
    cold: Annotated[
        bool,
        typer.Option("--cold", help="Review cold facts (never recalled or unused for 60+ days)."),
    ] = False,
    limit: Annotated[int, typer.Option(help="At most this many facts.")] = 50,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Walk through facts past their review date (or `--cold`): confirm, update, retract or skip."""
    from ingatan import facts

    if limit < 1:
        raise ValidationError("--limit must be at least 1.")
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        due = facts.cold_facts(ctx, limit=limit) if cold else facts.overdue_facts(ctx, limit=limit)
        if not due:
            typer.echo("No cold facts found." if cold else "No fact is past its review date.")
            return
        label = "cold" if cold else "due"
        if list_only or not is_interactive():
            for fact in due:
                typer.echo(
                    f"{fact.id}\t{fact.tier}\t{label} {fact.review_after[:10]}\t"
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
        heading = "cold fact(s)" if cold else "fact(s) past their review date"
        typer.echo(f"{len(due)} {heading}. {REVIEW_MENU}.")
        for position, fact in enumerate(due, start=1):
            typer.echo("")
            due_date = fact.review_after[:10]
            typer.echo(f"[{position}/{len(due)}] {fact.id}  [{fact.tier}]  {label} {due_date}")
            typer.echo(f"    {safe(fact.text)}")
            if not _review_one(user_ctx, fact):
                typer.echo("Stopped. Every answer so far is saved and can be undone.")
                return
    typer.echo("Done. `ingatan log` lists what changed; `ingatan undo ID` takes it back.")


@app.command("gaps")
@cli_command
def gaps_command(
    clear: Annotated[
        bool, typer.Option("--clear", help="Empty the recorded recall misses.")
    ] = False,
    limit: Annotated[int, typer.Option("--limit", min=1, help="Maximum entries to show.")] = 50,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """List queries that returned nothing (opt-in `[stats] record_misses = true`), or clear them."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        if clear:
            removed = facts.clear_gaps(ctx)
            typer.echo(f"Cleared {removed} recorded recall miss(es).")
            return
        items = facts.list_gaps(ctx, limit=limit)
        if not items:
            note = (
                "No recall misses recorded."
                if ctx.scope.record_misses
                else "No recall misses recorded (set `[stats] record_misses = true` to log them)."
            )
            typer.echo(note)
            return
        for item in items:
            typer.echo(f"{item.count}\t{item.last_at[:10]}\t{safe(item.words)}")


@app.command("slots")
@cli_command
def slots_command(
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """List slot keys that currently hold more than one open fact."""
    from ingatan import search, timeutil

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        now = timeutil.iso(timeutil.now())
        grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for conn in ctx.connections():
            rows = conn.execute(
                f"SELECT id, tier, slot, text FROM facts "
                f"WHERE slot IS NOT NULL AND {search.is_valid_sql()} AND {ctx.visible_sql(conn)} "
                "ORDER BY tier, slot, valid_from DESC, seq DESC",
                {"now": now, **ctx.params},
            ).fetchall()
            for r in rows:
                grouped.setdefault((str(r["tier"]), str(r["slot"])), []).append(
                    (str(r["id"]), str(r["text"]))
                )
        multi = [(k, items) for k, items in sorted(grouped.items()) if len(items) > 1]
        if not multi:
            typer.echo("No slot has more than one open fact.")
            return
        for (tier, slot_name), items in multi:
            typer.echo(f"{slot_name} [{tier}] ({len(items)} open facts):")
            for fid, text in items:
                typer.echo(f"  {fid}\t{shorten(text, 120)}")


@app.command("rate")
@cli_command
def rate_command(
    fact_id: Annotated[str, typer.Argument(help="Id of the fact to rate.")],
    outcome: Annotated[str, typer.Argument(help="'helpful' or 'misleading'.")],
    reason: Annotated[str, typer.Option("--reason", "-r", help="Why it helped or misled.")] = "",
    session: Annotated[
        str | None, typer.Option("--session", help="Optional session identifier.")
    ] = None,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Rate a recalled fact as helpful or misleading (auditable and undoable)."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        result = facts.rate(ctx, fact_id, outcome, reason=reason, session=session)
    typer.echo(one_line(result.message))
