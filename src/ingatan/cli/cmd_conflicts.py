from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    cli_command,
    conflicts_app,
    is_interactive,
    open_ctx,
)
from ingatan.cli.render import one_line, safe, shorten
from ingatan.errors import ConfigError, IngatanError, ValidationError

if TYPE_CHECKING:
    from ingatan.facts import review as review_logic
    from ingatan.scope import Context

_GROUP_AGENT = "ingatan.conflicts.agent"
_GROUP_BUSINESS = "ingatan.conflicts.business"
_REVIEW_ACTIONS_HELP = "keep_both, keep_newer, keep_older, dismiss"


def _open_conflicts_ctx(
    context: typer.Context,
    business: str | None,
    agent: str | None,
    *,
    must_exist: bool = False,
) -> Context:
    """Open the context of a subcommand: its own `--business` / `--agent` win, then the ones
    given to the group (`ingatan conflicts --business NAME list`), which the group callback
    keeps in the click context. Dropping them would act on the project's business."""
    meta = context.meta  # shared by the whole command chain
    return open_ctx(
        business=business if business is not None else meta.get(_GROUP_BUSINESS),
        agent=agent if agent is not None else meta.get(_GROUP_AGENT),
        must_exist=must_exist,
    )


@conflicts_app.callback()
@cli_command
def conflicts_main(
    context: typer.Context,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Report how many conflict candidates were resolved (NFR-9), from the audit log."""
    if context.invoked_subcommand is not None:
        context.meta[_GROUP_AGENT] = agent
        context.meta[_GROUP_BUSINESS] = business
        return
    from ingatan import audit
    from ingatan.cli.conflicts import compute_report, render_report

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        report = compute_report(audit.entries(ctx))
    typer.echo(render_report(report))


@conflicts_app.command("list")
@cli_command
def conflicts_list(
    context: typer.Context, agent: AgentOption = None, business: BusinessOption = None
) -> None:
    """List currently open conflict pairs between valid facts."""
    from ingatan.cli.conflicts import open_conflicts

    with _open_conflicts_ctx(context, business, agent, must_exist=True) as ctx:
        items = open_conflicts(ctx)
        if not items:
            typer.echo("No open conflicts.")
            return
        for item in items:
            typer.echo(f"#{item.id}  {item.fact_a} <-> {item.fact_b}  ({item.created_at[:10]})")
            typer.echo(f"    A [{item.fact_a}]: {shorten(item.text_a, 100)}")
            typer.echo(f"    B [{item.fact_b}]: {shorten(item.text_b, 100)}")


@conflicts_app.command("scan")
@cli_command
def conflicts_scan(
    context: typer.Context,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report matching pairs without writing them.")
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Scan existing valid facts for unflagged conflicts (e.g. after bulk import)."""
    from ingatan.cli.conflicts import scan_conflicts

    with _open_conflicts_ctx(context, business, agent, must_exist=True) as ctx:
        res = scan_conflicts(ctx, dry_run=dry_run)
        if dry_run:
            typer.echo(
                f"Scanned {res.facts_scanned} fact(s): "
                f"found {res.pairs_found} candidate pair(s) (dry run)."
            )
        else:
            typer.echo(
                f"Scanned {res.facts_scanned} fact(s): found {res.pairs_found}, "
                f"recorded {res.pairs_recorded} new conflict pair(s)."
            )
        for a, b in res.pairs:
            typer.echo(f"  {a} <-> {b}")


@conflicts_app.command("prune")
@cli_command
def conflicts_prune(
    context: typer.Context,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report legacy false positives without closing them."),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Re-evaluate open conflicts with current rules and dismiss false positives without linking."""
    from ingatan.cli.conflicts import prune_conflicts

    with _open_conflicts_ctx(context, business, agent, must_exist=True) as ctx:
        res = prune_conflicts(ctx, dry_run=dry_run)
    remaining = res.pairs_checked - res.false_positives
    if dry_run:
        typer.echo(
            f"Checked {res.pairs_checked} open pair(s): {res.false_positives} false positive(s) "
            f"would be dismissed, {remaining} would remain open (dry run)."
        )
        for pair_id, newer_id, older_id in res.pairs:
            typer.echo(f"  #{pair_id}  {newer_id} <-> {older_id}")
        return
    typer.echo(
        f"Checked {res.pairs_checked} open pair(s): dismissed {res.pairs_pruned} false positive(s) "
        f"(not linked), {remaining} still open."
    )


def _review_forget(ctx: Context, pair: review_logic.OpenConflict) -> bool:
    """Forget one fact of the pair, with the question and confirmation `forget` has.

    Returns True when a fact was actually forgotten, False otherwise.
    """
    from ingatan import facts
    from ingatan.cli import review as review_ui
    from ingatan.scope import find_fact

    side: str | None = None
    while side is None:
        side = review_ui.parse_side(str(typer.prompt("Forget which one? (newer/older)")))
    fact_id = pair.newer_id if side == "newer" else pair.older_id
    found = find_fact(ctx, fact_id)
    if found is None:
        typer.echo("  That fact is no longer there.")
        return False
    row = found[1]
    typer.echo(safe(f"  {fact_id}  [{row['tier']}]  {row['agent']}"))
    typer.echo(f"      {shorten(str(row['text']), 300)}")
    if not typer.confirm("Forget this fact for good? This cannot be undone."):
        typer.echo("  Nothing was forgotten.")
        return False
    result = facts.forget(ctx, fact_id, by_user=True)
    typer.echo(f"  Forgotten {fact_id}. Its content is gone from the database and the log.")
    if result.same_text_facts:
        typer.echo(
            f"  The same statement is still stored as {', '.join(result.same_text_facts)} "
            "(not removed): forget those too if it must be gone."
        )
    return True


def _review_answer() -> Any:
    """One understood answer from the terminal. A capital F is refused: see below."""
    from ingatan.cli import review as review_ui

    while True:
        answer = review_ui.parse_answer(str(typer.prompt("Answer", default="", show_default=False)))
        if answer is None:
            typer.echo(f"  {review_ui.MENU}")
        elif answer.letter == "f" and answer.for_all:
            typer.echo("  Forgetting is never applied to several pairs. Type f for this pair.")
        else:
            return answer


@conflicts_app.command("review")
@cli_command
def conflicts_review(
    context: typer.Context,
    apply: Annotated[
        str | None,
        typer.Option(
            "--apply",
            metavar="ACTION",
            help=f"Answer without asking: {_REVIEW_ACTIONS_HELP}. Needs --all.",
        ),
    ] = None,
    every_pair: Annotated[
        bool, typer.Option("--all", help="With --apply: yes, change every open pair.")
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Go through the open conflict pairs and settle each one, without typing a fact id.

    For each pair both facts are shown in full and one answer is asked: keep both (they are
    linked), let the newer or the older replace the other, forget one, or skip. Every answer
    but forget goes through `confirm` or `supersede`, so it is logged and `ingatan undo`
    takes it back. Forgetting asks for its own confirmation and is never applied in bulk.
    """
    from ingatan import proposals
    from ingatan.cli import review as review_ui
    from ingatan.facts import review as review_logic

    if apply is not None and apply not in review_logic.ACTIONS:
        raise ValidationError(
            f"Unknown action {apply!r}. Use one of: {', '.join(review_logic.ACTIONS)}."
        )
    if every_pair and apply is None:
        raise ConfigError("--all goes with --apply ACTION: it says which answer to give.")
    with _open_conflicts_ctx(context, business, agent, must_exist=True) as ctx:
        pairs = review_logic.open_pairs(ctx)
        if not pairs:
            typer.echo("No open conflicts.")
            return
        if apply is not None and not every_pair:
            raise ConfigError(
                f"--apply {apply} would change every open pair ({len(pairs)} now). "
                "Add --all to confirm that."
            )
        if apply is None and not is_interactive():
            raise ConfigError(
                "conflicts review asks one question per pair, and there is no terminal to ask "
                f"on. Pass --apply ACTION --all ({', '.join(review_logic.ACTIONS)})."
            )
        for_the_rest = apply
        resolved = failed = 0
        if for_the_rest is None:
            typer.echo(review_ui.MENU)
        for position, pair in enumerate(pairs, start=1):
            if not review_ui.still_open(ctx, pair):
                typer.echo(f"Pair #{pair.id} was settled by an earlier answer.")
                continue
            typer.echo("")
            for line in review_ui.describe(ctx, pair, position, len(pairs)):
                typer.echo(line)
            action = for_the_rest
            if action is None:
                answer = _review_answer()
                if answer.letter == "q":
                    break
                if answer.letter == "s":
                    continue
                if answer.letter != "f":
                    action = review_ui.ANSWERS[answer.letter]
                    if answer.for_all:
                        for_the_rest = action
            # One pair that cannot be changed (a fact that is not the caller's to replace,
            # one that was closed a moment ago) is said and left open. The rest of the pass
            # goes on: the pairs behind it have nothing to do with it.
            try:
                if action is None:
                    if _review_forget(ctx, pair):
                        resolved += 1
                    continue
                outcome = review_logic.resolve_pair(ctx, pair, action)
                if outcome.proposal_id is not None:
                    # Approval mode queues the change. The person at this terminal is the
                    # approver, so asking again in `proposals approve` would be asking twice.
                    proposals.approve(ctx, outcome.proposal_id)
                    typer.echo(f"  {one_line(outcome.message)} Approved here.")
                else:
                    typer.echo(f"  {one_line(outcome.message)}")
            except IngatanError as exc:
                failed += 1
                typer.echo(f"  Not changed: {one_line(exc.message)}")
                continue
            if not outcome.message.startswith("Skipped"):
                resolved += 1
        left = len(review_logic.open_pairs(ctx))
    typer.echo("")
    typer.echo(f"{resolved} pair(s) resolved, {left} still open.")
    if failed:
        typer.echo(f"ingatan: {failed} pair(s) could not be changed (see above).", err=True)
        raise typer.Exit(1)
