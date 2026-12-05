from __future__ import annotations

from typing import Annotated, Any

import typer

from ingatan import audit, facts, proposals
from ingatan.cli import review as review_ui
from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    cli_command,
    conflicts_app,
)
from ingatan.cli.conflicts import (
    compute_report,
    open_conflicts,
    prune_conflicts,
    render_report,
    scan_conflicts,
)
from ingatan.cli.render import one_line, safe, shorten
from ingatan.errors import ConfigError, IngatanError, ValidationError
from ingatan.facts import review as review_logic
from ingatan.scope import (
    Context,
    find_fact,
)


def _open(agent: str | None = None, business: str | None = None) -> Any:  # pyright: ignore[reportMissingParameterType]
    from ingatan.cli import commands

    return commands._open(agent, business)


def _is_interactive() -> bool:
    from ingatan.cli import commands

    return commands._is_interactive()


@conflicts_app.callback()
@cli_command
def conflicts_main(
    context: typer.Context,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Report how many conflict candidates were resolved (NFR-9), from the audit log."""
    if context.invoked_subcommand is not None:
        return
    with _open(agent, business) as ctx:
        report = compute_report(audit.entries(ctx))
    typer.echo(render_report(report))


@conflicts_app.command("list")
@cli_command
def conflicts_list(agent: AgentOption = None, business: BusinessOption = None) -> None:
    """List currently open conflict pairs between valid facts."""
    with _open(agent, business) as ctx:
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
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report matching pairs without writing them.")
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Scan existing valid facts for unflagged conflicts (e.g. after bulk import)."""
    with _open(agent, business) as ctx:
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
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report legacy false positives without closing them."),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Re-evaluate open conflicts with current rules and dismiss false positives without linking."""
    with _open(agent, business) as ctx:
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


def _review_forget(ctx: Context, pair: review_logic.OpenConflict) -> None:
    """Forget one fact of the pair, with the question and the confirmation `forget` has."""
    side: str | None = None
    while side is None:
        side = review_ui.parse_side(str(typer.prompt("Forget which one? (newer/older)")))
    fact_id = pair.newer_id if side == "newer" else pair.older_id
    found = find_fact(ctx, fact_id)
    if found is None:
        typer.echo("  That fact is no longer there.")
        return
    row = found[1]
    typer.echo(safe(f"  {fact_id}  [{row['tier']}]  {row['agent']}"))
    typer.echo(f"      {shorten(str(row['text']), 300)}")
    if not typer.confirm("Forget this fact for good? This cannot be undone."):
        typer.echo("  Nothing was forgotten.")
        return
    facts.forget(ctx, fact_id, by_user=True)
    typer.echo(f"  Forgotten {fact_id}. Its content is gone from the database and the log.")


def _review_answer() -> review_ui.Answer:
    """One understood answer from the terminal. A capital F is refused: see below."""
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
    apply: Annotated[
        str | None,
        typer.Option(
            "--apply",
            metavar="ACTION",
            help=f"Answer without asking: {', '.join(review_logic.ACTIONS)}. Needs --all.",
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
    if apply is not None and apply not in review_logic.ACTIONS:
        raise ValidationError(
            f"Unknown action {apply!r}. Use one of: {', '.join(review_logic.ACTIONS)}."
        )
    if every_pair and apply is None:
        raise ConfigError("--all goes with --apply ACTION: it says which answer to give.")
    with _open(agent, business) as ctx:
        pairs = review_logic.open_pairs(ctx)
        if not pairs:
            typer.echo("No open conflicts.")
            return
        if apply is not None and not every_pair:
            raise ConfigError(
                f"--apply {apply} would change every open pair ({len(pairs)} now). "
                "Add --all to confirm that."
            )
        if apply is None and not _is_interactive():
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
                    _review_forget(ctx, pair)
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
