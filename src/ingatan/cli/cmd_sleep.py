"""`ingatan sleep --once`: one ephemeral consolidation cycle (G8)."""

from __future__ import annotations

import typer

from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command, open_ctx


@app.command("sleep")
@cli_command
def sleep_once(
    business: BusinessOption = None,
    agent: AgentOption = None,
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stdout report."),
) -> None:
    """Run one bounded sleep cycle (lease-guarded). Prints the report."""
    from ingatan.episodes.sleep import run_once

    ctx = open_ctx(business, agent)
    try:
        report = run_once(ctx)
        if report.acquired_lease and ctx.scope.sync_rules_file and not ctx.scope.read_only:
            from ingatan.brief.rules_file import sync_rules_file

            sync_rules_file(ctx)
    finally:
        ctx.close()
    if quiet:
        return
    if report.acquired_lease:
        typer.echo(
            f"sleep: acquired lease, decayed {report.decayed}, "
            f"folded {report.folded}, distilled {report.distilled}"
        )
    else:
        typer.echo("sleep: lease busy, nothing to do")
