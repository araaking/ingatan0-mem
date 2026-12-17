"""`ingatan sleep --once`: one ephemeral consolidation cycle (G8)."""

from __future__ import annotations

import typer

from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command, open_ctx


@app.command("sleep")
@cli_command
def sleep_once(
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Run one bounded sleep cycle (lease-guarded). Prints the report."""
    from ingatan.episodes.sleep import run_once

    ctx = open_ctx(business, agent)
    try:
        report = run_once(ctx)
    finally:
        ctx.close()
    if report.acquired_lease:
        typer.echo(f"sleep: acquired lease, decayed {report.decayed}, folded {report.folded}")
    else:
        typer.echo("sleep: lease busy, nothing to do")
