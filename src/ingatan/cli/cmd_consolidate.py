"""`ingatan consolidate`: inspect consolidation work or run an LLM-assisted pass (F13)."""

from __future__ import annotations

from typing import Annotated

import typer

from ingatan.cli._shared import AgentOption, BusinessOption, app, cli_command, open_ctx
from ingatan.cli.render import one_line, safe
from ingatan.extract.consolidate import consolidate_with_llm
from ingatan.facts.consolidate import (
    DEFAULT_CONSOLIDATE_BUDGET,
    finish_pass,
    is_due,
    preview_work,
    start_pass,
)


@app.command("consolidate")
@cli_command
def consolidate_command(
    llm_mode: Annotated[
        bool,
        typer.Option(
            "--llm",
            help="Run the work list through the model configured under [llm] (proposals only).",
        ),
    ] = False,
    start: Annotated[
        bool,
        typer.Option(
            "--start",
            help="Open a pass and print its work list. Without it the list is a read-only preview.",
        ),
    ] = False,
    status_only: Annotated[
        bool,
        typer.Option("--status", help="Only report whether a pass is due; change nothing."),
    ] = False,
    done: Annotated[
        int | None,
        typer.Option("--done", min=1, help="Close an open consolidation pass by id."),
    ] = None,
    budget: Annotated[
        int,
        typer.Option("--budget", min=100, help="Token budget for the rendered work list."),
    ] = DEFAULT_CONSOLIDATE_BUDGET,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Preview the work list, start (`--start`) or finish (`--done`) a pass, or run `--llm`."""
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        if done is not None:
            res = finish_pass(ctx, done)
            typer.echo(one_line(res.message))
            return
        if status_only:
            due = is_due(ctx)
            if due.due:
                typer.echo(due.brief_line())
            else:
                typer.echo(
                    f"Not due yet (new_facts={due.new_facts}, hours={due.hours_elapsed:.1f}, "
                    f"conflicts={due.conflicts}, check_first={due.check_first}, "
                    f"twins={due.twins}, corrections={due.corrections}, groups={due.groups})."
                )
            return
        if llm_mode:
            report = consolidate_with_llm(ctx, token_budget=budget)
            typer.echo(
                f"Consolidation pass #{report.pass_id} via {one_line(report.model)}: "
                f"{report.proposed} proposal(s) queued, {report.skipped} skipped."
            )
            return
        if start:
            work = start_pass(ctx, token_budget=budget)
            typer.echo(safe(work.text, keep_newlines=True))
            return
        typer.echo(safe(preview_work(ctx, token_budget=budget), keep_newlines=True))
