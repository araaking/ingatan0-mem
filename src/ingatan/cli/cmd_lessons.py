"""`ingatan lessons`: deterministic, read-only time-decayed lessons report."""

from __future__ import annotations

import dataclasses
import json
from typing import Annotated

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    _resolve,
    app,
    cli_command,
    require_database,
)
from ingatan.cli.render import safe
from ingatan.errors import ValidationError


@app.command("lessons")
@cli_command
def lessons_command(
    half_life_days: Annotated[
        float,
        typer.Option(
            "--half-life-days",
            min=0.1,
            help="Exponential decay half-life in days for feedback scoring.",
        ),
    ] = 30.0,
    min_corroboration: Annotated[
        int,
        typer.Option(
            "--min-corroboration",
            min=1,
            help="Minimum positive ratings for a fact to appear under Preferred sources.",
        ),
    ] = 2,
    max_dead_ends: Annotated[
        int,
        typer.Option(
            "--max-dead-ends",
            min=0,
            help="Maximum number of recurring recall misses to include.",
        ),
    ] = 10,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            help="Output format: markdown or json.",
        ),
    ] = "markdown",
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Print a read-only, deterministic lessons report over live visible memory."""
    fmt = output_format.strip().casefold()
    if fmt not in ("markdown", "json"):
        raise ValidationError(
            f"Unknown lessons format {output_format!r}. Use 'markdown' or 'json'."
        )
    from ingatan.facts.lessons import build_lessons, render_lessons_markdown
    from ingatan.scope import open_context

    scope = _resolve(agent=agent, business=business)
    require_database(scope.home, scope.business)
    ro_scope = dataclasses.replace(scope, read_only=True)
    with open_context(ro_scope) as ctx:
        report = build_lessons(
            ctx,
            half_life_days=half_life_days,
            min_corroboration=min_corroboration,
            max_dead_ends=max_dead_ends,
        )
    if fmt == "json":
        payload = {
            "reference": report.reference,
            "half_life_days": report.half_life_days,
            "min_corroboration": report.min_corroboration,
            "counts": dict(report.counts),
            "preferred": [dataclasses.asdict(item) for item in report.preferred],
            "tentative": [dataclasses.asdict(item) for item in report.tentative],
            "contested": [dataclasses.asdict(item) for item in report.contested],
            "dead_ends": [dataclasses.asdict(item) for item in report.dead_ends],
            "corrections": [dataclasses.asdict(item) for item in report.corrections],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    typer.echo(safe(render_lessons_markdown(report), keep_newlines=True), nl=False)
