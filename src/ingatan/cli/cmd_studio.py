"""CLI command `ingatan studio`: read-only local web UI over Ingatan memory."""

from __future__ import annotations

import dataclasses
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
from ingatan.errors import ConfigError
from ingatan.scope import is_loopback_host, open_context
from ingatan.studio import serve_studio


@app.command("studio")
@cli_command
def studio(
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Port to bind (default 8766)."),
    ] = 8766,
    host: Annotated[
        str,
        typer.Option(
            "--host",
            help="Bind address (loopback only unless --allow-non-loopback is passed).",
        ),
    ] = "127.0.0.1",
    allow_non_loopback: Annotated[
        bool,
        typer.Option(
            "--allow-non-loopback",
            help="Explicitly allow binding to a non-loopback host (unauthenticated).",
        ),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Serve the read-only, zero-JS Studio web UI for inspecting facts and notes."""
    if not is_loopback_host(host) and not allow_non_loopback:
        raise ConfigError(
            f"Studio is unauthenticated and refuses to bind to non-loopback host {host!r} "
            "by default. Pass --allow-non-loopback to expose it explicitly."
        )
    scope = _resolve(agent=agent, business=business)
    require_database(scope.home, scope.business)
    ro_scope = dataclasses.replace(scope, read_only=True)
    with open_context(ro_scope) as ctx:
        typer.echo(f"Ingatan Studio (read-only): http://{host}:{port}/", err=True)
        serve_studio(ctx, port=port, host=host, allow_non_loopback=allow_non_loopback)
