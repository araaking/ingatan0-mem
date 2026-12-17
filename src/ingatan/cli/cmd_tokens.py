from __future__ import annotations

from typing import Annotated

import typer

from ingatan.cli._shared import (
    cli_command,
    token_app,
)
from ingatan.cli.render import safe
from ingatan.scope import (
    data_home,
)

# ---- token ---------------------------------------------------------------------------


@token_app.command("add")
@cli_command
def token_add(
    business: Annotated[str, typer.Option(help="Business the token gives access to.")],
    agent: Annotated[str, typer.Option(help="Agent name the token acts as.")],
    label: Annotated[str, typer.Option(help="Free text to tell tokens apart.")] = "",
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only", help="Restrict the token to read-only tools (brief, recall, history)."
        ),
    ] = False,
) -> None:
    """Create a token. It is shown once and only its hash is stored."""
    from ingatan import tokens as token_store

    raw, record = token_store.add(data_home(), business, agent, label, read_only=read_only)
    mode = " (read-only)" if record.read_only else ""
    typer.echo(
        f"Created token {record.id} for business {record.business}, agent {record.agent}{mode}."
    )
    typer.echo("Copy it now. It cannot be shown again:")
    typer.echo(raw)


@token_app.command("list")
@cli_command
def token_list() -> None:
    """List tokens: id, business, agent, created, label. Never the token itself."""
    from ingatan import tokens as token_store

    records = token_store.list_tokens(data_home())
    if not records:
        typer.echo("No tokens. Create one with `ingatan token add`.")
    for r in records:
        mode = "  [read-only]" if r.read_only else ""
        typer.echo(safe(f"{r.id}  {r.business}  {r.agent}  {r.created}{mode}  {r.label}".rstrip()))


@token_app.command("revoke")
@cli_command
def token_revoke(
    token_id: Annotated[str, typer.Argument(help="Token id, from `token list`.")],
) -> None:
    """Remove a token. A running server stops accepting it on its next request."""
    from ingatan import tokens as token_store

    record = token_store.revoke(data_home(), token_id)
    typer.echo(f"Revoked {record.id} (business {record.business}, agent {record.agent}).")
