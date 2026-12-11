"""`ingatan demo`: one-command try-it (from EverOS `everos demo`, G10).

Opens an isolated temporary data folder, writes two facts, recalls them and
prints the ids. Nothing in `~/.ingatan` is touched. Pass `--keep` to leave
the folder behind and print its path.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

import typer

from ingatan import facts, search
from ingatan.cli._shared import app, cli_command
from ingatan.scope import EmbeddingConfig, Scope, open_context


@app.command("demo")
@cli_command
def demo(
    keep: Annotated[
        bool,
        typer.Option("--keep", help="Keep the temporary demo folder (print its path)."),
    ] = False,
) -> None:
    """Try Ingatan in an isolated folder: remember + recall, no key, no model."""
    ctx_cm = tempfile.TemporaryDirectory(prefix="ingatan-demo-")
    tmp = Path(ctx_cm.name)
    ctx = open_context(
        Scope(
            business="demo",
            agent="demo",
            home=tmp,
            embeddings=EmbeddingConfig(provider="none"),
        )
    )
    try:
        r1 = facts.remember(
            ctx,
            "Harga kopi susu naik jadi Rp 18.000 mulai Senin.",
            keywords=["harga", "kopi", "menu"],
            entities=["kopi susu"],
            tier="business",
        )
        r2 = facts.remember(
            ctx,
            "Toko buka jam 08.00 sampai 21.00 setiap hari.",
            keywords=["jam", "buka"],
            entities=["toko"],
            tier="business",
        )
        assert r1.fact_id and r2.fact_id
        hit = search.recall(ctx, "harga kopi susu", touch=False).facts
        typer.echo(f"remember -> {r1.fact_id}, {r2.fact_id}")
        typer.echo(f"recall 'harga kopi susu' -> {[h.id for h in hit]}")
        typer.echo("OK. Memory moved remember -> recall with no API key.")
        if keep:
            ctx.close()
            typer.echo(f"demo folder kept at: {tmp}")
            ctx_cm.cleanup = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        ctx.close()
        ctx_cm.cleanup()
