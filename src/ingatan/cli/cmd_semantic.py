from __future__ import annotations

from typing import Annotated

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    alias_app,
    app,
    cli_command,
    embeddings_app,
    open_ctx,
)
from ingatan.cli.render import one_line, safe
from ingatan.errors import NotFoundError

# ---- reindex, alias, link, pin -------------------------------------------------------


@app.command()
@cli_command
def reindex(
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Recompute embeddings even if already indexed for this model."
        ),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Compute or refresh semantic embeddings for all valid facts and ingested notes."""
    from ingatan.cli import setup as setup_steps

    with open_ctx(business=business, agent=agent) as ctx:
        provider = ctx.scope.embeddings.provider
        if provider == "none":
            typer.echo(
                "Embeddings are disabled (provider = 'none'). "
                "Enable [embeddings] in .ingatan.toml or ~/.ingatan/config.toml "
                "(or set INGATAN_EMBED_PROVIDER) first. For the offline local model, "
                "run `ingatan embeddings pull` once."
            )
            return
        report = setup_steps.reindex_and_report(ctx, provider, typer.echo, force=force)
    if report.errors > 0:
        if report.last_error:
            typer.echo(f"ingatan: embedding error: {one_line(report.last_error)}", err=True)
        raise typer.Exit(1)


@embeddings_app.command("pull")
@cli_command
def embeddings_pull(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            metavar="NAME",
            help="Local model to download. Default: the configured one, else the built-in default.",
        ),
    ] = None,
) -> None:
    """Download the local embedding model once and verify its checksums.

    Nothing is downloaded except by this command and the two that run it for you
    (`embeddings enable` and `setup`). The server itself never downloads anything: without
    the model it simply answers from the word index.
    """
    from ingatan.cli import setup as setup_steps
    from ingatan.scope import load_embeddings
    from ingatan.search import local as local_models

    cfg = load_embeddings()
    name = (model or (cfg.model if cfg.provider == "local" else "")).strip()
    spec = local_models.resolve(name)
    folder = local_models.model_folder(cfg.model_dir, spec)
    typer.echo(f"Model:  {spec.name} ({spec.summary})")
    typer.echo(f"Folder: {folder}")

    fetched = setup_steps.pull_model(spec, cfg.model_dir, lambda line: typer.echo(line, err=True))
    if fetched:
        size = sum(path.stat().st_size for path in fetched) / 1e6
        typer.echo(f"Downloaded {len(fetched)} file(s), {size:.0f} MB. Checksums verified.")
    else:
        typer.echo("Already present and verified. Nothing was downloaded.")
    missing = local_models.missing_packages()
    if missing:
        typer.echo(
            f"Still needed: the packages {', '.join(missing)}. "
            f"Install them in the environment Ingatan runs in: {local_models.INSTALL_HINT}"
        )
    configured_model = cfg.model.strip().casefold() or local_models.DEFAULT_LOCAL_MODEL
    if cfg.provider != "local" or configured_model != spec.name:
        typer.echo(
            "To use it, set this in .ingatan.toml or in config.toml of the data folder:\n"
            "  [embeddings]\n"
            '  provider = "local"\n'
            f'  model = "{spec.name}"'
        )
    typer.echo("Then run `ingatan reindex` to embed the facts that already exist.")


@embeddings_app.command("enable")
@cli_command
def embeddings_enable(
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            metavar="NAME",
            help="Local model to use. Default: the configured one, else the built-in default.",
        ),
    ] = None,
    use_home_config: Annotated[
        bool,
        typer.Option(
            "--global",
            help="Write the setting to config.toml of the data folder (every project) "
            "instead of .ingatan.toml here.",
        ),
    ] = False,
    reindex_facts: Annotated[
        bool,
        typer.Option(
            "--reindex/--no-reindex",
            help="Embed the facts that already exist once the model is switched on.",
        ),
    ] = True,
) -> None:
    """Switch semantic search on in one step: model, setting, vectors.

    Downloads the local model if it is not on disk, sets `provider = "local"`, embeds the
    facts that already exist and checks the result. It needs the packages of the `vector`
    extra and stops before downloading anything when they are missing.
    """
    from ingatan.cli import setup as setup_steps

    setup_steps.enable_semantic(
        model=model, use_home_config=use_home_config, reindex=reindex_facts, echo=typer.echo
    )


@embeddings_app.command("serve")
@cli_command
def embeddings_serve(
    idle_seconds: Annotated[
        int | None,
        typer.Option(
            "--idle-seconds",
            min=0,
            help="Leave after this many seconds without a request (0 = stay). "
            "Default: idle_unload_seconds of the configuration.",
        ),
    ] = None,
) -> None:
    """Run the shared model process in the foreground (`[embeddings] shared`).

    One process holds the local model for every Ingatan server of this data folder. A
    server with `shared = true` starts it by itself; this command is for running it by
    hand. It listens on 127.0.0.1 only and never downloads a model.
    """
    from ingatan.scope import data_home, load_embeddings
    from ingatan.search import local as local_models
    from ingatan.search import shared as shared_process

    existing = shared_process.status()
    if existing is not None:
        typer.echo(
            f"A shared model process is already running (pid {existing.pid}, port {existing.port})."
        )
        return
    idle = load_embeddings().idle_unload_seconds if idle_seconds is None else idle_seconds
    leaves = f"leaves after {idle}s without a request" if idle > 0 else "stays until stopped"
    typer.echo(f"Serving vectors on 127.0.0.1 for {data_home()}; {leaves}.")
    local_models.limit_math_threads()
    shared_process.serve(idle_unload_seconds=idle)
    typer.echo("The shared model process has stopped.")


@embeddings_app.command("stop")
@cli_command
def embeddings_stop() -> None:
    """Ask the shared model process of this data folder to leave."""
    from ingatan.search import shared as shared_process

    if shared_process.stop():
        typer.echo("Stopped the shared model process.")
    else:
        typer.echo("The shared model process is not running.")


@alias_app.command("add")
@cli_command
def alias_add(
    term: Annotated[str, typer.Argument(help="Short alias, acronym, or local term (e.g. 'LP').")],
    canonical: Annotated[str, typer.Argument(help="Canonical phrase (e.g. 'landing page').")],
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Register a project-scoped alias pair for bidirectional recall expansion."""
    from ingatan import search

    with open_ctx(business=business, agent=agent) as ctx:
        t, c = search.add_alias(ctx, term, canonical)
        typer.echo(safe(f"Saved alias in {ctx.scope.business}: {t} <-> {c}"))


@alias_app.command("list")
@cli_command
def alias_list(business: BusinessOption = None, agent: AgentOption = None) -> None:
    """List all glossary aliases in the configured business."""
    from ingatan import search

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        items = search.list_aliases(ctx)
        if not items:
            typer.echo("No aliases configured.")
            return
        for term, canonical in items:
            typer.echo(safe(f"{term}  <->  {canonical}"))


@alias_app.command("remove")
@cli_command
def alias_remove(
    term: Annotated[str, typer.Argument(help="Alias term to remove.")],
    canonical: Annotated[
        str | None, typer.Argument(help="Optional specific canonical phrase to remove.")
    ] = None,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove one or all alias mappings for a term."""
    from ingatan import search

    with open_ctx(business=business, agent=agent) as ctx:
        removed = search.remove_alias(ctx, term, canonical)
    if removed == 0:
        raise NotFoundError(f"No alias for '{term}'. Run `ingatan alias list` to see them.")
    typer.echo(f"Removed {removed} alias mapping(s) for '{term}'.")


@app.command()
@cli_command
def link(
    src_id: Annotated[str, typer.Argument(help="Source fact id.")],
    dst_id: Annotated[str, typer.Argument(help="Target fact id.")],
    relation: Annotated[
        str, typer.Option("--relation", "-r", help="Edge relation: related_to or part_of.")
    ] = "related_to",
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Link two complementary facts (also resolves any open conflict between them)."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        created = facts.link_facts(ctx, src_id, dst_id, relation=relation)
    if created:
        typer.echo(f"Linked {src_id} -[{relation}]-> {dst_id}.")
    else:
        typer.echo(f"Link already exists: {src_id} -[{relation}]-> {dst_id}.")


@app.command()
@cli_command
def unlink(
    src_id: Annotated[str, typer.Argument(help="Source fact id.")],
    dst_id: Annotated[str, typer.Argument(help="Target fact id.")],
    relation: Annotated[
        str | None, typer.Option("--relation", "-r", help="Only remove this relation type.")
    ] = None,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove relation edges between two facts."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        removed = facts.unlink_facts(ctx, src_id, dst_id, relation=relation)
    if removed == 0:
        typer.echo(f"No edge found between {src_id} and {dst_id}.")
    else:
        typer.echo(f"Removed {removed} edge(s) between {src_id} and {dst_id}.")


@app.command()
@cli_command
def pin(
    fact_id: Annotated[str, typer.Argument(help="Fact id to pin.")],
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Pin a fact so it stays prioritized in `brief` and boosted in `recall`."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        facts.set_pinned(ctx, fact_id, True)
    typer.echo(f"Pinned {fact_id}.")


@app.command()
@cli_command
def unpin(
    fact_id: Annotated[str, typer.Argument(help="Fact id to unpin.")],
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove the pin from a fact."""
    from ingatan import facts

    with open_ctx(business=business, agent=agent) as ctx:
        facts.set_pinned(ctx, fact_id, False)
    typer.echo(f"Unpinned {fact_id}.")
