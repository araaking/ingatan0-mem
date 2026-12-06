"""CLI command group. Imported by `commands` so its decorators register."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from ingatan import facts
from ingatan.cli import doctor as doctor_checks
from ingatan.cli import setup as setup_steps
from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    _import,
    _pick_business,
    _serve,
    app,
    cli_command,
    is_interactive,
    open_ctx,
)
from ingatan.cli.render import safe
from ingatan.errors import ConfigError, IngatanError
from ingatan.scope import (
    CONFIG_NAME,
    Scope,
    data_home,
    db_path,
    open_context,
    remember_project_choice,
    resolve_scope,
    validate_agent,
    validate_business,
)


@app.command()
@cli_command
def serve(
    http: Annotated[
        bool,
        typer.Option("--http", help="Serve MCP over HTTP (bearer tokens) instead of stdio."),
    ] = False,
    host: Annotated[
        str | None, typer.Option(help="Bind address with --http. Default 127.0.0.1.")
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(min=1, max=65535, help="Port with --http. Default 8765."),
    ] = None,
    forwarded_allow_ips: Annotated[
        str | None,
        typer.Option(
            "--forwarded-allow-ips",
            help=(
                "Trusted proxy IPs/CIDRs (or '*') for X-Forwarded-For with --http. "
                "Default 127.0.0.1,::1."
            ),
        ),
    ] = None,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help="Serve read-only tools only (brief, recall, history) with PRAGMA query_only.",
        ),
    ] = False,
) -> None:
    """Start the MCP server: on stdio, or with --http on a port (see docs/setup-http.md)."""
    if not http:
        if host is not None or port is not None or forwarded_allow_ips is not None:
            raise ConfigError(
                "--host, --port and --forwarded-allow-ips only apply together with --http."
            )
        _serve(read_only=read_only)
        return
    run_http = _import("ingatan.mcp.http", "run_http")
    kwargs: dict[str, Any] = {}
    if host is not None:
        kwargs["host"] = host
    if port is not None:
        kwargs["port"] = port
    if forwarded_allow_ips is not None:
        kwargs["forwarded_allow_ips"] = forwarded_allow_ips
    if read_only:
        kwargs["read_only"] = True
    run_http(**kwargs)


# ---- init ----------------------------------------------------------------------------


def _ask(
    label: str,
    flag: str | None,
    env_name: str,
    validate: Callable[[object], str],
    command: str = "init",
) -> str:
    value = (flag or os.environ.get(env_name) or "").strip()
    if not value:
        if not is_interactive():
            raise ConfigError(
                f"{command} needs a {label} name. Pass --{label} NAME or set {env_name} "
                "(there is no terminal to ask on)."
            )
        value = typer.prompt(f"{label.capitalize()} name").strip()
    return validate(value)


def _init_project(business: str | None, agent: str | None, *, command: str = "init") -> Scope:
    """Create `.ingatan.toml` here if it is missing, and both database files."""
    config_path = Path.cwd() / CONFIG_NAME
    written: tuple[str, str] | None = None
    if config_path.is_file():
        typer.echo(f"{config_path} already exists, left unchanged.")
        if business or agent:
            typer.echo("The --business and --agent values were ignored.")
    else:
        business_name = _ask("business", business, "INGATAN_BUSINESS", validate_business, command)
        agent_name = _ask("agent", agent, "INGATAN_AGENT", validate_agent, command)
        try:
            with config_path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(f'business = "{business_name}"\nagent = "{agent_name}"\n')
        except FileExistsError:
            typer.echo(f"{config_path} already exists, left unchanged.")
        else:
            typer.echo(f"Created {config_path}")
            written = (business_name, agent_name)
            # The user chose these names just now: no "first use of this file" warning.
            remember_project_choice(
                data_home(), config_path, business=business_name, agent=agent_name
            )
    scope = resolve_scope()
    existed = [db_path(scope.home, n).exists() for n in (scope.business, "global")]
    with open_context(scope):
        pass
    if written is not None:  # again, now that the data folder surely exists
        remember_project_choice(scope.home, config_path, business=written[0], agent=written[1])
    for name, was_there in zip((scope.business, "global"), existed, strict=True):
        path = db_path(scope.home, name)
        typer.echo(f"{'Database ready' if was_there else 'Created database'}: {path}")
    return scope


@app.command()
@cli_command
def init(
    business: Annotated[
        str | None, typer.Option("--business", "-b", help="Business name for this project.")
    ] = None,
    agent: Annotated[str | None, typer.Option(help="Agent name for this project.")] = None,
) -> None:
    """Create .ingatan.toml here (if missing) and both database files. Safe to run twice."""
    _init_project(_pick_business(business), agent)
    typer.echo("Next: run `ingatan doctor` to check the setup.")


# ---- setup ---------------------------------------------------------------------------

SETUP_CLIENTS = ("claude-code", "hermes", "none")
_NO_TERMINAL = "(there is no terminal to ask on)"


def _setup_claude_code(*, assume_yes: bool, interactive: bool) -> None:
    module = "ingatan.integrations.claude_code.install"
    change = _import(module, "mcp_entry_change")(Path.cwd())
    own = _import(module, "own_start")(Path.cwd()) if change is None else None
    if own is not None:
        typer.echo(
            f"Claude Code: .mcp.json already has an `ingatan` server, started with `{own}`. "
            "Left as it is. To get the default (`ingatan serve`), remove that entry and run "
            "setup again."
        )
    elif change is None:
        typer.echo("Claude Code: .mcp.json already runs `ingatan serve`. Nothing to change.")
    else:
        typer.echo(f"Claude Code: this adds the Ingatan server to {change.path}:")
        for line in _import(module, "diff_lines")(change):
            typer.echo(safe(line))
        if assume_yes:
            approved = True
        elif interactive:
            approved = typer.confirm(f"Write this change to {change.path}?", default=False)
        else:
            raise ConfigError(
                f"setup needs your confirmation before it writes {change.path}. "
                f"Pass --yes {_NO_TERMINAL}."
            )
        if approved:
            _import(module, "write_change")(change)
            typer.echo(
                f"Wrote {change.path}. Claude Code asks you to approve a project server "
                "the first time it sees one."
            )
        else:
            typer.echo(
                f"Left {change.path} unchanged. To add the server yourself: "
                "claude mcp add --scope project ingatan -- ingatan serve"
            )
    typer.echo(
        "Optional hooks (brief at session start, turn capture): run `ingatan hooks install`"
        " (see docs/setup-claude-code.md)."
    )


@app.command()
@cli_command
def setup(
    business: Annotated[
        str | None, typer.Option("--business", "-b", help="Business name for this project.")
    ] = None,
    agent: Annotated[str | None, typer.Option(help="Agent name for this project.")] = None,
    semantic: Annotated[
        bool | None,
        typer.Option(
            "--semantic/--no-semantic",
            help="Use the offline semantic search (downloads the local model once).",
        ),
    ] = None,
    client: Annotated[
        str | None,
        typer.Option(metavar="NAME", help=f"Client to configure: {', '.join(SETUP_CLIENTS)}."),
    ] = None,
    assume_yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Write into another application's config file without asking. "
            "The change is still shown.",
        ),
    ] = False,
) -> None:
    """Guided setup: project, optional semantic search, client, then the health check.

    Every question has an option, so a script can run this without a terminal. Safe to run
    twice: what is already set up is left as it is.
    """
    interactive = is_interactive()
    if client is not None and client.strip().casefold() not in SETUP_CLIENTS:
        raise ConfigError(f"Unknown client {client!r}. Use one of: {', '.join(SETUP_CLIENTS)}.")
    if not interactive:
        if semantic is None:
            raise ConfigError(
                "setup needs to know whether to use semantic search. "
                f"Pass --semantic or --no-semantic {_NO_TERMINAL}."
            )
        if client is None:
            raise ConfigError(
                f"setup needs a client to configure. Pass --client NAME, one of: "
                f"{', '.join(SETUP_CLIENTS)} {_NO_TERMINAL}."
            )

    scope = _init_project(_pick_business(business), agent, command="setup")

    if semantic is None:
        semantic = typer.confirm(
            "Use semantic search? It downloads a model of about 123 MB once", default=False
        )
    if semantic:
        setup_steps.enable_semantic(
            model=None,
            use_home_config=False,
            reindex=True,
            echo=typer.echo,
            business=scope.business,
        )

    answer = (
        client
        if client is not None
        else str(typer.prompt(f"Client to configure ({', '.join(SETUP_CLIENTS)})", default="none"))
    )
    chosen = answer.strip().casefold()
    if chosen not in SETUP_CLIENTS:
        raise ConfigError(f"Unknown client {answer!r}. Use one of: {', '.join(SETUP_CLIENTS)}.")
    if chosen == "claude-code":
        _setup_claude_code(assume_yes=assume_yes, interactive=interactive)
    elif chosen == "hermes":
        block = _import("ingatan.integrations.hermes.install", "mcp_block")
        typer.echo(
            "Hermes: add this to $HERMES_HOME/config.yaml (Ingatan does not edit that file), "
            "then run /reload-mcp:"
        )
        # Only when the data folder was chosen: the default needs no line, and a block
        # without a path in it can be shared as it is.
        # As a full path: Hermes starts the server from a folder of its own.
        home = str(scope.home.resolve()) if os.environ.get("INGATAN_HOME", "").strip() else None
        typer.echo(block(scope.business, scope.agent, home))
        typer.echo("The memory-provider plugin is described in docs/setup-hermes.md.")

    checks = doctor_checks.run_checks()
    typer.echo(doctor_checks.render(checks))
    if any(check.failed for check in checks):
        raise typer.Exit(1)
    typer.echo("Setup complete.")


# ---- doctor --------------------------------------------------------------------------


@app.command()
def doctor(
    business: BusinessOption = None,
    agent: AgentOption = None,
    probe_embeddings: Annotated[
        bool,
        typer.Option(
            "--probe-embeddings/--no-probe-embeddings",
            help="Test embedding one short sentence when embeddings are enabled.",
        ),
    ] = True,
    deep: Annotated[
        bool,
        typer.Option(
            "--deep",
            help="Also report orphan metadata, overdue facts and tombstones (read-only).",
        ),
    ] = False,
) -> None:
    """Check Python, SQLite features, config, embeddings, and the databases."""
    checks = doctor_checks.run_checks(
        business=_pick_business(business),
        agent=agent,
        probe_embeddings=probe_embeddings,
        deep=deep,
    )
    typer.echo(doctor_checks.render(checks))
    if any(check.failed for check in checks):
        raise typer.Exit(1)


@app.command()
@cli_command
def gc(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run/--no-dry-run", help="Preview what would be removed (default)."),
    ] = True,
    yes: Annotated[
        bool,
        typer.Option("--yes", help="Delete without asking (with --no-dry-run only)."),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove orphan `edges`/`conflicts`: dangling id references (see `doctor --deep`).

    Only rows whose fact is gone from both files are deleted. Facts, log entries and
    proposals are never touched; with `--dry-run` nothing is deleted at all.
    """
    with open_ctx(business=business, agent=agent) as ctx:
        preview = facts.collect_garbage(ctx, dry_run=True)
        if preview.removed_edges == 0 and preview.removed_conflicts == 0:
            typer.echo("Nothing to clean up.")
            return
        typer.echo(
            f"Would remove {preview.removed_edges} orphan edge(s) and "
            f"{preview.removed_conflicts} orphan conflict(s)."
        )
        if dry_run:
            return
        if not yes and not typer.confirm("Delete them?"):
            return
        done = facts.collect_garbage(ctx, dry_run=False)
        typer.echo(
            f"Removed {done.removed_edges} orphan edge(s) and "
            f"{done.removed_conflicts} orphan conflict(s)."
        )


def _log_hook_failure(event: str, exc: BaseException) -> None:
    """One line in `<data home>/capture-errors.log`, if that is possible at all."""
    try:
        from ingatan.redact import redact
        from ingatan.scope import data_home
        from ingatan.timeutil import iso, now

        message = exc.message if isinstance(exc, IngatanError) else f"{type(exc).__name__}: {exc}"
        line = redact(f"hook {event}: {message}").replace("\r", " ").replace("\n", " ")
        folder = data_home()
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            folder.chmod(0o700)
        with (folder / "capture-errors.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{iso(now())}\t{line}\n")
        with contextlib.suppress(OSError):
            (folder / "capture-errors.log").chmod(0o600)
    except Exception:  # the hook must stay silent whatever happens
        pass


@app.command()
def hook(event: Annotated[str, typer.Argument(help="Claude Code hook event name.")]) -> None:
    """Claude Code hook entry point: session-start, user-prompt or stop.

    Reads the hook JSON on stdin and always exits 0. A hook must never disturb the agent
    session: on any failure (an unknown event included) one line goes to capture-errors.log
    in the data folder and nothing to stdout or stderr.
    """
    try:
        run = _import("ingatan.integrations.claude_code.hooks", "run")
        run(event)
    except (Exception, SystemExit) as exc:
        _log_hook_failure(event, exc)
    raise typer.Exit(0)
