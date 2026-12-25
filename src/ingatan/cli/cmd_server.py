"""CLI command group. Imported by `commands` so its decorators register."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    _import,
    _pick_business,
    _resolve,
    _serve,
    app,
    cli_command,
    integrations_app,
    is_interactive,
    open_ctx,
)
from ingatan.cli.render import safe
from ingatan.errors import ConfigError, IngatanError
from ingatan.scope import (
    CONFIG_NAME,
    GLOBAL_NAME,
    Scope,
    data_home,
    db_path,
    find_config,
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
                "Disabled by default unless set."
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

SETUP_CLIENTS = (
    "claude-code",
    "antigravity",
    "codex",
    "opencode",
    "pi",
    "hermes",
    "all",
    "none",
)
SETUP_SCOPES = ("auto", "global", "project")
_GLOBAL_FIRST_CLIENTS = frozenset({"antigravity", "codex", "opencode", "pi", "all"})
_NO_TERMINAL = "(there is no terminal to ask on)"


def _apply_changes(
    label: str,
    changes: list[Any],
    *,
    assume_yes: bool,
    interactive: bool,
) -> bool:
    """Show unified diffs for `changes`, ask once unless `assume_yes`, and write approved ones."""
    if not changes:
        typer.echo(f"{label}: already configured. Nothing to change.")
        return True
    shared = "ingatan.integrations._shared"
    diff_fn = _import(shared, "diff_lines")
    write_fn = _import(shared, "write_change")
    for change in changes:
        typer.echo(f"{label}: update {change.path}:")
        if change.note:
            typer.echo(f"  Note: {safe(change.note)}")
        for line in diff_fn(change):
            typer.echo(safe(line))
    if assume_yes:
        approved = True
    elif interactive:
        approved = typer.confirm(f"Apply {len(changes)} change(s) for {label}?", default=False)
    else:
        raise ConfigError(
            f"setup needs your confirmation before writing {changes[0].path}. "
            f"Pass --yes {_NO_TERMINAL}."
        )
    if not approved:
        typer.echo(f"Left {label} files unchanged.")
        return False
    # Check every file first so a failure cannot leave only some of them written.
    check_fn = _import(shared, "check_change")
    for change in changes:
        check_fn(change)
    for change in changes:
        write_fn(change)
        typer.echo(f"Wrote {change.path}.")
    return True


def _setup_hermes(scope: Scope | None) -> None:
    if scope is None:
        typer.echo(
            "Hermes: detected on this machine. Run `ingatan setup --client hermes --business "
            "<name>` inside a project folder to print its config.yaml block."
        )
        return
    block = _import("ingatan.integrations.hermes.install", "mcp_block")
    cmd = _import("ingatan.integrations._shared", "resolve_ingatan_command")()
    typer.echo(
        "Hermes: add this to $HERMES_HOME/config.yaml (Ingatan does not edit that file), "
        "then run /reload-mcp:"
    )
    home = str(scope.home.resolve()) if os.environ.get("INGATAN_HOME", "").strip() else None
    typer.echo(safe(block(scope.business, scope.agent, home, command=cmd), keep_newlines=True))
    typer.echo("The memory-provider plugin is described in docs/setup-hermes.md.")


def _configure_global_harness(
    harness: str,
    *,
    assume_yes: bool,
    interactive: bool,
    write_gemini_md: bool,
    scope: Scope | None,
) -> None:
    if harness == "hermes":
        _setup_hermes(scope)
        return
    changes = _import("ingatan.integrations.status", "collect_global_changes")(
        harness, write_gemini_md=write_gemini_md
    )
    _apply_changes(harness, changes, assume_yes=assume_yes, interactive=interactive)


def _setup_claude_code(*, assume_yes: bool, interactive: bool) -> None:
    module = "ingatan.integrations.claude_code.install"
    change = _import(module, "mcp_entry_change")(Path.cwd())
    own = _import(module, "own_start")(Path.cwd()) if change is None else None
    if own is not None:
        typer.echo(
            f"Claude Code: .mcp.json already has an `ingatan` server, started with `{safe(own)}`. "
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
    all_clients: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Auto-detect and configure every installed harness globally in one pass.",
        ),
    ] = False,
    setup_scope: Annotated[
        str,
        typer.Option(
            "--scope",
            metavar="SCOPE",
            help="Where client configs live: auto, global, or project.",
        ),
    ] = "auto",
    write_gemini_md: Annotated[
        bool,
        typer.Option(
            "--write-gemini-md/--no-write-gemini-md",
            help="Manage an Ingatan reminder block inside ~/.gemini/GEMINI.md for Antigravity.",
        ),
    ] = True,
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
    """Guided setup: project/global store, optional semantic search, client(s), and health check.

    Every question has an option, so a script can run this without a terminal. Safe to run
    twice: what is already set up is left as it is.
    """
    interactive = is_interactive()
    norm_scope = setup_scope.strip().casefold()
    if norm_scope not in SETUP_SCOPES:
        raise ConfigError(
            f"Unknown --scope {setup_scope!r}. Use one of: {', '.join(SETUP_SCOPES)}."
        )
    if all_clients:
        if client is not None and client.strip().casefold() != "all":
            raise ConfigError("Pass either --all or --client NAME, not two different clients.")
        client = "all"
    if client is not None and client.strip().casefold() not in SETUP_CLIENTS:
        raise ConfigError(f"Unknown client {client!r}. Use one of: {', '.join(SETUP_CLIENTS)}.")

    chosen_upfront = client.strip().casefold() if client is not None else None
    has_local_project = (
        _pick_business(business) is not None
        or (Path.cwd() / CONFIG_NAME).is_file()
        or bool((os.environ.get("INGATAN_BUSINESS") or "").strip())
    )
    global_unscoped = (
        not has_local_project
        and chosen_upfront is not None
        and (norm_scope == "global" or chosen_upfront in _GLOBAL_FIRST_CLIENTS)
    )
    if not interactive and not global_unscoped:
        # `setup --client codex --yes` is one documented command, inside a project or not.
        if semantic is None and chosen_upfront not in _GLOBAL_FIRST_CLIENTS:
            raise ConfigError(
                "setup needs to know whether to use semantic search. "
                f"Pass --semantic or --no-semantic {_NO_TERMINAL}."
            )
        if client is None:
            raise ConfigError(
                f"setup needs a client to configure. Pass --client NAME, one of: "
                f"{', '.join(SETUP_CLIENTS)} {_NO_TERMINAL}."
            )

    scope: Scope | None = None
    if has_local_project or not global_unscoped:
        scope = _init_project(_pick_business(business), agent, command="setup")
        if semantic is None:
            semantic = (
                typer.confirm(
                    "Use semantic search? It downloads a model of about 123 MB once",
                    default=False,
                )
                if interactive
                else False
            )
        if semantic:
            from ingatan.cli import setup as setup_steps

            setup_steps.enable_semantic(
                model=None,
                use_home_config=False,
                reindex=True,
                echo=typer.echo,
                business=scope.business,
            )
    else:
        from ingatan import db

        home = data_home()
        home.mkdir(parents=True, exist_ok=True)
        db.connect(db_path(home, GLOBAL_NAME)).close()
        if find_config() is not None:
            with contextlib.suppress(ConfigError):
                scope = resolve_scope()
                with open_context(scope):
                    pass
        if semantic is True:
            from ingatan.cli import setup as setup_steps

            setup_steps.enable_semantic(
                model=None,
                use_home_config=True,
                reindex=False,
                echo=typer.echo,
            )

    answer = (
        client
        if client is not None
        else str(typer.prompt(f"Client to configure ({', '.join(SETUP_CLIENTS)})", default="none"))
    )
    chosen = answer.strip().casefold()
    if chosen not in SETUP_CLIENTS:
        raise ConfigError(f"Unknown client {answer!r}. Use one of: {', '.join(SETUP_CLIENTS)}.")
    effective_scope = (
        "global" if norm_scope == "global" or chosen in _GLOBAL_FIRST_CLIENTS else "project"
    )

    left_out: list[str] = []
    if chosen == "claude-code":
        if effective_scope == "global":
            _configure_global_harness(
                "claude-code",
                assume_yes=assume_yes,
                interactive=interactive,
                write_gemini_md=write_gemini_md,
                scope=scope,
            )
        else:
            _setup_claude_code(assume_yes=assume_yes, interactive=interactive)
    elif chosen == "hermes":
        _setup_hermes(scope)
    elif chosen in ("antigravity", "codex", "opencode", "pi"):
        _configure_global_harness(
            chosen,
            assume_yes=assume_yes,
            interactive=interactive,
            write_gemini_md=write_gemini_md,
            scope=scope,
        )
    elif chosen == "all":
        detections = _import("ingatan.integrations.detect", "detect_harnesses")()
        found = [item.name for item in detections if item.detected]
        if not found:
            supported = ", ".join(c for c in SETUP_CLIENTS if c not in ("all", "none"))
            typer.echo(
                "No supported harnesses detected on this machine. Pass --client <name> to "
                f"configure one explicitly ({supported})."
            )
        else:
            typer.echo(f"Detected harness(es): {', '.join(found)}")
            for name in found:
                try:
                    _configure_global_harness(
                        name,
                        assume_yes=assume_yes,
                        interactive=interactive,
                        write_gemini_md=write_gemini_md,
                        scope=scope,
                    )
                except ConfigError as exc:
                    if not assume_yes and not interactive:
                        raise  # nobody can confirm: the same for every other one
                    # A file of one client that cannot be changed must not keep the others out.
                    left_out.append(name)
                    typer.echo(f"{name}: {safe(exc.message)}", err=True)

    from ingatan.cli import doctor as doctor_checks

    checks = doctor_checks.run_checks(require_business=scope is not None)
    typer.echo(doctor_checks.render(checks))
    if left_out:
        raise ConfigError(f"Not set up: {', '.join(left_out)} (see above). The others are done.")
    if any(check.failed for check in checks):
        raise typer.Exit(1)
    typer.echo("Setup complete.")


@integrations_app.command("status")
@cli_command
def integrations_status(
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
) -> None:
    """Inspect detected and configured coding agent harnesses on this machine."""
    home = data_home()
    try:
        scope: Scope | None = _resolve(business=business)
    except ConfigError:
        scope = None
    statuses = _import("ingatan.integrations.status", "inspect_all_integrations")(scope, home)
    if json_out:
        typer.echo(
            json.dumps(
                [dataclasses.asdict(item) for item in statuses],
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    rendered = _import("ingatan.integrations.status", "render_integrations_status")(statuses)
    typer.echo(safe(rendered, keep_newlines=True))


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
    from ingatan.cli import doctor as doctor_checks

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
    from ingatan import facts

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
        entry = f"{iso(now())}\t{line}\n"
        try:
            append_log = _import("ingatan.integrations._shared", "append_capped_log")
            append_log(folder / "capture-errors.log", entry)
        except Exception:
            folder.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                folder.chmod(0o700)
            with (folder / "capture-errors.log").open("a", encoding="utf-8") as handle:
                handle.write(entry)
            with contextlib.suppress(OSError):
                (folder / "capture-errors.log").chmod(0o600)
    except Exception:  # the hook must stay silent whatever happens
        pass


@app.command()
def hook(
    event: Annotated[str, typer.Argument(help="Hook event name.")],
    harness: Annotated[
        str,
        typer.Option("--harness", help="Source harness: claude-code, codex, or antigravity."),
    ] = "claude-code",
    agent: Annotated[
        str | None,
        typer.Option("--agent", help="Optional agent override for hook scope."),
    ] = None,
) -> None:
    """Hook entry point for Claude Code, Codex CLI, and Antigravity.

    Reads the hook JSON on stdin and always exits 0. A hook must never disturb the agent
    session: on any failure (an unknown event included) one line goes to capture-errors.log
    in the data folder and nothing to stdout or stderr.
    """
    try:
        import inspect

        run = _import("ingatan.integrations.claude_code.hooks", "run")
        sig = inspect.signature(run)
        kwargs: dict[str, Any] = {}
        if "harness" in sig.parameters:
            kwargs["harness"] = harness
        if "agent" in sig.parameters and agent is not None:
            kwargs["agent"] = agent
        run(event, **kwargs)
    except (Exception, SystemExit) as exc:
        _log_hook_failure(event, exc)
    raise typer.Exit(0)
