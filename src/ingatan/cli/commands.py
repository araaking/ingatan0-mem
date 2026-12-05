"""The `ingatan` commands (typer).

Human commands act as the user. They open the context of the configured business and agent,
so they see `business` and `global` facts, every agent's proposals, and the log entries of
those tiers. Another agent's private (`agent` tier) entries stay hidden, exactly as for MCP.
To audit them, a command that touches the log takes `--agent NAME`: it opens the context
as that agent. The visibility filter itself is never weakened.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import json
import os
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer

from ingatan import __version__, audit, episodes, facts, proposals, search, timeutil
from ingatan import extract as extraction
from ingatan import ingest as ingest_store
from ingatan import tokens as token_store
from ingatan.cli import doctor as doctor_checks
from ingatan.cli import review as review_ui
from ingatan.cli import setup as setup_steps
from ingatan.cli.conflicts import (
    compute_report,
    open_conflicts,
    prune_conflicts,
    render_report,
    scan_conflicts,
)
from ingatan.cli.render import log_line, one_line, render_diff, safe, shorten
from ingatan.db import fact_text_key, normalize_fact_text
from ingatan.errors import ConfigError, IngatanError, NotFoundError, ValidationError
from ingatan.facts import review as review_logic
from ingatan.facts._util import clean_list, fact_dict, is_closed, loads_list, now_iso
from ingatan.facts.create import (
    KINDS,
    MAX_FACT_CHARS,
    MAX_FIELD_CHARS,
    MAX_FIELDS_PER_CALL,
    TIERS,
)
from ingatan.redact import redact
from ingatan.scope import (
    CONFIG_NAME,
    Context,
    Scope,
    data_home,
    db_path,
    find_fact,
    load_embeddings,
    open_context,
    resolve_scope,
    validate_agent,
    validate_business,
)
from ingatan.search import local as local_models
from ingatan.search import shared as shared_process

F = TypeVar("F", bound=Callable[..., Any])

app = typer.Typer(
    name="ingatan",
    help="Local-first shared memory for AI agents. Without a command it starts the MCP server.",
    invoke_without_command=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=False,
)
proposals_app = typer.Typer(
    help="Review the proposals agents made for the business and global tiers.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(proposals_app, name="proposals")
token_app = typer.Typer(
    help="Manage the access tokens of HTTP mode. Each token is tied to one business and agent.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(token_app, name="token")
conflicts_app = typer.Typer(
    help="Inspect conflict resolution report, list open conflicts, or scan existing facts.",
    invoke_without_command=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(conflicts_app, name="conflicts")
alias_app = typer.Typer(
    help="Manage project-scoped glossary aliases for bidirectional recall expansion.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(alias_app, name="alias")
embeddings_app = typer.Typer(
    help="Set up the optional local embedding model for semantic search.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(embeddings_app, name="embeddings")

AgentOption = Annotated[
    str | None,
    typer.Option(
        "--agent",
        metavar="NAME",
        help="Open the context as this agent, to see its private (agent tier) entries.",
    ),
]
BusinessOption = Annotated[
    str | None,
    typer.Option(
        "--business",
        "-b",
        metavar="NAME",
        help="Target business name (overrides .ingatan.toml and INGATAN_BUSINESS).",
    ),
]

_ROOT_BUSINESS: str | None = None


def cli_command(func: F) -> F:
    """Turn an `IngatanError` or `sqlite3.Error` into one line on stderr and exit code 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except IngatanError as exc:
            typer.echo(f"ingatan: {safe(exc.message, keep_newlines=True)}", err=True)
            raise typer.Exit(1) from exc
        except sqlite3.Error as exc:
            typer.echo(f"ingatan: database error: {safe(str(exc))}", err=True)
            raise typer.Exit(1) from exc

    return wrapper  # type: ignore[return-value]


def _pick_business(business: str | None) -> str | None:
    return business if business is not None else _ROOT_BUSINESS


def _open(agent: str | None = None, business: str | None = None) -> Context:
    env = dict(os.environ)
    resolved_business = _pick_business(business)
    if resolved_business is not None:
        env["INGATAN_BUSINESS"] = validate_business(resolved_business)
    if agent is not None:
        env["INGATAN_AGENT"] = validate_agent(agent)
    return open_context(resolve_scope(env=env))


def _import(module: str, name: str) -> Any:
    """Import a collaborator lazily, so the CLI works while that module is unfinished."""
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise IngatanError(f"{module}.{name} is not available in this installation.") from exc


def _is_interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"ingatan {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    context: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show the version."
        ),
    ] = False,
    business: BusinessOption = None,
) -> None:
    global _ROOT_BUSINESS
    _ROOT_BUSINESS = business
    if context.invoked_subcommand is None:
        _serve()


@cli_command
def _serve() -> None:
    _import("ingatan.mcp.server", "run")()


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
) -> None:
    """Start the MCP server: on stdio, or with --http on a port (see docs/setup-http.md)."""
    if not http:
        if host is not None or port is not None or forwarded_allow_ips is not None:
            raise ConfigError(
                "--host, --port and --forwarded-allow-ips only apply together with --http."
            )
        _serve()
        return
    run_http = _import("ingatan.mcp.http", "run_http")
    kwargs: dict[str, Any] = {}
    if host is not None:
        kwargs["host"] = host
    if port is not None:
        kwargs["port"] = port
    if forwarded_allow_ips is not None:
        kwargs["forwarded_allow_ips"] = forwarded_allow_ips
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
        if not _is_interactive():
            raise ConfigError(
                f"{command} needs a {label} name. Pass --{label} NAME or set {env_name} "
                "(there is no terminal to ask on)."
            )
        value = typer.prompt(f"{label.capitalize()} name").strip()
    return validate(value)


def _init_project(business: str | None, agent: str | None, *, command: str = "init") -> Scope:
    """Create `.ingatan.toml` here if it is missing, and both database files."""
    config_path = Path.cwd() / CONFIG_NAME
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
    scope = resolve_scope()
    existed = [db_path(scope.home, n).exists() for n in (scope.business, "global")]
    with open_context(scope):
        pass
    for name, was_there in zip((scope.business, "global"), existed, strict=True):
        path = db_path(scope.home, name)
        typer.echo(f"{'Database ready' if was_there else 'Created database'}: {path}")
    return scope


@app.command()
@cli_command
def init(
    business: Annotated[str | None, typer.Option(help="Business name for this project.")] = None,
    agent: Annotated[str | None, typer.Option(help="Agent name for this project.")] = None,
) -> None:
    """Create .ingatan.toml here (if missing) and both database files. Safe to run twice."""
    _init_project(business, agent)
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
    typer.echo("Optional hooks (brief at session start, turn capture): docs/setup-claude-code.md")


@app.command()
@cli_command
def setup(
    business: Annotated[str | None, typer.Option(help="Business name for this project.")] = None,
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
    interactive = _is_interactive()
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

    scope = _init_project(business, agent, command="setup")

    if semantic is None:
        semantic = typer.confirm(
            "Use semantic search? It downloads a model of about 123 MB once", default=False
        )
    if semantic:
        setup_steps.enable_semantic(
            model=None, use_home_config=False, reindex=True, echo=typer.echo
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
) -> None:
    """Check Python, SQLite features, config, embeddings, and the databases."""
    checks = doctor_checks.run_checks(
        business=_pick_business(business),
        agent=agent,
        probe_embeddings=probe_embeddings,
    )
    typer.echo(doctor_checks.render(checks))
    if any(check.failed for check in checks):
        raise typer.Exit(1)


# ---- token ---------------------------------------------------------------------------


@token_app.command("add")
@cli_command
def token_add(
    business: Annotated[str, typer.Option(help="Business the token gives access to.")],
    agent: Annotated[str, typer.Option(help="Agent name the token acts as.")],
    label: Annotated[str, typer.Option(help="Free text to tell tokens apart.")] = "",
) -> None:
    """Create a token. It is shown once and only its hash is stored."""
    raw, record = token_store.add(data_home(), business, agent, label)
    typer.echo(f"Created token {record.id} for business {record.business}, agent {record.agent}.")
    typer.echo("Copy it now. It cannot be shown again:")
    typer.echo(raw)


@token_app.command("list")
@cli_command
def token_list() -> None:
    """List tokens: id, business, agent, created, label. Never the token itself."""
    records = token_store.list_tokens(data_home())
    if not records:
        typer.echo("No tokens. Create one with `ingatan token add`.")
    for r in records:
        typer.echo(safe(f"{r.id}  {r.business}  {r.agent}  {r.created}  {r.label}".rstrip()))


@token_app.command("revoke")
@cli_command
def token_revoke(
    token_id: Annotated[str, typer.Argument(help="Token id, from `token list`.")],
) -> None:
    """Remove a token. A running server stops accepting it on its next request."""
    record = token_store.revoke(data_home(), token_id)
    typer.echo(f"Revoked {record.id} (business {record.business}, agent {record.agent}).")


# ---- log, diff, undo -----------------------------------------------------------------


@app.command("log")
@cli_command
def log_command(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="How many entries.")] = 20,
    fact: Annotated[str | None, typer.Option("--fact", help="Only this fact or proposal.")] = None,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """List log entries, newest first."""
    with _open(agent, business) as ctx:
        if fact is not None and fact.startswith("f_"):
            found = list(reversed(facts.history(ctx, fact)))[:limit]
        elif fact is not None:
            found = audit.entries(ctx, fact_id=fact, limit=limit, newest_first=True)
            if not found:
                raise NotFoundError(f"No log entries for {fact}.")
        else:
            found = audit.entries(ctx, limit=limit, newest_first=True)
        if not found:
            typer.echo("The log is empty.")
        for entry in found:
            typer.echo(log_line(entry))


@app.command()
@cli_command
def diff(
    log_id: Annotated[int, typer.Argument(help="Log entry id, as shown by `ingatan log`.")],
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Show the before and after of one log entry, field by field."""
    with _open(agent, business) as ctx:
        entry = audit.get(ctx, log_id)
        typer.echo(render_diff(audit.diff(ctx, log_id), entry))


@app.command()
@cli_command
def undo(
    log_id: Annotated[int, typer.Argument(help="Log entry id, as shown by `ingatan log`.")],
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Reverse one log entry (create, supersede, confirm, approve, retract, link, pin...)."""
    with _open(agent, business) as ctx:
        entry = audit.get(ctx, log_id)
        new_id = audit.undo(ctx, log_id)
    typer.echo(f"Undid entry {log_id} ({entry.op} of {entry.fact_id}). New log entry: {new_id}.")


# ---- retract -------------------------------------------------------------------------


@app.command()
@cli_command
def retract(
    fact_id: Annotated[str, typer.Argument(help="Fact id.")],
    reason: Annotated[
        str,
        typer.Option(
            "--reason", "-r", help="Why the fact was never true (who said so, which source)."
        ),
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Withdraw a fact that was never true, as the user (any tier, no approval queue).

    The fact is closed and kept with the reason; remembering the same statement again is
    refused. `ingatan undo` of the retract entry takes it back.
    """
    with _open(agent, business) as ctx:
        found = find_fact(ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        if not yes:
            typer.echo(f"{fact_id}  [{row['tier']}]  {safe(str(row['agent']))}")
            typer.echo(f"    {shorten(str(row['text']), 300)}")
            typer.echo(f"    reason: {shorten(reason, 300)}")
            if not typer.confirm("Retract this fact as never true?"):
                typer.echo("Nothing was retracted.")
                raise typer.Exit(1)
        result = facts.retract(ctx, fact_id, reason, by_user=True)
    typer.echo(one_line(result.message))


# ---- proposals, forget ---------------------------------------------------------------


def _replaced_text(ctx: Context, fact_id: str) -> str | None:
    for conn in ctx.connections():
        row = conn.execute("SELECT text FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return str(row["text"])
    return None


@proposals_app.command("list")
@cli_command
def proposals_list(business: BusinessOption = None, agent: AgentOption = None) -> None:
    """List pending proposals from every agent of this business and of the global tier."""
    with _open(agent, business) as ctx:
        pending = proposals.pending(ctx)
        if not pending:
            typer.echo("No pending proposals.")
        for p in pending:
            typer.echo(safe(f"{p.id}  [{p.tier}]  {p.agent}  {p.created_at[:10]}"))
            typer.echo(f"    {one_line(p.text)}")
            source = p.payload.get("source")
            if isinstance(source, dict) and source.get("extracted_by"):  # pyright: ignore[reportUnknownMemberType]
                by = one_line(str(source["extracted_by"]))  # pyright: ignore[reportUnknownArgumentType]
                typer.echo(f"    extracted by {by}: a model read this out of a text, check it")
            for link in p.payload.get("links") or []:
                target = str(link.get("to"))
                found = find_fact(ctx, target)
                shown = f': "{shorten(str(found[1]["text"]), 80)}"' if found else " (gone)"
                relation = one_line(str(link.get("relation")))
                typer.echo(f"    would link to {one_line(target)} ({relation}){shown}")
            if p.supersedes:
                old = _replaced_text(ctx, p.supersedes)
                shown = f': "{shorten(old, 80)}"' if old is not None else " (no longer exists)"
                verb = "retract" if p.payload.get("retract") else "supersede"
                typer.echo(f"    would {verb} {one_line(str(p.supersedes))}{shown}")


def _echo_skipped_links(ctx: Context, fact_id: str) -> None:
    for target in proposals.skipped_links(ctx, fact_id):
        typer.echo(
            f"  Not linked to {target}: that fact is closed or gone, or the new fact is a "
            "possible conflict with it. A conflict is settled by you, not by a link."
        )


@proposals_app.command("approve")
@cli_command
def proposals_approve(
    proposal_ids: Annotated[
        list[str] | None, typer.Argument(help="One or more proposal ids (omit with --all).")
    ] = None,
    approve_all_flag: Annotated[
        bool, typer.Option("--all", help="Approve every pending proposal in order.")
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Approve one, several, or all pending proposals."""
    ids = list(proposal_ids or [])
    if approve_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not approve_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    with _open(agent, business) as ctx:
        if approve_all_flag:
            pending_items = proposals.pending(ctx)
            if not pending_items:
                typer.echo("No pending proposals.")
                return
            total = len(pending_items)
            for idx, p in enumerate(pending_items, start=1):
                fact_id = proposals.approve(ctx, p.id)
                typer.echo(f"[{idx}/{total}] Approved {p.id}. The new fact is {fact_id}.")
                _echo_skipped_links(ctx, fact_id)
            return
        for pid in ids:
            fact_id = proposals.approve(ctx, pid)
            typer.echo(f"Approved {pid}. The new fact is {fact_id}.")
            _echo_skipped_links(ctx, fact_id)


@proposals_app.command("reject")
@cli_command
def proposals_reject(
    proposal_ids: Annotated[
        list[str] | None, typer.Argument(help="One or more proposal ids (omit with --all).")
    ] = None,
    reject_all_flag: Annotated[
        bool, typer.Option("--all", help="Reject every pending proposal in order.")
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Reject one, several, or all pending proposals: no fact is created."""
    ids = list(proposal_ids or [])
    if reject_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not reject_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    with _open(agent, business) as ctx:
        if reject_all_flag:
            pending_items = proposals.pending(ctx)
            if not pending_items:
                typer.echo("No pending proposals.")
                return
            total = len(pending_items)
            for idx, p in enumerate(pending_items, start=1):
                proposals.reject(ctx, p.id)
                typer.echo(f"[{idx}/{total}] Rejected {p.id}. No fact was created.")
            return
        for pid in ids:
            proposals.reject(ctx, pid)
            typer.echo(f"Rejected {pid}. No fact was created.")


@proposals_app.command("purge")
@cli_command
def proposals_purge(
    proposal_ids: Annotated[
        list[str] | None,
        typer.Argument(help="One or more rejected proposal ids (omit with --all)."),
    ] = None,
    purge_all_flag: Annotated[
        bool, typer.Option("--all", help="Purge every rejected proposal.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Remove the text of rejected proposals for good. This cannot be undone.

    A model may propose a purged text again, since nothing of it is kept to compare with.
    """
    ids = list(proposal_ids or [])
    if purge_all_flag and ids:
        raise ValidationError("Pass either proposal ids or --all, not both.")
    if not purge_all_flag and not ids:
        raise ValidationError("Pass at least one proposal id, or use --all.")
    if not yes and not typer.confirm(
        "Remove the text of these rejected proposals for good? This cannot be undone."
    ):
        typer.echo("Nothing was purged.")
        raise typer.Exit(1)
    with _open(agent, business) as ctx:
        if purge_all_flag:
            done = proposals.purge_rejected(ctx)
            if not done:
                typer.echo("No rejected proposals to purge.")
            for pid in done:
                typer.echo(f"Purged {pid}. Its text is gone from the database and the log.")
            return
        for pid in ids:
            if proposals.purge(ctx, pid):
                typer.echo(f"Purged {pid}. Its text is gone from the database and the log.")
            else:
                typer.echo(f"{pid} was already purged.")


@app.command()
@cli_command
def forget(
    fact_id: Annotated[
        str,
        typer.Argument(
            help="Fact id; or n_<id> for a note of an ingested document, e_<id> for a "
            "captured episode (see `ingatan log` and the brief)."
        ),
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    also_episode_in: Annotated[
        str | None,
        typer.Option(
            "--also-episode-in",
            metavar="BUSINESS",
            help="For a global fact digested from an episode of another business: delete "
            "that episode too, in this business.",
        ),
    ] = None,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Forget a fact of any tier, an ingested note or a captured episode for good, as the user.

    This cannot be undone. A note (`n_<id>`, as `ingatan log` shows it for `ingest`) is one
    heading section of an ingested Markdown file; the file itself is not touched. An episode
    (`e_<id>`) is one captured turn of the business.

    A global fact can be forgotten from any business, and only the episode it was digested
    from in this business is deleted with it. When that episode is in another business, the
    command says so; `--also-episode-in BUSINESS` deletes it in the same run.
    """
    note_id = ingest_store.parse_note_id(fact_id)
    episode_id = episodes.parse_episode_id(fact_id)
    if also_episode_in is not None and (note_id is not None or episode_id is not None):
        raise ValidationError("--also-episode-in goes with a fact id, not a note or an episode.")
    if note_id is not None:
        _forget_note(note_id, yes=yes, agent=agent, business=business)
        return
    if episode_id is not None:
        _forget_episode(episode_id, yes=yes, agent=agent, business=business)
        return
    with _open(agent, business) as ctx:
        found = find_fact(ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        # Read before the fact is gone: where its source episode is, if not in this business,
        # and the text that turns there may quote.
        elsewhere = _episode_elsewhere(ctx, row)
        fact_text = str(row["text"])
        target = None
        if also_episode_in is not None:
            target = _check_also_episode_in(ctx, fact_id, elsewhere, also_episode_in)
        if not yes:
            typer.echo(safe(f"{fact_id}  [{row['tier']}]  {row['agent']}"))
            typer.echo(f"    {shorten(str(row['text']), 300)}")
            if target is not None and elsewhere is not None:
                typer.echo(
                    f"    and its source episode e_{elsewhere[0]} in business {target}, with "
                    "any other turn there that quotes the fact"
                )
            elif elsewhere is not None:
                typer.echo(
                    f"    (its source episode e_{elsewhere[0]} is in business {elsewhere[1]} "
                    f"and is kept; add --also-episode-in {elsewhere[1]} to delete it too)"
                )
            if not typer.confirm("Forget this fact for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        facts.forget(ctx, fact_id, by_user=True)
        other_scope = dataclasses.replace(ctx.scope, business=target) if target else None
    typer.echo(f"Forgotten {fact_id}. Its content is gone from the database and the log.")
    if elsewhere is None:
        return
    episode, origin = elsewhere
    if other_scope is None:
        typer.echo(
            f"Its source episode e_{episode} is in business {origin} and was kept; it may "
            f"quote the fact. To delete it too: ingatan forget e_{episode} --business {origin}"
        )
        return
    with open_context(other_scope) as other:
        gone = episodes.forget(other, episode)
        quoting = episodes.forget_quoting(other, fact_text)
    if gone is None:
        typer.echo(
            f"Episode e_{episode} is no longer in business {origin}: nothing more to delete."
        )
    else:
        typer.echo(f"Forgotten e_{episode} of business {origin}, the episode it came from.")
    if quoting:
        typer.echo(
            f"Forgotten {len(quoting)} other turn(s) of business {origin} that quoted the "
            f"fact: {', '.join(f'e_{i}' for i in quoting)}."
        )


def _episode_elsewhere(ctx: Context, row: sqlite3.Row) -> tuple[int, str] | None:
    """`(episode id, business)` of the fact's source episode when it lies in another business.

    `facts.forget` deletes the source episode only in the business it runs for: an episode id
    counts the rows of one business file. A global fact can come from any business.
    """
    try:
        source: Any = json.loads(str(row["source"]))
    except ValueError:
        return None
    if not isinstance(source, dict):
        return None
    episode: Any = source.get("episode")  # pyright: ignore[reportUnknownMemberType]
    origin: Any = source.get("episode_business")  # pyright: ignore[reportUnknownMemberType]
    if isinstance(episode, bool) or not isinstance(episode, int) or not isinstance(origin, str):
        return None
    try:
        origin = validate_business(origin)
    except ConfigError:
        return None
    return None if origin == ctx.scope.business else (episode, origin)


def _check_also_episode_in(
    ctx: Context, fact_id: str, elsewhere: tuple[int, str] | None, requested: str
) -> str:
    """The business named by `--also-episode-in`, once it is the one the fact names.

    Checked before anything is forgotten: a wrong name changes nothing.
    """
    target = validate_business(requested)
    if elsewhere is None:
        raise ValidationError(
            f"{fact_id} names no source episode in another business, so --also-episode-in "
            "has nothing to delete. Nothing was forgotten."
        )
    if elsewhere[1] != target:
        raise ValidationError(
            f"The source episode of {fact_id} is in business {elsewhere[1]}, not {target}. "
            "Nothing was forgotten."
        )
    if not db_path(ctx.scope.home, target).is_file():
        raise NotFoundError(
            f"Business {target} has no database in {ctx.scope.home}. Nothing was forgotten."
        )
    return target


def _forget_episode(episode_id: int, *, yes: bool, agent: str | None, business: str | None) -> None:
    with _open(agent, business) as ctx:
        episode = episodes.find(ctx, episode_id)
        if episode is None:
            raise NotFoundError(f"No episode e_{episode_id} in business {ctx.scope.business}.")
        name = ctx.scope.business
        if not yes:
            typer.echo(
                safe(f"e_{episode.id}  [episode]  {episode.agent}  {episode.created_at[:10]}")
            )
            typer.echo(f"    User: {shorten(episode.user_text, 200)}")
            typer.echo(f"    Assistant: {shorten(episode.assistant_text, 200)}")
            if not typer.confirm("Forget this episode for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        episodes.forget(ctx, episode_id)
    typer.echo(f"Forgotten e_{episode_id} of business {name}. The captured turn is gone.")


def _forget_note(note_id: int, *, yes: bool, agent: str | None, business: str | None) -> None:
    with _open(agent, business) as ctx:
        note = ingest_store.find_note(ctx, note_id)
        if note is None:
            raise NotFoundError(f"No note n_{note_id}.")
        if not yes:
            typer.echo(f"n_{note.id}  [note]  {one_line(note.path)} > {one_line(note.heading)}")
            typer.echo(f"    {shorten(note.text, 300)}")
            if not typer.confirm("Forget this note for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        ingest_store.forget_note(ctx, note_id)
    typer.echo(
        f"Forgotten n_{note_id}. Its content is gone from the database and the log; "
        "the file on disk is unchanged."
    )


# ---- extract --------------------------------------------------------------------------


@app.command()
@cli_command
def extract(
    limit: Annotated[
        int, typer.Option("--limit", min=1, help="How many pending episodes to read.")
    ] = 10,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be proposed and write nothing."),
    ] = False,
    documents: Annotated[
        bool,
        typer.Option(
            "--documents", help="Read ingested notes that were not read yet, not episodes."
        ),
    ] = False,
    retry_failed: Annotated[
        bool,
        typer.Option(
            "--retry-failed",
            help="Also read the texts that were left out after repeated failed readings.",
        ),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Let the configured model read captured conversations and propose facts (optional).

    Off by default: it needs `[llm] provider` and `model` (an Ollama model, or any
    OpenAI-compatible endpoint). The model reads this agent's pending episodes (or, with
    --documents, the ingested notes it has not read), and what it finds goes to the proposal
    queue, marked with the model's name. Nothing becomes a fact until you approve it with
    `ingatan proposals approve`.
    """
    with _open(agent, business) as ctx:
        report = extraction.extract_pending(
            ctx, limit=limit, dry_run=dry_run, documents=documents, retry_failed=retry_failed
        )
    verb = "would be proposed" if dry_run else "proposed"
    read = report.notes_read if documents else report.episodes_read
    what = "note(s)" if documents else "episode(s)"
    typer.echo(
        f"Read {read} {what} with {report.model}: "
        f"{report.proposed} fact(s) {verb}, {report.rejected} dropped, "
        f"{report.known} already known, {report.errors} failed."
    )
    if report.withdrawn:
        typer.echo(f"{report.withdrawn} retracted before (skipped)")
    for text in report.texts:
        typer.echo(f"  {'would propose' if dry_run else 'proposed'}: {shorten(text, 100)}")
    if report.errors:
        typer.echo(f"ingatan: the model failed on a text: {one_line(report.last_error)}", err=True)
    if report.proposed and not dry_run:
        typer.echo(
            "Nothing is a fact yet. Review with `ingatan proposals list`, then "
            "`ingatan proposals approve <id>` or `reject <id>`."
        )
    if report.left_out:
        again = "ingatan extract --documents" if documents else "ingatan extract"
        typer.echo(
            f"{report.left_out} {what} left out after {extraction.MAX_READ_FAILURES} failed "
            f"readings. `{again} --retry-failed` reads them again."
        )
    if report.unreachable:
        typer.echo(
            f"ingatan: stopped after {extraction.MAX_UNREACHABLE} calls in a row without an "
            "answer. A call that timed out counts as a failed reading of its text; a model "
            "that could not be reached is held against no text. Run it again when it answers.",
            err=True,
        )
    if report.unreachable or (report.errors and report.errors == read):
        raise typer.Exit(1)


# ---- ingest, import, move, conflicts, hook -------------------------------------------


@app.command()
@cli_command
def ingest(
    path: Annotated[Path, typer.Argument(help="A Markdown file or a folder.")],
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Read Markdown documents into searchable notes.

    Links to files outside the folder are not followed. One run writes at most
    1,000 changed files; run it again to go on with the rest.
    """
    if not path.exists():
        raise NotFoundError(f"No such file or folder: {path}")
    with _open(agent, business) as ctx:
        report = ingest_store.ingest_path(ctx, path)
    typer.echo(
        f"Files: {report.files}  created: {report.created}  "
        f"replaced: {report.replaced}  skipped: {len(report.skipped)}"
    )
    for item in report.skipped:
        typer.echo(f"  skipped: {one_line(str(item))}")
    if report.not_read:
        typer.echo(
            f"ingatan: {report.not_read} file(s) were not read: one run writes at most "
            f"{ingest_store.MAX_INGEST_FILES} files. Run the same command again to go on.",
            err=True,
        )


def _load_import_records(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc
    if not raw:
        return []
    if raw.startswith("["):
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ValidationError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise ValidationError(f"{path} must contain a JSON array or JSONL lines.")
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(data, start=1):  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(item, dict):
                raise ValidationError(f"{path} item #{idx} must be a JSON object.")
            out.append(item)  # pyright: ignore[reportUnknownArgumentType]
        return out
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError as exc:
            raise ValidationError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"{path}:{line_no} must be a JSON object.")
        records.append(obj)  # pyright: ignore[reportUnknownArgumentType]
    return records


@dataclass(frozen=True)
class _ImportRecord:
    """One record of an import file, checked, in the form `facts.remember` takes it."""

    index: int
    text: str
    clean_text: str
    tier: str
    kind: str | None
    category: str
    pinned: bool
    dedup: bool
    keywords: list[str]
    entities: list[str]
    review_after: str | None
    valid_from: str | None
    source: dict[str, Any]
    related_to: list[str]
    part_of: list[str]


def _record_flag(rec: dict[str, Any], name: str, default: bool, idx: int) -> bool:
    value = rec.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValidationError(f"Record #{idx}: `{name}` must be true or false.")


def _record_list(rec: dict[str, Any], label: str, idx: int) -> list[str]:
    value = rec.get(label)
    if value is None:
        return []
    if not isinstance(value, (str, list, tuple)):
        raise ValidationError(f"Record #{idx}: `{label}` must be a string or list.")
    items: list[Any] = [value] if isinstance(value, str) else list(value)  # pyright: ignore[reportUnknownArgumentType]
    if len(items) > MAX_FIELDS_PER_CALL:
        raise ValidationError(f"Record #{idx}: too many {label} (max {MAX_FIELDS_PER_CALL}).")
    out: list[str] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise ValidationError(f"Record #{idx}: `{label}` entries must be text.")
        if len(str(item)) > MAX_FIELD_CHARS:
            raise ValidationError(
                f"Record #{idx}: a {label} entry exceeds {MAX_FIELD_CHARS} characters."
            )
        out.append(str(item))
    return out


def _record_date(value: Any, name: str, idx: int) -> str | None:
    """A date or ISO timestamp in the stored form, or None when the field is empty."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValidationError(
            f"Record #{idx}: `{name}` must be a date (YYYY-MM-DD) or an ISO timestamp, as text."
        )
    try:
        return timeutil.normalize(value.strip())
    except ValidationError as exc:
        raise ValidationError(f"Record #{idx}: `{name}`: {exc.message}") from exc


def _validate_import_records(
    ctx: Context, records: list[dict[str, Any]], default_tier: str
) -> list[_ImportRecord]:
    """Check every record before anything is written, and put each in the exact form
    `facts.remember` takes: what passes here cannot be refused there for its fields."""
    if default_tier not in TIERS:
        raise ValidationError(
            f"Unknown default tier '{default_tier}'. Use agent, business or global."
        )
    prepared: list[_ImportRecord] = []
    for idx, rec in enumerate(records, start=1):
        raw_val = rec.get("text")
        if raw_val is not None and not isinstance(raw_val, str):
            raise ValidationError(f"Record #{idx}: `text` must be a string.")
        raw_text = str(raw_val or "").strip()
        if not raw_text:
            raise ValidationError(f"Record #{idx} has empty `text`.")
        clean_text = redact(raw_text).strip()
        if not clean_text:
            raise ValidationError(f"Record #{idx} has empty `text`.")
        if len(clean_text) > MAX_FACT_CHARS:
            raise ValidationError(
                f"Record #{idx}: fact text is too long ({len(clean_text)} chars; "
                f"max {MAX_FACT_CHARS})."
            )
        tier = rec.get("tier") or default_tier
        if tier not in TIERS:
            raise ValidationError(f"Record #{idx}: unknown tier '{tier}'.")
        kind = rec.get("kind")
        if kind is not None and kind not in KINDS:
            raise ValidationError(f"Record #{idx}: unknown kind '{kind}'.")
        category = rec.get("category") or "fact"
        if category not in search.CATEGORIES:
            raise ValidationError(f"Record #{idx}: unknown category '{category}'.")
        keywords = _record_list(rec, "keywords", idx)
        entities = _record_list(rec, "entities", idx)
        relations: dict[str, list[str]] = {}
        for rel_label in ("related_to", "part_of"):
            rel_val = rec.get(rel_label)
            relations[rel_label] = []
            if rel_val is None:
                continue
            if not isinstance(rel_val, (list, tuple)):
                raise ValidationError(f"Record #{idx}: `{rel_label}` must be a list of fact ids.")
            for target_id in rel_val:  # pyright: ignore[reportUnknownVariableType]
                if not isinstance(target_id, str):
                    raise ValidationError(
                        f"Record #{idx}: `{rel_label}` entries must be fact id strings."
                    )
                tid = target_id.strip()
                if not tid:
                    continue
                if find_fact(ctx, tid) is None:
                    raise NotFoundError(f"Record #{idx}: no related fact {tid}.")
                relations[rel_label].append(tid)
        src = rec.get("source")
        if src is not None and not isinstance(src, (dict, str)):
            raise ValidationError(f"Record #{idx}: `source` must be a string or object.")
        source_dict: dict[str, Any] = (
            dict(src)  # pyright: ignore[reportUnknownArgumentType]
            if isinstance(src, dict)
            else ({"document": src} if isinstance(src, str) and src else {})
        )
        record_date = rec.get("date")
        if record_date is not None and not isinstance(record_date, str):
            _record_date(record_date, "date", idx)  # raises: a date is written as text
        raw_date = record_date or source_dict.get("date")
        date = _record_date(raw_date, "date", idx) if isinstance(raw_date, str) else None
        if date is not None and isinstance(raw_date, str):
            source_dict["date"] = raw_date.strip()
        valid_from = _record_date(rec.get("valid_from"), "valid_from", idx) or date
        prepared.append(
            _ImportRecord(
                index=idx,
                text=raw_text,
                clean_text=clean_text,
                tier=str(tier),
                kind=None if kind is None else str(kind),
                category=str(category),
                pinned=_record_flag(rec, "pinned", False, idx),
                dedup=_record_flag(rec, "dedup", True, idx),
                keywords=keywords,
                entities=entities,
                review_after=_record_date(rec.get("review_after"), "review_after", idx),
                valid_from=valid_from,
                source=source_dict,
                related_to=relations["related_to"],
                part_of=relations["part_of"],
            )
        )
    return prepared


def _same_fact_exists(ctx: Context, rec: _ImportRecord, *, dated: bool) -> bool:
    """Whether an open fact says what `rec` says, word for word, with the same entities.

    `dated`: also with the same `valid_from`, and still open whether or not that date has
    come. A dated record is never refreshed by `remember`, so this is what keeps a second
    run of the same file from writing it twice.
    """
    conn = ctx.conn_for_tier(rec.tier)
    if dated:
        open_sql = "valid_from = :vf AND (valid_to IS NULL OR valid_to > :now) "
        open_sql += "AND superseded_by IS NULL"
    else:
        open_sql = search.is_valid_sql()
    where = (
        f"text_key = :key AND tier = :tier AND category = :cat AND {open_sql} "
        f"AND {ctx.visible_sql(conn)}"
    )
    if rec.tier == "agent":
        where += " AND agent = :agent"
    ent_set = {e.casefold() for e in clean_list(rec.entities)}
    norm = normalize_fact_text(rec.clean_text)
    params = {
        "key": fact_text_key(rec.clean_text),
        "tier": rec.tier,
        "cat": rec.category,
        "vf": rec.valid_from,
        "now": now_iso(),
        **ctx.params,
    }
    for existing in conn.execute(f"SELECT text, entities FROM facts WHERE {where}", params):
        existing_ents = {e.casefold() for e in loads_list(str(existing["entities"]))}
        if normalize_fact_text(str(existing["text"])) == norm and existing_ents == ent_set:
            return True
    return False


def _same_proposal_pending(ctx: Context, rec: _ImportRecord) -> bool:
    conn = ctx.conn_for_tier(rec.tier)
    row = conn.execute(
        "SELECT 1 FROM proposals WHERE status = 'pending' AND tier = :tier "
        "AND json_extract(payload, '$.text') = :text "
        "AND coalesce(json_extract(payload, '$.valid_from'), '') = :vf LIMIT 1",
        {"tier": rec.tier, "text": rec.clean_text, "vf": rec.valid_from or ""},
    ).fetchone()
    return row is not None


def _already_imported(ctx: Context, rec: _ImportRecord) -> bool:
    """Whether `rec` is in the store already in a form `remember` would not notice: a dated
    fact (never refreshed) or a pending proposal (never compared). An undated repeat is
    `remember`'s to refresh."""
    if not rec.dedup:
        return False
    if rec.tier != "agent" and ctx.scope.require_approval:
        return _same_proposal_pending(ctx, rec)
    return rec.valid_from is not None and _same_fact_exists(ctx, rec, dated=True)


def _import_outcome(ctx: Context, rec: _ImportRecord) -> str:
    """What importing `rec` would do: `skip`, `withdrawn`, `propose`, `refresh` or `create`."""
    if _already_imported(ctx, rec):
        return "skip"
    if (
        facts.withdrawn_statement(
            ctx, rec.text, tier=rec.tier, category=rec.category, entities=rec.entities
        )
        is not None
    ):
        return "withdrawn"
    if rec.tier != "agent" and ctx.scope.require_approval:
        return "propose"
    if rec.dedup and rec.valid_from is None and _same_fact_exists(ctx, rec, dated=False):
        return "refresh"
    return "create"


@app.command("import")
@cli_command
def import_facts(
    path: Annotated[Path, typer.Argument(help="JSONL or JSON array file of facts to import.")],
    default_tier: Annotated[
        str, typer.Option("--tier", help="Default tier when a record omits `tier`.")
    ] = "business",
    scan: Annotated[
        bool,
        typer.Option(
            "--scan-conflicts", help="Scan for conflicts across imported facts at the end."
        ),
    ] = False,
    check_conflicts: Annotated[
        bool,
        typer.Option("--check-conflicts/--no-check-conflicts", help="Check conflicts per item."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate records and preview counts without writing."),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Bulk-import facts from a JSONL or JSON file, preserving original dates.

    Every record is checked before anything is written. A record that is already in the
    store (the same text, entities and date, or the same pending proposal) is not written
    again, so a run that stopped part way can simply be repeated.
    """
    if not path.is_file():
        raise NotFoundError(f"No such file: {path}")
    records = _load_import_records(path)
    if not records:
        typer.echo("No records to import.")
        return
    with _open(agent, business) as ctx:
        prepared = _validate_import_records(ctx, records, default_tier)
        if dry_run:
            outcomes = [_import_outcome(ctx, rec) for rec in prepared]
            summary = (
                f"Dry run ({ctx.scope.business}): {len(records)} record(s) valid — "
                f"{outcomes.count('create')} new, "
                f"{outcomes.count('refresh')} exact duplicate(s) to refresh, "
                f"{outcomes.count('propose')} proposal(s)"
            )
            if outcomes.count("skip"):
                summary += f", {outcomes.count('skip')} already imported (skipped)"
            if outcomes.count("withdrawn"):
                summary += (
                    f", {outcomes.count('withdrawn')} retracted before (would be refused, "
                    "see `ingatan history`)"
                )
            typer.echo(summary + ".")
            return

        imported = refreshed = proposed = skipped = withdrawn = 0

        def details() -> str:
            parts = [
                f"{count} {label}"
                for count, label in (
                    (refreshed, "refreshed"),
                    (proposed, "queued as proposal(s)"),
                    (skipped, "already imported (skipped)"),
                    (withdrawn, "refused: retracted before, see `ingatan history`"),
                )
                if count
            ]
            return f" ({', '.join(parts)})" if parts else ""

        for rec in prepared:
            try:
                if _already_imported(ctx, rec):
                    skipped += 1
                    continue
                res = facts.remember(
                    ctx,
                    rec.text,
                    keywords=rec.keywords,
                    entities=rec.entities,
                    tier=rec.tier,
                    kind=rec.kind,
                    category=rec.category,
                    pinned=rec.pinned,
                    review_after=rec.review_after,
                    source=rec.source or None,
                    valid_from=rec.valid_from,
                    check_conflicts=check_conflicts and not scan,
                    related_to=rec.related_to,
                    part_of=rec.part_of,
                    dedup=rec.dedup,
                )
            except Exception as exc:
                message = exc.message if isinstance(exc, IngatanError) else f"{exc}"
                written = imported + refreshed + proposed
                typer.echo(
                    f"ingatan: record #{rec.index} was not imported: {one_line(message)}", err=True
                )
                typer.echo(
                    f"ingatan: {written} record(s) before it were written and stay in "
                    f"{ctx.scope.business}{details()}. Fix the record and run the same import "
                    "again: a record that is already there is not written twice "
                    '(unless it says "dedup": false).',
                    err=True,
                )
                raise typer.Exit(1) from exc
            if res.proposal_id is not None:
                proposed += 1
            elif res.fact_id is None:
                # Not saved: the statement was retracted before (`remember` said so).
                withdrawn += 1
            elif "(refreshed)" in res.message:
                refreshed += 1
            else:
                imported += 1
        total = imported + refreshed + proposed
        typer.echo(f"Imported {total} fact(s) into {ctx.scope.business}.{details()}")
        if scan:
            res_scan = scan_conflicts(ctx)
            typer.echo(
                f"Conflict scan: scanned {res_scan.facts_scanned} fact(s), "
                f"recorded {res_scan.pairs_recorded} new conflict pair(s)."
            )


@app.command()
@cli_command
def move(
    fact_id: Annotated[str, typer.Argument(help="Fact id to move.")],
    to_business: Annotated[str, typer.Option("--to", help="Destination business name.")],
    tier: Annotated[
        str | None, typer.Option("--tier", help="Destination tier (default: keep original tier).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Move a misplaced fact from one business database to another."""
    dest_name = validate_business(to_business)
    with _open(agent, business) as src_ctx:
        if dest_name == src_ctx.scope.business:
            raise ValidationError(f"Source and destination business are both '{dest_name}'.")
        found = find_fact(src_ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        if row["tier"] == "global":
            raise ValidationError("Global facts are already shared across all businesses.")
        if is_closed(row):
            raise ValidationError(
                f"Fact {fact_id} is closed (superseded or expired) and cannot be moved."
            )
        data = fact_dict(row)
        dest_tier = tier or str(data["tier"])
        if not yes:
            typer.echo(
                f"Move {fact_id} [{data['tier']}] from {src_ctx.scope.business} -> "
                f"{dest_name} [{dest_tier}]:"
            )
            typer.echo(f"    {shorten(str(data['text']), 300)}")
            if not typer.confirm("Copy to destination and forget from source?"):
                typer.echo("Nothing was moved.")
                raise typer.Exit(1)
        dest_scope = Scope(
            business=dest_name,
            agent=str(data["agent"]),
            home=src_ctx.scope.home,
            token_budget=src_ctx.scope.token_budget,
            require_approval=False,
            embeddings=src_ctx.scope.embeddings,
        )
        with open_context(dest_scope) as dst_ctx:
            saved = facts.remember(
                dst_ctx,
                str(data["text"]),
                keywords=data["keywords"],
                entities=data["entities"],
                tier=dest_tier,
                kind=str(data["kind"]),
                category=str(data.get("category") or "fact"),
                pinned=bool(data.get("pinned", False)),
                review_after=data["review_after"],
                source=data["source"],
                valid_from=str(data["valid_from"]),
                dedup=False,
            )
        facts.forget(src_ctx, fact_id, by_user=True)
    typer.echo(f"Moved {fact_id} from {src_ctx.scope.business} to {dest_name} as {saved.fact_id}.")


@conflicts_app.callback()
@cli_command
def conflicts_main(
    context: typer.Context,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Report how many conflict candidates were resolved (NFR-9), from the audit log."""
    if context.invoked_subcommand is not None:
        return
    with _open(agent, business) as ctx:
        report = compute_report(audit.entries(ctx))
    typer.echo(render_report(report))


@conflicts_app.command("list")
@cli_command
def conflicts_list(agent: AgentOption = None, business: BusinessOption = None) -> None:
    """List currently open conflict pairs between valid facts."""
    with _open(agent, business) as ctx:
        items = open_conflicts(ctx)
        if not items:
            typer.echo("No open conflicts.")
            return
        for item in items:
            typer.echo(f"#{item.id}  {item.fact_a} <-> {item.fact_b}  ({item.created_at[:10]})")
            typer.echo(f"    A [{item.fact_a}]: {shorten(item.text_a, 100)}")
            typer.echo(f"    B [{item.fact_b}]: {shorten(item.text_b, 100)}")


@conflicts_app.command("scan")
@cli_command
def conflicts_scan(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report matching pairs without writing them.")
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Scan existing valid facts for unflagged conflicts (e.g. after bulk import)."""
    with _open(agent, business) as ctx:
        res = scan_conflicts(ctx, dry_run=dry_run)
        if dry_run:
            typer.echo(
                f"Scanned {res.facts_scanned} fact(s): "
                f"found {res.pairs_found} candidate pair(s) (dry run)."
            )
        else:
            typer.echo(
                f"Scanned {res.facts_scanned} fact(s): found {res.pairs_found}, "
                f"recorded {res.pairs_recorded} new conflict pair(s)."
            )
        for a, b in res.pairs:
            typer.echo(f"  {a} <-> {b}")


@conflicts_app.command("prune")
@cli_command
def conflicts_prune(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report legacy false positives without closing them."),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Re-evaluate open conflicts with current rules and dismiss false positives without linking."""
    with _open(agent, business) as ctx:
        res = prune_conflicts(ctx, dry_run=dry_run)
    remaining = res.pairs_checked - res.false_positives
    if dry_run:
        typer.echo(
            f"Checked {res.pairs_checked} open pair(s): {res.false_positives} false positive(s) "
            f"would be dismissed, {remaining} would remain open (dry run)."
        )
        for pair_id, newer_id, older_id in res.pairs:
            typer.echo(f"  #{pair_id}  {newer_id} <-> {older_id}")
        return
    typer.echo(
        f"Checked {res.pairs_checked} open pair(s): dismissed {res.pairs_pruned} false positive(s) "
        f"(not linked), {remaining} still open."
    )


def _review_forget(ctx: Context, pair: review_logic.OpenConflict) -> None:
    """Forget one fact of the pair, with the question and the confirmation `forget` has."""
    side: str | None = None
    while side is None:
        side = review_ui.parse_side(str(typer.prompt("Forget which one? (newer/older)")))
    fact_id = pair.newer_id if side == "newer" else pair.older_id
    found = find_fact(ctx, fact_id)
    if found is None:
        typer.echo("  That fact is no longer there.")
        return
    row = found[1]
    typer.echo(safe(f"  {fact_id}  [{row['tier']}]  {row['agent']}"))
    typer.echo(f"      {shorten(str(row['text']), 300)}")
    if not typer.confirm("Forget this fact for good? This cannot be undone."):
        typer.echo("  Nothing was forgotten.")
        return
    facts.forget(ctx, fact_id, by_user=True)
    typer.echo(f"  Forgotten {fact_id}. Its content is gone from the database and the log.")


def _review_answer() -> review_ui.Answer:
    """One understood answer from the terminal. A capital F is refused: see below."""
    while True:
        answer = review_ui.parse_answer(str(typer.prompt("Answer", default="", show_default=False)))
        if answer is None:
            typer.echo(f"  {review_ui.MENU}")
        elif answer.letter == "f" and answer.for_all:
            typer.echo("  Forgetting is never applied to several pairs. Type f for this pair.")
        else:
            return answer


@conflicts_app.command("review")
@cli_command
def conflicts_review(
    apply: Annotated[
        str | None,
        typer.Option(
            "--apply",
            metavar="ACTION",
            help=f"Answer without asking: {', '.join(review_logic.ACTIONS)}. Needs --all.",
        ),
    ] = None,
    every_pair: Annotated[
        bool, typer.Option("--all", help="With --apply: yes, change every open pair.")
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Go through the open conflict pairs and settle each one, without typing a fact id.

    For each pair both facts are shown in full and one answer is asked: keep both (they are
    linked), let the newer or the older replace the other, forget one, or skip. Every answer
    but forget goes through `confirm` or `supersede`, so it is logged and `ingatan undo`
    takes it back. Forgetting asks for its own confirmation and is never applied in bulk.
    """
    if apply is not None and apply not in review_logic.ACTIONS:
        raise ValidationError(
            f"Unknown action {apply!r}. Use one of: {', '.join(review_logic.ACTIONS)}."
        )
    if every_pair and apply is None:
        raise ConfigError("--all goes with --apply ACTION: it says which answer to give.")
    with _open(agent, business) as ctx:
        pairs = review_logic.open_pairs(ctx)
        if not pairs:
            typer.echo("No open conflicts.")
            return
        if apply is not None and not every_pair:
            raise ConfigError(
                f"--apply {apply} would change every open pair ({len(pairs)} now). "
                "Add --all to confirm that."
            )
        if apply is None and not _is_interactive():
            raise ConfigError(
                "conflicts review asks one question per pair, and there is no terminal to ask "
                f"on. Pass --apply ACTION --all ({', '.join(review_logic.ACTIONS)})."
            )
        for_the_rest = apply
        resolved = failed = 0
        if for_the_rest is None:
            typer.echo(review_ui.MENU)
        for position, pair in enumerate(pairs, start=1):
            if not review_ui.still_open(ctx, pair):
                typer.echo(f"Pair #{pair.id} was settled by an earlier answer.")
                continue
            typer.echo("")
            for line in review_ui.describe(ctx, pair, position, len(pairs)):
                typer.echo(line)
            action = for_the_rest
            if action is None:
                answer = _review_answer()
                if answer.letter == "q":
                    break
                if answer.letter == "s":
                    continue
                if answer.letter != "f":
                    action = review_ui.ANSWERS[answer.letter]
                    if answer.for_all:
                        for_the_rest = action
            # One pair that cannot be changed (a fact that is not the caller's to replace,
            # one that was closed a moment ago) is said and left open. The rest of the pass
            # goes on: the pairs behind it have nothing to do with it.
            try:
                if action is None:
                    _review_forget(ctx, pair)
                    continue
                outcome = review_logic.resolve_pair(ctx, pair, action)
                if outcome.proposal_id is not None:
                    # Approval mode queues the change. The person at this terminal is the
                    # approver, so asking again in `proposals approve` would be asking twice.
                    proposals.approve(ctx, outcome.proposal_id)
                    typer.echo(f"  {one_line(outcome.message)} Approved here.")
                else:
                    typer.echo(f"  {one_line(outcome.message)}")
            except IngatanError as exc:
                failed += 1
                typer.echo(f"  Not changed: {one_line(exc.message)}")
                continue
            if not outcome.message.startswith("Skipped"):
                resolved += 1
        left = len(review_logic.open_pairs(ctx))
    typer.echo("")
    typer.echo(f"{resolved} pair(s) resolved, {left} still open.")
    if failed:
        typer.echo(f"ingatan: {failed} pair(s) could not be changed (see above).", err=True)
        raise typer.Exit(1)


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
    with _open(agent, business) as ctx:
        provider = ctx.scope.embeddings.provider
        if provider == "none":
            typer.echo(
                "Embeddings are disabled (provider = 'none'). "
                "Enable [embeddings] in .ingatan.toml or ~/.ingatan/config.toml "
                "(or set INGATAN_EMBED_PROVIDER) first. For the offline local model, "
                "run `ingatan embeddings pull` once."
            )
            return
        report = search.reindex(ctx, force=force)
    typer.echo(setup_steps.reindex_summary(provider, report))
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
    with _open(agent, business) as ctx:
        t, c = search.add_alias(ctx, term, canonical)
        typer.echo(safe(f"Saved alias in {ctx.scope.business}: {t} <-> {c}"))


@alias_app.command("list")
@cli_command
def alias_list(business: BusinessOption = None, agent: AgentOption = None) -> None:
    """List all glossary aliases in the configured business."""
    with _open(agent, business) as ctx:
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
    with _open(agent, business) as ctx:
        removed = search.remove_alias(ctx, term, canonical)
    if removed == 0:
        typer.echo(f"No matching alias for '{term}'.")
    else:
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
    with _open(agent, business) as ctx:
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
    with _open(agent, business) as ctx:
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
    with _open(agent, business) as ctx:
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
    with _open(agent, business) as ctx:
        facts.set_pinned(ctx, fact_id, False)
    typer.echo(f"Unpinned {fact_id}.")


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
    """Claude Code hook entry point. Reads the hook JSON on stdin. Always exits 0.

    A capture hook must never disturb the agent session (NFR-14): when the hook module is
    missing or fails, one line goes to `capture-errors.log` and nothing to stdout or stderr.
    """
    try:
        run = _import("ingatan.integrations.claude_code.hooks", "run")
        run(event)
    except (Exception, SystemExit) as exc:
        _log_hook_failure(event, exc)
    raise typer.Exit(0)
