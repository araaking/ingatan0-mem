"""Shared CLI state: app, sub-typers, and the hooks commands call through.

All command bodies import from here. The seam functions `_open` and
`_is_interactive` are re-exported by `commands` so existing monkeypatch sites
(`ingatan.cli.commands._open`, `._is_interactive`) keep working: command bodies
call them via `from ingatan.cli import commands` at call time.
"""

from __future__ import annotations

import functools
import importlib
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer
from typer.core import HAS_RICH, TyperCommand, TyperGroup

from ingatan import __version__
from ingatan.cli.render import safe
from ingatan.errors import ConfigError, IngatanError, NotFoundError
from ingatan.scope import (
    Context,
    Scope,
    data_home,
    db_path,
    find_config,
    open_context,
    resolve_scope,
    validate_agent,
    validate_business,
)

F = TypeVar("F", bound=Callable[..., Any])


def _escape_help(command: Any) -> None:
    """Rich reads `[stats]` in a help text as a style and leaves it out. Ingatan's help is
    plain text, so what looks like markup in it is escaped before it is shown."""
    from rich.markup import escape

    subcommands = getattr(command, "commands", {}).values()
    for item in (command, *command.params, *subcommands):
        for name in ("help", "short_help", "epilog"):
            if text := getattr(item, name, None):
                setattr(item, name, escape(text))


class _Command(TyperCommand):
    def format_help(self, ctx: Any, formatter: Any) -> None:
        if HAS_RICH:
            _escape_help(self)
        super().format_help(ctx, formatter)


class _Group(TyperGroup):
    def format_help(self, ctx: Any, formatter: Any) -> None:
        if HAS_RICH:
            _escape_help(self)
        super().format_help(ctx, formatter)


class _App(typer.Typer):
    """A Typer app whose help texts are shown as they are written."""

    def __init__(self, **settings: Any) -> None:
        super().__init__(cls=_Group, **settings)

    def command(self, name: str | None = None, **settings: Any) -> Callable[[F], F]:
        return super().command(name, cls=_Command, **settings)


app = _App(
    name="ingatan",
    help="Local-first shared memory for AI agents. Without a command it starts the MCP server.",
    invoke_without_command=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=False,
)
proposals_app = _App(
    help="Review the proposals agents made for the business and global tiers.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(proposals_app, name="proposals")
token_app = _App(
    help="Manage the access tokens of HTTP mode. Each token is tied to one business and agent.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(token_app, name="token")
conflicts_app = _App(
    help="Inspect conflict resolution report, list open conflicts, or scan existing facts.",
    invoke_without_command=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(conflicts_app, name="conflicts")
alias_app = _App(
    help="Manage project-scoped glossary aliases for bidirectional recall expansion.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(alias_app, name="alias")
embeddings_app = _App(
    help="Set up the optional local embedding model for semantic search.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(embeddings_app, name="embeddings")
hooks_app = _App(
    help="Install the Claude Code hooks (brief at session start, turn capture).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(hooks_app, name="hooks")
episode_app = _App(
    help="Record or manage captured conversation episodes.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(episode_app, name="episode")
integrations_app = _App(
    help="Inspect multi-harness integration status (MCP, hooks, plugins, extensions).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(integrations_app, name="integrations")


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
    """Turn an `IngatanError`, `sqlite3.Error` or `OSError` into one line on stderr, exit code 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except IngatanError as exc:
            typer.echo(f"ingatan: {safe(exc.message, keep_newlines=True)}", err=True)
            raise typer.Exit(1) from exc
        except sqlite3.Error as exc:
            typer.echo(f"ingatan: database error: {safe(str(exc))}", err=True)
            from ingatan.db import health

            if health.is_damage(exc):
                typer.echo(
                    "ingatan: a memory file is damaged. Run `ingatan doctor`, then "
                    "`ingatan repair`.",
                    err=True,
                )
            raise typer.Exit(1) from exc
        except BrokenPipeError:
            raise  # whoever read the output has gone: no failure to report
        except OSError as exc:
            # A file the user pointed at (an existing file as a backup folder, no permission).
            # Only OSError: anything else is a bug and keeps its traceback.
            typer.echo(f"ingatan: {safe(str(exc))}", err=True)
            raise typer.Exit(1) from exc
        except OverflowError as exc:  # `--limit 999999999999999999999`
            typer.echo(f"ingatan: a number is too large: {safe(str(exc))}", err=True)
            raise typer.Exit(1) from exc
        except UnicodeEncodeError as exc:  # an argument that was not UTF-8 to begin with
            typer.echo("ingatan: an argument or a text is not valid UTF-8.", err=True)
            raise typer.Exit(1) from exc

    return wrapper  # type: ignore[return-value]


def _pick_business(business: str | None) -> str | None:
    return business if business is not None else _ROOT_BUSINESS


def _resolve(agent: str | None = None, business: str | None = None) -> Scope:
    """The scope a command works in: `--business` / `--agent` over the usual resolution."""
    env = dict(os.environ)
    resolved_business = _pick_business(business)
    if resolved_business is not None:
        env["INGATAN_BUSINESS"] = validate_business(resolved_business)
    if agent is not None:
        env["INGATAN_AGENT"] = validate_agent(agent)
    return resolve_scope(env=env)


def scope_if_any(business: str | None = None) -> Scope | None:
    """The scope for a report that also makes sense without one.

    None where no project is set up. A business named on the command line must be valid, and
    a config file that is there but cannot be used is said: a hook that captures nothing
    because of it says so only in its log.
    """
    try:
        return _resolve(business=business)
    except ConfigError as exc:
        if _pick_business(business) is not None:
            raise
        if find_config() is not None:
            typer.echo(f"ingatan: {safe(exc.message, keep_newlines=True)}", err=True)
        return None


def _open(agent: str | None = None, business: str | None = None) -> Context:
    return open_context(_resolve(agent, business))


def _import(module: str, name: str) -> Any:
    """Import a collaborator lazily, so the CLI works while that module is unfinished."""
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise IngatanError(f"{module}.{name} is not available in this installation.") from exc


def _is_interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def require_database(home: Path, name: str) -> None:
    """Raise `NotFoundError` unless business `name` already has its database file in `home`.

    A mistyped name would otherwise be created on the spot as an empty business, which a
    read-only command then reports as an empty store.
    """
    if not db_path(home, name).is_file():
        raise NotFoundError(
            f"Business {name} has no database in {home}. Check the name, or run "
            f"`ingatan init --business {name}` first to create it."
        )


def open_ctx(
    business: str | None = None, agent: str | None = None, *, must_exist: bool = False
) -> Context:
    """Open the caller's context through the patchable `commands._open` seam.

    `must_exist`: for a command that only reads. A business named on the command line (its
    own `--business` or the one before the command) must already have a database file;
    one that comes from `.ingatan.toml` or the environment is created as before, since a
    fresh project legitimately has none yet.
    """
    from ingatan.cli import commands

    if must_exist:
        named = _pick_business(business)
        if named is not None:
            require_database(data_home(), validate_business(named))
    return commands._open(agent, business)


def is_interactive() -> bool:
    """Whether stdin is interactive, via the patchable `commands._is_interactive` seam."""
    from ingatan.cli import commands

    return commands._is_interactive()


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
def _serve(*, read_only: bool = False) -> None:
    run = _import("ingatan.mcp.server", "run")
    if _ROOT_BUSINESS is not None:
        # `run()` resolves its scope from the environment and `.ingatan.toml` only, so the
        # business named before the command has to travel the way `_resolve` passes it.
        os.environ["INGATAN_BUSINESS"] = validate_business(_ROOT_BUSINESS)
    if read_only:
        run(read_only=True)
    else:
        run()
