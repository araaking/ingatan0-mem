"""`ingatan backup` / `restore`, and `ingatan hooks install` for Claude Code."""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from ingatan import __version__, timeutil
from ingatan.cli._shared import (
    BusinessOption,
    _import,
    _resolve,
    app,
    cli_command,
    hooks_app,
    is_interactive,
)
from ingatan.cli.render import safe
from ingatan.db import backup as db_backup
from ingatan.errors import ConfigError, NotFoundError, ValidationError
from ingatan.scope import GLOBAL_NAME, HOME_CONFIG_NAME, data_home, db_path, validate_business

__all__ = ["BACKUPS_DIR"]

BACKUPS_DIR = "backups"
# Files beside the databases that a backup carries (when present).
_OTHER_FILES = ("tokens.json", HOME_CONFIG_NAME)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _private_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        folder.chmod(0o700)


def _business_names(home: Path) -> list[str]:
    """Every business that has a database file in `home`."""
    names: list[str] = []
    for path in sorted(home.glob("*.db")):
        if path.stem == GLOBAL_NAME:
            continue
        try:
            names.append(validate_business(path.stem))
        except ConfigError:
            continue  # not a file Ingatan made
    return names


def _write_backup(home: Path, names: list[str], folder: Path) -> list[str]:
    """Copy the databases of `names` plus `global.db` and the other files into `folder`."""
    if folder.exists() and any(folder.iterdir()):
        raise ValidationError(f"{folder} is not empty. Choose a new folder.")
    _private_folder(folder)
    databases: list[str] = []
    for name in [*names, GLOBAL_NAME]:
        source = db_path(home, name)
        if source.is_file():
            db_backup.backup_database(source, folder / source.name)
            databases.append(source.name)
    if not databases:
        raise NotFoundError(f"No database to back up in {home}.")
    others: list[str] = []
    for name in _OTHER_FILES:
        source = home / name
        if source.is_file():
            shutil.copyfile(source, folder / name)
            if os.name != "nt":
                (folder / name).chmod(0o600)
            others.append(name)
    db_backup.write_manifest(
        folder,
        db_backup.BackupManifest(
            created_at=timeutil.iso(timeutil.now()),
            version=__version__,
            databases=databases,
            other_files=others,
        ),
    )
    return [*databases, *others]


@app.command()
@cli_command
def backup(
    destination: Annotated[
        Path | None,
        typer.Argument(
            help="A new folder for the copy (default: backups/<time> in the data folder)."
        ),
    ] = None,
    all_businesses: Annotated[
        bool, typer.Option("--all", help="Every business in the data folder, not just this one.")
    ] = False,
    business: BusinessOption = None,
) -> None:
    """Copy the databases (and tokens.json, config.toml) safely, even while a server runs."""
    home = data_home()
    names = _business_names(home) if all_businesses else [_resolve(business=business).business]
    folder = destination if destination is not None else home / BACKUPS_DIR / _stamp()
    written = _write_backup(home, names, folder)
    typer.echo(f"Backed up {', '.join(written)} to {folder}")
    typer.echo(
        "A backup keeps the text of facts you forget later: delete old backups you no longer need."
    )


@app.command()
@cli_command
def restore(
    source: Annotated[Path, typer.Argument(help="A folder made by `ingatan backup`.")],
    with_config: Annotated[
        bool,
        typer.Option("--with-config", help="Also put back tokens.json and config.toml."),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Put a backup back in place. Stop every Ingatan server and client first.

    What is replaced is backed up first, to backups/pre-restore-<time> in the data folder.
    """
    manifest = db_backup.read_manifest(source)
    for name in manifest.databases:
        db_backup.check_database(source / name)
    others = [name for name in manifest.other_files if with_config]
    home = data_home()
    typer.echo(f"Backup of {manifest.created_at} (Ingatan {manifest.version or '?'}).")
    for name in [*manifest.databases, *others]:
        state = "replaces the current file" if (home / name).exists() else "new"
        typer.echo(f"  {name}: {state}")
    if not yes:
        if not is_interactive():
            raise ConfigError(
                "restore needs your confirmation. Pass --yes (there is no terminal to ask on)."
            )
        if not typer.confirm("Stop every Ingatan server first. Restore now?", default=False):
            typer.echo("Nothing was restored.")
            raise typer.Exit(1)
    existing = [name for name in [*manifest.databases, *others] if (home / name).is_file()]
    if existing:
        safety = home / BACKUPS_DIR / f"pre-restore-{_stamp()}"
        _private_folder(safety)
        for name in existing:
            if name.endswith(".db"):
                db_backup.backup_database(home / name, safety / name)
            else:
                shutil.copyfile(home / name, safety / name)
        typer.echo(f"The files it replaces are kept in {safety}")
    _private_folder(home)
    for name in manifest.databases:
        db_backup.restore_database(source / name, home / name)
    for name in others:
        shutil.copyfile(source / name, home / name)
        if os.name != "nt":
            (home / name).chmod(0o600)
    typer.echo(f"Restored {', '.join([*manifest.databases, *others])}. Run `ingatan doctor`.")


@hooks_app.command("install")
@cli_command
def hooks_install(
    user: Annotated[
        bool,
        typer.Option(
            "--user", help="Write ~/.claude/settings.json (every project), not this project's."
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Add Ingatan's hooks to Claude Code's settings.json, after showing the change."""
    module = "ingatan.integrations.claude_code.install"
    relative: Path = _import(module, "SETTINGS_FILE")
    base = Path.home() if user else Path.cwd()
    change = _import(module, "hooks_change")(base / relative)
    if change is None:
        typer.echo(f"{base / relative} already runs the Ingatan hooks. Nothing to change.")
        return
    typer.echo(f"This adds the Ingatan hooks to {change.path}:")
    for line in _import(module, "diff_lines")(change):
        typer.echo(safe(line))
    if not yes:
        if not is_interactive():
            raise ConfigError(
                f"hooks install needs your confirmation before it writes {change.path}. "
                "Pass --yes (there is no terminal to ask on)."
            )
        if not typer.confirm(f"Write this change to {change.path}?", default=False):
            typer.echo(f"Left {change.path} unchanged.")
            raise typer.Exit(1)
    _import(module, "write_change")(change)
    typer.echo(f"Wrote {change.path}. Restart Claude Code to load the hooks.")
