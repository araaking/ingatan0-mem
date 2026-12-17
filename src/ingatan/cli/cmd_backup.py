"""`ingatan backup` / `restore`, and `ingatan hooks install` for Claude Code."""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from ingatan import __version__
from ingatan.cli._shared import (
    BusinessOption,
    _import,
    _resolve,
    app,
    cli_command,
    hooks_app,
    is_interactive,
    require_database,
)
from ingatan.cli.render import safe
from ingatan.errors import ConfigError, NotFoundError, ValidationError
from ingatan.scope import GLOBAL_NAME, HOME_CONFIG_NAME, data_home, db_path, validate_business

if TYPE_CHECKING:
    from ingatan.db import backup as db_backup

__all__ = ["BACKUPS_DIR"]

BACKUPS_DIR = "backups"
# Files beside the databases that a backup carries (when present).
_OTHER_FILES = ("tokens.json", HOME_CONFIG_NAME)


_DAMAGED_NOTE = (
    "A raw copy of a damaged file cannot be restored as it is: open it with the sqlite3 "
    "tool to salvage what you can."
)


def _check_manifest_names(manifest: db_backup.BackupManifest) -> None:
    """Refuse a manifest (maybe edited by hand) that names anything but Ingatan's own files.

    A restore writes into the data folder under these names, so they are limited to
    `global.db`, `<business>.db` and the two files `backup` itself carries.
    """
    for name in manifest.databases:
        stem = name[: -len(".db")] if name.endswith(".db") else ""
        try:
            if stem != GLOBAL_NAME:
                validate_business(stem)
        except ConfigError as exc:
            raise ValidationError(
                f"The backup lists {name!r}, which is not a database file name of Ingatan "
                f"({exc.message}). Nothing was restored."
            ) from exc
    for name in manifest.other_files:
        if name not in _OTHER_FILES:
            raise ValidationError(
                f"The backup lists {name!r}, which is not one of {', '.join(_OTHER_FILES)}. "
                "Nothing was restored."
            )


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
    from ingatan import timeutil
    from ingatan.db import backup as db_backup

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
    if all_businesses:
        names = _business_names(home)
    else:
        names = [_resolve(business=business).business]
        # One named business that has no file is a typo (or a business never used): say so
        # instead of backing up `global.db` alone and reporting success.
        require_database(home, names[0])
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
    from ingatan import timeutil
    from ingatan.db import backup as db_backup

    manifest = db_backup.read_manifest(source)
    _check_manifest_names(manifest)
    for name in manifest.databases:
        db_backup.check_database(source / name)
    others = [name for name in manifest.other_files if with_config]
    home = data_home()
    typer.echo(safe(f"Backup of {manifest.created_at} (Ingatan {manifest.version or '?'})."))
    if manifest.unreadable:
        typer.echo(
            safe(
                f"  {', '.join(manifest.unreadable)}: raw copy of a damaged file. It cannot be "
                "restored as it is, and is left out."
            )
        )
    for name in [*manifest.databases, *others]:
        state = "replaces the current file" if (home / name).exists() else "new"
        typer.echo(safe(f"  {name}: {state}"))
    if not yes:
        if not is_interactive():
            raise ConfigError(
                "restore needs your confirmation. Pass --yes (there is no terminal to ask on)."
            )
        typer.echo(
            "Warning: a fact forgotten after this backup was made comes back with it. "
            "Forget it again afterwards if it must stay gone."
        )
        if with_config:
            typer.echo(
                "Warning: --with-config puts back the tokens.json of that day. A token revoked "
                "since then works again; run `ingatan token list` to review them."
            )
        if not typer.confirm("Stop every Ingatan server first. Restore now?", default=False):
            typer.echo("Nothing was restored.")
            raise typer.Exit(1)
    existing = [name for name in [*manifest.databases, *others] if (home / name).is_file()]
    damaged: list[str] = []
    safety: Path | None = None
    if existing:
        safety = home / BACKUPS_DIR / f"pre-restore-{_stamp()}"
        repeat = 1
        while safety.exists():  # two restores within one second must not share a folder
            repeat += 1
            safety = home / BACKUPS_DIR / f"pre-restore-{_stamp()}-{repeat}"
        _private_folder(safety)
        kept_databases: list[str] = []
        kept_others: list[str] = []
        for name in existing:
            if not name.endswith(".db"):
                shutil.copyfile(home / name, safety / name)
                if os.name != "nt":
                    (safety / name).chmod(0o600)
                kept_others.append(name)
            elif db_backup.preserve_database(home / name, safety / name):
                damaged.append(name)
            else:
                kept_databases.append(name)
        # A manifest, so that this folder is itself something `ingatan restore` accepts.
        db_backup.write_manifest(
            safety,
            db_backup.BackupManifest(
                created_at=timeutil.iso(timeutil.now()),
                version=__version__,
                databases=kept_databases,
                other_files=kept_others,
                unreadable=damaged,
                note=_DAMAGED_NOTE if damaged else "",
            ),
        )
        typer.echo(f"The files it replaces are kept in {safety}")
        if damaged:
            typer.echo(
                f"SQLite cannot read {', '.join(damaged)}: they were kept as raw copies "
                f"(with their -wal and -shm). {_DAMAGED_NOTE}"
            )
    _private_folder(home)
    for name in damaged:
        # Nothing of a damaged file can be written into; the backup goes into a fresh one.
        db_backup.remove_database_files(home / name)
    done: list[str] = []
    try:
        for name in manifest.databases:
            db_backup.restore_database(source / name, home / name)
            done.append(name)
        for name in others:
            shutil.copyfile(source / name, home / name)
            if os.name != "nt":
                (home / name).chmod(0o600)
            done.append(name)
    except Exception as exc:
        # Files are put back one by one, so a failure leaves some of them replaced.
        left = [name for name in [*manifest.databases, *others] if name not in done]
        kept = f" The files it replaced are kept in {safety}." if safety is not None else ""
        reason = getattr(exc, "message", None) or str(exc)
        raise ConfigError(
            f"Restore stopped part-way: {reason}. "
            f"Already restored: {', '.join(done) or 'nothing'}. Not restored: {', '.join(left)}."
            f"{kept} Run `ingatan restore` again, or put the kept files back."
        ) from exc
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
    change = (
        _import(module, "global_hooks_change")(base)
        if user
        else _import(module, "hooks_change")(base / relative)
    )
    if change is None:
        typer.echo(f"{base / relative} already runs the Ingatan hooks. Nothing to change.")
        return
    typer.echo(
        f"This {'changes' if change.note else 'adds'} the Ingatan hooks "
        f"{'in' if change.note else 'to'} {change.path}:"
    )
    if change.note:
        typer.echo(change.note)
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


@hooks_app.command("status")
@cli_command
def hooks_status(
    business: BusinessOption = None,
) -> None:
    """Report capture health: last episode, pending prompts, hook settings, and recent errors."""
    status_mod = _import("ingatan.integrations.claude_code.status", "inspect_capture_health")
    render_fn = _import("ingatan.integrations.claude_code.status", "render_status")
    home = data_home()
    try:
        scope = _resolve(business=business)
    except ConfigError:
        scope = None
    health = status_mod(scope, home)
    typer.echo(safe(render_fn(health), keep_newlines=True))
