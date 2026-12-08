"""Install Ingatan into Pi Code (`~/.pi/agent/extensions/ingatan.ts`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ingatan.integrations._shared import (
    ConfigChange,
    ensure_managed_text_file,
    managed_env,
    resolve_ingatan_command,
)
from ingatan.integrations.pi.extension_ts import render_pi_extension

__all__ = ["extension_path", "install_changes"]


def extension_path(home_dir: Path | None = None) -> Path:
    user_home = home_dir if home_dir is not None else Path.home()
    return user_home / ".pi" / "agent" / "extensions" / "ingatan.ts"


def install_changes(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[ConfigChange]:
    cmd = resolve_ingatan_command()
    server_env = managed_env("pi", env=env)
    change = ensure_managed_text_file(
        extension_path(home_dir),
        render_pi_extension(cmd, server_env),
    )
    return [change] if change is not None else []
