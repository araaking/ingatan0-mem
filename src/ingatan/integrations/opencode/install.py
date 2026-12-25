"""Install Ingatan into OpenCode (`opencode.json` MCP entry + `plugins/ingatan.ts`)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ingatan.errors import ConfigError
from ingatan.integrations._shared import (
    ConfigChange,
    ensure_managed_text_file,
    managed_env,
    merge_json_file,
    repair_launcher,
    resolve_ingatan_command,
)
from ingatan.integrations.opencode.plugin_ts import render_opencode_plugin

__all__ = [
    "config_dir",
    "install_changes",
    "mcp_entry",
    "opencode_mcp_change",
    "opencode_plugin_change",
]

NAME = "ingatan"
BY_HAND = "Add it yourself: opencode mcp add --global ingatan -- ingatan serve"


def config_dir(home_dir: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    """OpenCode's global folder: `$XDG_CONFIG_HOME/opencode`, else `~/.config/opencode`."""
    source = os.environ if env is None else env
    base = (source.get("XDG_CONFIG_HOME") or "").strip()
    user_home = home_dir if home_dir is not None else Path.home()
    return (Path(base) if base else user_home / ".config") / "opencode"


def mcp_entry(mcp: Mapping[str, Any]) -> Any:
    """The `ingatan` server in an `mcp` object: `mcp.ingatan`, or `mcp.servers.ingatan`, where
    OpenCode 2 keeps it (it still reads the first spelling)."""
    servers = mcp.get("servers")
    nested = servers.get(NAME) if isinstance(servers, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    return nested if isinstance(nested, dict) else mcp.get(NAME)  # pyright: ignore[reportUnknownVariableType]


def opencode_mcp_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Register `ingatan serve` in OpenCode's global `opencode.json` under `mcp`."""
    path = config_dir(home_dir, env) / "opencode.json"
    cmd = resolve_ingatan_command()
    server_env = managed_env("opencode", env=env)

    def mutate(data: dict[str, Any]) -> bool:
        mcp = data.setdefault("mcp", {})
        if not isinstance(mcp, dict):
            raise ConfigError(f"`mcp` in {path} is not a JSON object. {BY_HAND}")
        existing = mcp_entry(mcp)  # pyright: ignore[reportUnknownArgumentType]
        if isinstance(existing, dict) and (existing.get("command") or existing.get("url")):  # pyright: ignore[reportUnknownMemberType]
            return repair_launcher(existing, cmd)  # pyright: ignore[reportUnknownArgumentType]
        mcp["ingatan"] = {
            "type": "local",
            "command": [cmd, "serve"],
            "environment": server_env,
            "enabled": True,
        }
        return True

    return merge_json_file(path, mutate, by_hand_hint=BY_HAND)


def opencode_plugin_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Install the OpenCode TypeScript plugin (`~/.config/opencode/plugins/ingatan.ts`)."""
    path = config_dir(home_dir, env) / "plugins" / "ingatan.ts"
    cmd = resolve_ingatan_command()
    server_env = managed_env("opencode", env=env)
    return ensure_managed_text_file(path, render_opencode_plugin(cmd, server_env))


def install_changes(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[ConfigChange]:
    changes: list[ConfigChange] = []
    for change in (
        opencode_mcp_change(home_dir, env=env),
        opencode_plugin_change(home_dir, env=env),
    ):
        if change is not None:
            changes.append(change)
    return changes
