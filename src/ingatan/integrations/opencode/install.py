"""Install Ingatan into OpenCode (`opencode.json` MCP entry + `plugins/ingatan.ts`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ingatan.errors import ConfigError
from ingatan.integrations._shared import (
    ConfigChange,
    ensure_managed_text_file,
    managed_env,
    merge_json_file,
    resolve_ingatan_command,
)
from ingatan.integrations.opencode.plugin_ts import render_opencode_plugin

__all__ = ["install_changes", "opencode_mcp_change", "opencode_plugin_change"]

BY_HAND = "Add `mcp.ingatan` to ~/.config/opencode/opencode.json manually."


def opencode_mcp_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Register `ingatan serve` in `~/.config/opencode/opencode.json` under `mcp.ingatan`."""
    user_home = home_dir if home_dir is not None else Path.home()
    path = user_home / ".config" / "opencode" / "opencode.json"
    cmd = resolve_ingatan_command()
    server_env = managed_env("opencode", env=env)

    def mutate(data: dict[str, Any]) -> bool:
        mcp = data.setdefault("mcp", {})
        if not isinstance(mcp, dict):
            raise ConfigError(f"`mcp` in {path} is not a JSON object. {BY_HAND}")
        existing = mcp.get("ingatan")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(existing, dict) and (existing.get("command") or existing.get("url")):  # pyright: ignore[reportUnknownMemberType]
            return False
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
    user_home = home_dir if home_dir is not None else Path.home()
    path = user_home / ".config" / "opencode" / "plugins" / "ingatan.ts"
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
