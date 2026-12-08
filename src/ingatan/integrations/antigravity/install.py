"""Install Ingatan into Antigravity (MCP config, native plugin + hooks, skill, GEMINI.md)."""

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
    merge_managed_markdown,
    resolve_ingatan_command,
)
from ingatan.integrations.antigravity.templates import (
    AGENTS_MD,
    GEMINI_MD_BLOCK,
    PLUGIN_JSON,
    SKILL_MD,
    hooks_json,
)

__all__ = ["SHARED_SKILL_REL", "install_changes", "mcp_config_change", "plugin_changes"]

SERVER_NAME = "ingatan"
BY_HAND = "Add `ingatan` to ~/.gemini/antigravity/mcp_config.json manually."
SHARED_SKILL_REL = Path(".agents") / "skills" / "ingatan-memory" / "SKILL.md"


def _has_start(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    cmd = entry.get("command")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    url = entry.get("url")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    return (isinstance(cmd, str) and bool(cmd.strip())) or (
        isinstance(url, str) and bool(url.strip())
    )


def mcp_config_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Register `ingatan serve` in `~/.gemini/antigravity/mcp_config.json`."""
    user_home = home_dir if home_dir is not None else Path.home()
    path = user_home / ".gemini" / "antigravity" / "mcp_config.json"
    cmd = resolve_ingatan_command()
    server_env = managed_env("antigravity", env=env)

    def mutate(data: dict[str, Any]) -> bool:
        servers = data.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ConfigError(f"`mcpServers` in {path} is not a JSON object. {BY_HAND}")
        existing = servers.get(SERVER_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if _has_start(existing):
            return False
        base = dict(existing) if isinstance(existing, dict) else {}  # pyright: ignore[reportUnknownArgumentType]
        servers[SERVER_NAME] = {
            **base,
            "command": cmd,
            "args": ["serve"],
            "env": server_env,
        }
        return True

    return merge_json_file(path, mutate, by_hand_hint=BY_HAND)


def plugin_changes(home_dir: Path | None = None) -> list[ConfigChange]:
    """Build changes for the native Antigravity plugin (`~/.gemini/config/plugins/ingatan/`)."""
    user_home = home_dir if home_dir is not None else Path.home()
    plugin_root = user_home / ".gemini" / "config" / "plugins" / "ingatan"
    cmd = resolve_ingatan_command()
    targets: tuple[tuple[Path, str], ...] = (
        (plugin_root / "plugin.json", PLUGIN_JSON),
        (plugin_root / "hooks.json", hooks_json(cmd)),
        (plugin_root / "rules" / "AGENTS.md", AGENTS_MD),
        (plugin_root / "skills" / "ingatan-memory" / "SKILL.md", SKILL_MD),
    )
    changes: list[ConfigChange] = []
    for path, content in targets:
        change = ensure_managed_text_file(path, content)
        if change is not None:
            changes.append(change)
    return changes


def install_changes(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    write_gemini_md: bool = True,
) -> list[ConfigChange]:
    """All pending changes to configure Antigravity + cross-harness shared skill."""
    user_home = home_dir if home_dir is not None else Path.home()
    changes: list[ConfigChange] = []
    mcp = mcp_config_change(user_home, env=env)
    if mcp is not None:
        changes.append(mcp)
    changes.extend(plugin_changes(user_home))
    skill = ensure_managed_text_file(user_home / SHARED_SKILL_REL, SKILL_MD)
    if skill is not None:
        changes.append(skill)
    if write_gemini_md:
        gemini_md = merge_managed_markdown(user_home / ".gemini" / "GEMINI.md", GEMINI_MD_BLOCK)
        if gemini_md is not None:
            changes.append(gemini_md)
    return changes
