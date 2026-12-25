"""Install Ingatan into Antigravity (MCP config, native plugin + hooks, skill, GEMINI.md)."""

from __future__ import annotations

import json
import shutil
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
    repair_launcher,
    resolve_ingatan_command,
)
from ingatan.integrations.antigravity.templates import (
    AGENTS_MD,
    GEMINI_MD_BLOCK,
    PLUGIN_JSON,
    SKILL_MD,
    hooks_json,
)

__all__ = [
    "MCP_CONFIG_REL",
    "OLDER_MCP_CONFIG_REL",
    "PLUGIN_REL",
    "SHARED_SKILL_REL",
    "has_start",
    "install_changes",
    "mcp_config_changes",
    "plugin_changes",
]

SERVER_NAME = "ingatan"
# What every current Antigravity reads (the `agy` CLI, the app and the IDE share it).
MCP_CONFIG_REL = Path(".gemini") / "config" / "mcp_config.json"
# What an IDE from before the shared folder reads. The CLI ignores it.
OLDER_MCP_CONFIG_REL = Path(".gemini") / "antigravity" / "mcp_config.json"
PLUGIN_REL = Path(".gemini") / "config" / "plugins" / "ingatan"
BY_HAND = "Add it yourself: agy mcp add ingatan ingatan serve"
SHARED_SKILL_REL = Path(".agents") / "skills" / "ingatan-memory" / "SKILL.md"


def has_start(entry: Any) -> bool:
    """Whether an `mcpServers` entry says how to start or reach a server."""
    if not isinstance(entry, dict):
        return False
    starts = (entry.get(key) for key in ("command", "url", "serverUrl"))  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    return any(isinstance(value, str) and bool(value.strip()) for value in starts)  # pyright: ignore[reportUnknownVariableType]


def _entry_in(path: Path) -> dict[str, Any] | None:
    """The `ingatan` entry of an MCP config file, when it starts a server. Never raises."""
    try:
        servers = json.loads(path.read_bytes().decode("utf-8-sig"))["mcpServers"]
        entry = servers[SERVER_NAME]
    except (OSError, ValueError, LookupError, TypeError):
        return None
    return entry if has_start(entry) else None


def _change_of(path: Path, entry: Mapping[str, Any]) -> ConfigChange | None:
    def mutate(data: dict[str, Any]) -> bool:
        servers = data.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ConfigError(f"`mcpServers` in {path} is not a JSON object. {BY_HAND}")
        existing = servers.get(SERVER_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(existing, dict) and has_start(existing):
            return repair_launcher(existing, resolve_ingatan_command())  # pyright: ignore[reportUnknownArgumentType]
        base = dict(existing) if isinstance(existing, dict) else {}  # pyright: ignore[reportUnknownArgumentType]
        servers[SERVER_NAME] = {**base, **entry}
        return True

    return merge_json_file(path, mutate, by_hand_hint=BY_HAND)


def mcp_config_changes(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[ConfigChange]:
    """Register `ingatan serve` where Antigravity looks for MCP servers.

    That is `~/.gemini/config/mcp_config.json`. An IDE from before that folder reads
    `~/.gemini/antigravity/mcp_config.json` instead, so the entry goes there too when the
    IDE's folder exists (it is never created: that would only look like an installed IDE).
    An entry that starts a server is left alone in either file, and an entry of one's own in
    the older file (another launcher, a business in its `env`) is what the shared file gets.
    """
    user_home = home_dir if home_dir is not None else Path.home()
    shared, older = user_home / MCP_CONFIG_REL, user_home / OLDER_MCP_CONFIG_REL
    entry: dict[str, Any] = {
        "command": resolve_ingatan_command(),
        "args": ["serve"],
        "env": managed_env("antigravity", env=env),
    }
    own = _entry_in(older)
    if own is not None and ("command" not in own or shutil.which(str(own["command"]))):
        entry = own
    changes: list[ConfigChange | None] = []
    # A copy in the plugin folder is loaded as well: with both, two servers would start.
    if _entry_in(user_home / PLUGIN_REL / "mcp_config.json") is None:
        changes.append(_change_of(shared, entry))
    if older.parent.is_dir() and older.resolve() != shared.resolve():
        changes.append(_change_of(older, entry))
    return [change for change in changes if change is not None]


def plugin_changes(home_dir: Path | None = None) -> list[ConfigChange]:
    """Build changes for the native Antigravity plugin (`~/.gemini/config/plugins/ingatan/`)."""
    user_home = home_dir if home_dir is not None else Path.home()
    plugin_root = user_home / PLUGIN_REL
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
    changes = mcp_config_changes(user_home, env=env)
    changes.extend(plugin_changes(user_home))
    skill = ensure_managed_text_file(user_home / SHARED_SKILL_REL, SKILL_MD)
    if skill is not None:
        changes.append(skill)
    if write_gemini_md:
        gemini_md = merge_managed_markdown(user_home / ".gemini" / "GEMINI.md", GEMINI_MD_BLOCK)
        if gemini_md is not None:
            changes.append(gemini_md)
    return changes
