"""Read-only inspection of Antigravity Ingatan installation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.integrations.antigravity.install import SHARED_SKILL_REL

__all__ = ["AntigravityStatus", "inspect_status"]


@dataclass(frozen=True)
class AntigravityStatus:
    mcp_configured: bool
    plugin_installed: bool
    hooks_installed: bool
    shared_skill_installed: bool
    gemini_md_configured: bool
    warnings: tuple[str, ...] = ()


def _has_mcp_entry(path: Path) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"{path} invalid JSON: {exc}"
    if not isinstance(data, dict):
        return False, f"{path} is not a JSON object"
    servers: Any = data.get("mcpServers")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not isinstance(servers, dict):
        return False, None
    entry: Any = servers.get("ingatan")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    return isinstance(entry, dict) and bool(entry.get("command") or entry.get("url")), None  # pyright: ignore[reportUnknownMemberType]


def inspect_status(home_dir: Path | None = None) -> AntigravityStatus:
    user_home = home_dir if home_dir is not None else Path.home()
    warnings: list[str] = []

    mcp_global, err1 = _has_mcp_entry(user_home / ".gemini" / "antigravity" / "mcp_config.json")
    if err1:
        warnings.append(err1)
    plugin_root = user_home / ".gemini" / "config" / "plugins" / "ingatan"
    mcp_plugin, err2 = _has_mcp_entry(plugin_root / "mcp_config.json")
    if err2:
        warnings.append(err2)
    if mcp_global and mcp_plugin:
        warnings.append(
            "ingatan MCP is defined in both global mcp_config.json and plugin mcp_config.json"
        )

    plugin_installed = (plugin_root / "plugin.json").is_file()
    hooks_path = plugin_root / "hooks.json"
    hooks_installed = hooks_path.is_file()
    if hooks_installed:
        hooks_text = hooks_path.read_text(encoding="utf-8", errors="replace")
        missing = [
            e
            for e in ("SessionStart", "PreInvocation", "PostToolUse", "Stop")
            if f'"{e}"' not in hooks_text
        ]
        if missing:
            warnings.append(
                f"{hooks_path} has no Ingatan hook for {', '.join(missing)}; "
                "add it with `ingatan setup --client antigravity`."
            )
    shared_skill = (user_home / SHARED_SKILL_REL).is_file()
    gemini_md_path = user_home / ".gemini" / "GEMINI.md"
    gemini_md_ok = False
    if gemini_md_path.is_file():
        try:
            gemini_md_ok = "<!-- ingatan:start -->" in gemini_md_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError as exc:
            warnings.append(f"{gemini_md_path} cannot be read: {exc}")
    return AntigravityStatus(
        mcp_configured=mcp_global or mcp_plugin,
        plugin_installed=plugin_installed,
        hooks_installed=hooks_installed,
        shared_skill_installed=shared_skill,
        gemini_md_configured=gemini_md_ok,
        warnings=tuple(warnings),
    )
