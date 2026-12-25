"""Read-only inspection of Antigravity Ingatan installation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.integrations._shared import launcher_problem
from ingatan.integrations.antigravity.install import (
    MCP_CONFIG_REL,
    OLDER_MCP_CONFIG_REL,
    PLUGIN_REL,
    SHARED_SKILL_REL,
    has_start,
)

__all__ = ["AntigravityStatus", "inspect_status"]

_EVENTS = ("SessionStart", "PreInvocation", "PostToolUse", "Stop")
_SETUP = "`ingatan setup --client antigravity`"


@dataclass(frozen=True)
class AntigravityStatus:
    # The server is registered where the CLI and every current Antigravity look for it.
    mcp_configured: bool
    plugin_installed: bool
    hooks_installed: bool
    shared_skill_installed: bool
    gemini_md_configured: bool
    warnings: tuple[str, ...] = ()
    # The server is registered in the file only an older IDE reads.
    older_ide_mcp_configured: bool = False


def _read_object(path: Path, warnings: list[str]) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data: Any = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError) as exc:
        warnings.append(f"{path} cannot be read as JSON: {exc}")
        return {}
    if not isinstance(data, dict):
        warnings.append(f"{path} is not a JSON object")
        return {}
    return data  # pyright: ignore[reportUnknownVariableType]


def _mcp_state(path: Path, warnings: list[str]) -> tuple[bool, bool]:
    """`(the file has an Ingatan server, that server can start)`."""
    servers: Any = _read_object(path, warnings).get("mcpServers")
    entry: Any = servers.get("ingatan") if isinstance(servers, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not has_start(entry):
        return False, False
    if entry.get("disabled") is True:
        warnings.append(
            f"The Ingatan server in {path} is turned off. Turn it on with `agy mcp enable ingatan`."
        )
        return True, False
    command = entry.get("command")
    problem = launcher_problem(command) if isinstance(command, str) else None
    if problem:
        warnings.append(f"The Ingatan server in {path} {problem}.")
    return True, problem is None


def _hooks_ready(path: Path, warnings: list[str]) -> bool:
    """Whether the plugin's hooks are there, turned on and able to start."""
    found: dict[str, list[str]] = {}
    enabled = True
    for spec in _read_object(path, warnings).values():
        if not isinstance(spec, dict):
            continue
        for event in _EVENTS:
            entries: Any = spec.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            for entry in entries if isinstance(entries, list) else []:  # pyright: ignore[reportUnknownVariableType]
                nested = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                for handler in nested if isinstance(nested, list) else [entry]:  # pyright: ignore[reportUnknownVariableType]
                    line = str(handler.get("command") or "") if isinstance(handler, dict) else ""  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                    if "ingatan" in line:
                        found.setdefault(event, []).append(line)
                        enabled = enabled and spec.get("enabled") is not False  # pyright: ignore[reportUnknownMemberType]
    missing = [event for event in _EVENTS if event not in found]
    if missing and path.is_file():
        warnings.append(
            f"{path} has no Ingatan hook for {', '.join(missing)}; add it with {_SETUP}."
        )
    if not enabled:
        warnings.append(f"The Ingatan hooks in {path} are turned off (`enabled` is false).")
    problems = {launcher_problem(line, is_line=True) for lines in found.values() for line in lines}
    warnings.extend(f"A hook in {path} {problem}." for problem in sorted(filter(None, problems)))
    return bool(found) and enabled and problems == {None}


def inspect_status(home_dir: Path | None = None) -> AntigravityStatus:
    user_home = home_dir if home_dir is not None else Path.home()
    warnings: list[str] = []
    shared, older = user_home / MCP_CONFIG_REL, user_home / OLDER_MCP_CONFIG_REL
    plugin_root = user_home / PLUGIN_REL

    in_shared, shared_ok = _mcp_state(shared, warnings)
    in_plugin, plugin_ok = _mcp_state(plugin_root / "mcp_config.json", warnings)
    if older.resolve() == shared.resolve():
        in_older = older_ok = False
    else:
        in_older, older_ok = _mcp_state(older, warnings)
    if in_shared and in_plugin:
        warnings.append(
            f"The Ingatan server is in both {shared} and the plugin's mcp_config.json, so it "
            "is started twice. Remove one of them."
        )
    if in_older and not in_shared and not in_plugin:
        warnings.append(
            f"The Ingatan server is registered in {older} only, which the `agy` CLI does not "
            f"read. Run {_SETUP} to add it to {shared}."
        )

    plugin_installed = (plugin_root / "plugin.json").is_file()
    switches: Any = _read_object(user_home / ".gemini" / "config" / "config.json", warnings).get(
        "plugins"
    )
    switch: Any = switches.get("ingatan") if isinstance(switches, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if plugin_installed and isinstance(switch, dict) and switch.get("enabled") is False:  # pyright: ignore[reportUnknownMemberType]
        plugin_installed = False
        warnings.append(
            "The Ingatan plugin is turned off. Turn it on with `agy plugin enable ingatan`."
        )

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
        mcp_configured=shared_ok or plugin_ok,
        plugin_installed=plugin_installed,
        hooks_installed=_hooks_ready(plugin_root / "hooks.json", warnings),
        shared_skill_installed=(user_home / SHARED_SKILL_REL).is_file(),
        gemini_md_configured=gemini_md_ok,
        warnings=tuple(warnings),
        older_ide_mcp_configured=older_ok,
    )
