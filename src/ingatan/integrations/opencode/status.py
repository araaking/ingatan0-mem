"""Read-only inspection of OpenCode Ingatan installation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.integrations._shared import launcher_problem
from ingatan.integrations.opencode.install import config_dir, mcp_entry
from ingatan.integrations.opencode.plugin_ts import PLUGIN_VERSION

__all__ = ["OpenCodeStatus", "embedded_command", "inspect_status", "is_outdated"]

_SETUP = "`ingatan setup --client opencode`"
_VERSION = re.compile(r"\A// ingatan-(?:plugin|extension)-version: (\d+)$", re.MULTILINE)
_EMBEDDED = re.compile(r"^const INGATAN_CMD = (\".*\");$", re.MULTILINE)


@dataclass(frozen=True)
class OpenCodeStatus:
    mcp_configured: bool
    plugin_installed: bool
    warnings: tuple[str, ...] = ()


def embedded_command(path: Path) -> str:
    """The program an installed TypeScript plugin starts, "" when it cannot be read."""
    try:
        match = _EMBEDDED.search(path.read_text(encoding="utf-8", errors="replace"))
        return str(json.loads(match.group(1))) if match else ""
    except (OSError, ValueError):
        return ""


def is_outdated(path: Path, current: int) -> bool:
    """Whether an installed TypeScript plugin has a lower version than the one of this Ingatan."""
    try:
        match = _VERSION.search(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False
    return match is not None and int(match.group(1)) < current


def inspect_status(
    home_dir: Path | None = None, *, env: Mapping[str, str] | None = None
) -> OpenCodeStatus:
    folder = config_dir(home_dir, env)
    plugin_path = folder / "plugins" / "ingatan.ts"
    warnings: list[str] = []

    entry: Any = None
    cfg_path = folder / "opencode.json"
    if cfg_path.is_file():
        try:
            data: Any = json.loads(cfg_path.read_bytes().decode("utf-8-sig"))
        except (OSError, ValueError) as exc:
            warnings.append(f"{cfg_path} invalid JSON: {exc}")
        else:
            mcp: Any = data.get("mcp") if isinstance(data, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            entry = mcp_entry(mcp) if isinstance(mcp, dict) else None  # pyright: ignore[reportUnknownArgumentType]
    mcp_ok = isinstance(entry, dict) and bool(entry.get("command") or entry.get("url"))  # pyright: ignore[reportUnknownMemberType]
    if mcp_ok and (entry.get("enabled") is False or entry.get("disabled") is True):
        mcp_ok = False
        warnings.append(f"The Ingatan server in {cfg_path} is turned off.")
    if mcp_ok:
        words: Any = entry.get("command")
        first = words[0] if isinstance(words, list) and words else ""  # pyright: ignore[reportUnknownVariableType]
        if problem := launcher_problem(str(first)):  # pyright: ignore[reportUnknownArgumentType]
            mcp_ok = False
            warnings.append(f"The Ingatan server in {cfg_path} {problem}. Run {_SETUP}.")

    plugin_ok = plugin_path.is_file()
    if plugin_ok and (problem := launcher_problem(embedded_command(plugin_path))):
        plugin_ok = False
        warnings.append(f"{plugin_path} {problem}. Run {_SETUP}.")
    elif plugin_ok and is_outdated(plugin_path, PLUGIN_VERSION):
        plugin_ok = False
        warnings.append(
            f"{plugin_path} is from an earlier Ingatan: OpenCode 2 does not run it, and "
            f"OpenCode 1 does not show its brief to the model. Run {_SETUP}."
        )
    return OpenCodeStatus(
        mcp_configured=mcp_ok, plugin_installed=plugin_ok, warnings=tuple(warnings)
    )
