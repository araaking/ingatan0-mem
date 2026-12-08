"""Read-only inspection of OpenCode Ingatan installation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["OpenCodeStatus", "inspect_status"]


@dataclass(frozen=True)
class OpenCodeStatus:
    mcp_configured: bool
    plugin_installed: bool
    warnings: tuple[str, ...] = ()


def inspect_status(home_dir: Path | None = None) -> OpenCodeStatus:
    user_home = home_dir if home_dir is not None else Path.home()
    cfg_path = user_home / ".config" / "opencode" / "opencode.json"
    plugin_path = user_home / ".config" / "opencode" / "plugins" / "ingatan.ts"
    warnings: list[str] = []

    mcp_ok = False
    if cfg_path.is_file():
        try:
            data: Any = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            warnings.append(f"{cfg_path} invalid JSON: {exc}")
        else:
            mcp = data.get("mcp") if isinstance(data, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if isinstance(mcp, dict):
                entry: Any = mcp.get("ingatan")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                mcp_ok = (
                    isinstance(entry, dict)
                    and entry.get("enabled", True) is not False  # pyright: ignore[reportUnknownMemberType]
                    and bool(entry.get("command") or entry.get("url"))  # pyright: ignore[reportUnknownMemberType]
                )

    return OpenCodeStatus(
        mcp_configured=mcp_ok,
        plugin_installed=plugin_path.is_file(),
        warnings=tuple(warnings),
    )
