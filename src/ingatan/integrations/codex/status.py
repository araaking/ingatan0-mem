"""Read-only status check for Codex CLI integration."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.integrations._shared import launcher_problem
from ingatan.integrations.codex.install import (
    HOOK_EVENTS,
    _handlers,  # pyright: ignore[reportPrivateUsage]
    _is_flat_ingatan_hook,  # pyright: ignore[reportPrivateUsage]
    _runs_ingatan_codex_hook,  # pyright: ignore[reportPrivateUsage]
    codex_home,
)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib
from ingatan.scope import resolve_hook_opt_in

__all__ = ["CodexStatus", "inspect_status"]


@dataclass(frozen=True)
class CodexStatus:
    mcp_configured: bool
    hooks_enabled: bool
    hooks_installed: bool
    missing_events: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def inspect_status(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> CodexStatus:
    base = codex_home(home_dir, env)
    toml_path = base / "config.toml"
    hooks_path = base / "hooks.json"
    warnings: list[str] = []

    mcp_ok = False
    # Codex enables hooks by default; only an explicit `false` turns them off.
    hooks_enabled = True
    if toml_path.is_file():
        try:
            parsed = tomllib.loads(toml_path.read_bytes().decode("utf-8-sig"))
        except Exception as exc:
            warnings.append(f"{toml_path} invalid TOML: {exc}")
        else:
            servers = parsed.get("mcp_servers")
            if isinstance(servers, dict):
                entry = servers.get("ingatan")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                mcp_ok = isinstance(entry, dict) and bool(entry.get("command") or entry.get("url"))  # pyright: ignore[reportUnknownMemberType]
                if mcp_ok and entry.get("enabled") is False:  # pyright: ignore[reportOptionalMemberAccess,reportUnknownMemberType]
                    mcp_ok = False
                    warnings.append(f"The Ingatan server in {toml_path} has `enabled = false`.")
                elif mcp_ok and (
                    problem := launcher_problem(str(entry.get("command") or ""))  # pyright: ignore[reportOptionalMemberAccess,reportUnknownMemberType,reportUnknownArgumentType]
                ):
                    mcp_ok = False
                    warnings.append(f"The Ingatan server in {toml_path} {problem}.")
            features = parsed.get("features")
            if isinstance(features, dict):
                hooks_enabled = (
                    features.get("hooks") is not False  # pyright: ignore[reportUnknownMemberType]
                    and features.get("codex_hooks") is not False  # pyright: ignore[reportUnknownMemberType]
                )

    required = tuple(HOOK_EVENTS)
    if resolve_hook_opt_in("file_recall", env):
        required += ("PreToolUse",)
    core = ("SessionStart", "UserPromptSubmit", "Stop")
    missing: list[str] = []
    broken: str | None = None
    if not hooks_path.is_file():
        missing = list(required)
    else:
        try:
            data: Any = json.loads(hooks_path.read_bytes().decode("utf-8-sig"))
        except (OSError, ValueError) as exc:
            warnings.append(f"{hooks_path} invalid JSON: {exc}")
            missing = list(required)
        else:
            hooks_obj = data.get("hooks") if isinstance(data, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if not isinstance(hooks_obj, dict):
                missing = list(required)
            else:
                for event in required:
                    entries = hooks_obj.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                    if isinstance(entries, list) and any(
                        _is_flat_ingatan_hook(item)
                        for item in entries  # pyright: ignore[reportUnknownVariableType]
                    ):
                        warnings.append(
                            f"{hooks_path}: `{event}` uses the old flat hook shape; "
                            "run `ingatan setup --client codex` to rewrite it."
                        )
                    for item in entries if isinstance(entries, list) else []:  # pyright: ignore[reportUnknownVariableType]
                        for handler in _handlers(item):
                            if _runs_ingatan_codex_hook(handler):
                                line = str(handler.get("command") or "")
                                broken = broken or launcher_problem(line, is_line=True)
                    if not isinstance(entries, list) or not any(
                        _runs_ingatan_codex_hook(item)
                        for item in entries  # pyright: ignore[reportUnknownVariableType]
                    ):
                        missing.append(event)

    hooks_ok = hooks_path.is_file() and not any(e in missing for e in core)
    if broken:
        hooks_ok = False
        warnings.append(f"A hook in {hooks_path} {broken}. Run `ingatan setup --client codex`.")
    if hooks_ok and missing:
        warnings.append(
            f"{hooks_path} has no Ingatan hook for {', '.join(missing)}; "
            "add it with `ingatan setup --client codex`."
        )
    if hooks_ok and not hooks_enabled:
        warnings.append("Codex hooks are turned off ([features] hooks = false) in config.toml.")
    return CodexStatus(
        mcp_configured=mcp_ok,
        hooks_enabled=hooks_enabled,
        hooks_installed=hooks_ok,
        missing_events=tuple(missing),
        warnings=tuple(warnings),
    )
