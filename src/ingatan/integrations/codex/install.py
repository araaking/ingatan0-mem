"""Install Ingatan into Codex CLI (`$CODEX_HOME/config.toml` and `$CODEX_HOME/hooks.json`)."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ingatan.errors import ConfigError
from ingatan.integrations._shared import (
    ConfigChange,
    managed_env,
    merge_json_file,
    merge_toml_sections,
    repair_launcher,
    resolve_ingatan_command,
)
from ingatan.integrations._shared import (
    shell_command as _shell_command,
)
from ingatan.scope import resolve_hook_opt_in

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

__all__ = [
    "HOOK_EVENTS",
    "codex_home",
    "config_toml_change",
    "hooks_json_change",
    "install_changes",
]

BY_HAND_TOML = "Add [mcp_servers.ingatan] and [features] hooks = true to ~/.codex/config.toml."
BY_HAND_HOOKS = "Add the Ingatan hooks to ~/.codex/hooks.json as docs/setup-codex.md shows."
# Codex event -> (`ingatan hook` event, matcher). Codex has no PostToolUseFailure: failed
# commands arrive on PostToolUse.
HOOK_EVENTS: dict[str, tuple[str, str]] = {
    "SessionStart": ("session-start", ""),
    "UserPromptSubmit": ("user-prompt", ""),
    "Stop": ("stop", ""),
    "PostToolUse": ("post-tool-use", "Bash"),
    "PreCompact": ("pre-compact", ""),
    "SubagentStart": ("subagent-start", ""),
}


# `[hooks] file_recall` only: Codex reports file edits as `apply_patch`.
_EDIT_EVENT = ("pre-tool-use", "apply_patch|Edit|Write")


def codex_home(home_dir: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    raw = (source.get("CODEX_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    user_home = home_dir if home_dir is not None else Path.home()
    return user_home / ".codex"


def _handlers(entry: Any) -> list[dict[str, Any]]:
    """The handlers of one item of an event array: nested ones, or the item itself (flat)."""
    nested = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    items: list[Any] = nested if isinstance(nested, list) else [entry]  # pyright: ignore[reportUnknownVariableType]
    return [item for item in items if isinstance(item, dict)]


def _runs_ingatan_codex_hook(entry: Any) -> bool:
    for handler in _handlers(entry):
        cmd = str(handler.get("command") or "")  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        args = handler.get("args")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        words = [cmd, *(str(a) for a in args)] if isinstance(args, list) else [cmd]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
        line = f" {' '.join(words)} "
        if "ingatan" in line and " hook " in line:
            return True
    return False


def _is_flat_ingatan_hook(entry: Any) -> bool:
    """A handler placed directly in the event array (the pre-nested shape) that is ours."""
    return isinstance(entry, dict) and "hooks" not in entry and _runs_ingatan_codex_hook(entry)


def config_toml_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Add `[mcp_servers.ingatan]` and `[features] hooks = true` to Codex `config.toml`."""
    path = codex_home(home_dir, env) / "config.toml"
    cmd = resolve_ingatan_command()
    server_env = managed_env("codex", env=env)

    existing_has_server = moved = False
    hooks: Any = None
    if path.is_file():
        try:
            parsed = tomllib.loads(path.read_bytes().decode("utf-8-sig"))
        except Exception as exc:
            raise ConfigError(f"{path} is not valid TOML ({exc}). {BY_HAND_TOML}") from exc
        features = parsed.get("features")
        hooks = features.get("hooks") if isinstance(features, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        servers = parsed.get("mcp_servers")
        if isinstance(servers, dict):
            entry = servers.get("ingatan")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if isinstance(entry, dict) and (entry.get("command") or entry.get("url")):  # pyright: ignore[reportUnknownMemberType]
                existing_has_server = True
                moved = repair_launcher(entry, cmd)  # pyright: ignore[reportUnknownArgumentType]

    # Already on, however it is spelled (`features.hooks = true`, an inline table).
    sections: dict[str, dict[str, Any]] = {} if hooks is True else {"features": {"hooks": True}}
    replace_sections: frozenset[str] = frozenset()
    if moved:
        sections["mcp_servers.ingatan"] = {"command": cmd}
    if not existing_has_server:
        sections["mcp_servers.ingatan"] = {
            "command": cmd,
            "args": ["serve"],
            "env": server_env,
        }
        replace_sections = frozenset({"mcp_servers.ingatan"})

    def merge() -> ConfigChange | None:
        return merge_toml_sections(
            path, sections, replace_sections=replace_sections, by_hand_hint=BY_HAND_TOML
        )

    try:
        return merge()
    except ConfigError:
        if hooks is not None or "features" not in sections:
            raise
        # `features` is spelled in a way that takes no `[features]` table. Hooks are on
        # without the key, so that is no reason to leave the server out.
        del sections["features"]
        return merge()


def hooks_json_change(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigChange | None:
    """Add the missing Ingatan entries (`HOOK_EVENTS`) to Codex `hooks.json`."""
    path = codex_home(home_dir, env) / "hooks.json"
    cmd = resolve_ingatan_command()
    desired: dict[str, dict[str, Any]] = {}
    events = dict(HOOK_EVENTS)
    if resolve_hook_opt_in("usage_reminder", env):  # sees Ingatan's own tools too
        events["PostToolUse"] = ("post-tool-use", "Bash|mcp__ingatan__.*")
    if resolve_hook_opt_in("file_recall", env):
        events["PreToolUse"] = _EDIT_EVENT
    for event, (name, matcher) in events.items():
        handler = {
            "type": "command",
            "command": _shell_command(cmd, "hook", "--harness", "codex", "--agent", "codex", name),
        }
        desired[event] = {**({"matcher": matcher} if matcher else {}), "hooks": [handler]}

    def mutate(data: dict[str, Any]) -> bool:
        hooks = data.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ConfigError(f"`hooks` in {path} is not a JSON object. {BY_HAND_HOOKS}")
        changed = False
        for entries in hooks.values():  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            for item in entries if isinstance(entries, list) else []:  # pyright: ignore[reportUnknownVariableType]
                for handler in _handlers(item):
                    if _runs_ingatan_codex_hook(handler):
                        changed = repair_launcher(handler, cmd, is_line=True) or changed
        for event, entry in desired.items():
            current = hooks.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if current is None:
                hooks[event] = [entry]
                changed = True
            elif not isinstance(current, list):
                raise ConfigError(f"`hooks.{event}` in {path} is not a list. {BY_HAND_HOOKS}")
            elif not any(_runs_ingatan_codex_hook(item) for item in current):  # pyright: ignore[reportUnknownVariableType]
                current.append(entry)  # pyright: ignore[reportUnknownMemberType]
                changed = True
            else:
                # Older installs wrote the handler flat in the event array; Codex documents
                # `[{"matcher"?, "hooks": [handler]}]`, so wrap only Ingatan's own flat ones.
                for item in current:  # pyright: ignore[reportUnknownVariableType]
                    # The matcher from before the reminder was on, on an entry that is all ours.
                    if (
                        event == "PostToolUse"
                        and entry["matcher"] != "Bash"
                        and isinstance(item, dict)
                        and item.get("matcher") == "Bash"  # pyright: ignore[reportUnknownMemberType]
                        and all(_runs_ingatan_codex_hook(h) for h in item.get("hooks") or [])  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                    ):
                        item["matcher"] = entry["matcher"]
                        changed = True
                for index, item in enumerate(current):  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
                    if _is_flat_ingatan_hook(item):
                        current[index] = {"hooks": [item]}  # pyright: ignore[reportUnknownMemberType]
                        changed = True
        return changed

    return merge_json_file(
        path,
        mutate,
        by_hand_hint=BY_HAND_HOOKS,
        note="Newly added Codex hooks must be approved via `/hooks` in Codex.",
    )


def install_changes(
    home_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[ConfigChange]:
    changes: list[ConfigChange] = []
    for change in (
        config_toml_change(home_dir, env=env),
        hooks_json_change(home_dir, env=env),
    ):
        if change is not None:
            changes.append(change)
    return changes
