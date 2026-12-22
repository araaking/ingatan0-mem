"""Add the Ingatan MCP server to Claude Code's `.mcp.json`, and its hooks to `settings.json`.

Nothing here writes on its own. `mcp_entry_change` works out the change, the caller shows
it (`diff_lines`) and asks, and only then calls `write_change`. The file belongs to another
application, so everything in it that is not the `ingatan` entry is carried over as it is.

An `ingatan` entry that already starts the server, in whatever way (`uvx ingatan serve`, a
full path, a URL), is carried over as well: the path or the launcher in it is somebody's
choice, and may be the thing that makes it work. `own_start` says how such an entry starts
the server, so that the caller can report it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ingatan.errors import ConfigError
from ingatan.integrations._shared import (
    ConfigChange,
    diff_lines,
    managed_env,
    merge_json_file,
    resolve_ingatan_command,
    write_change,
)

__all__ = [
    "HOOK_ENTRIES",
    "MCP_FILE",
    "SERVER_ENTRY",
    "SERVER_NAME",
    "SETTINGS_FILE",
    "ConfigChange",
    "diff_lines",
    "global_hooks_change",
    "global_install_changes",
    "global_mcp_change",
    "hooks_change",
    "mcp_entry_change",
    "own_start",
    "write_change",
]

MCP_FILE = ".mcp.json"
SERVER_NAME = "ingatan"
SERVER_ENTRY: dict[str, Any] = {"command": "ingatan", "args": ["serve"]}
BY_HAND = "Add the server yourself: claude mcp add --scope project ingatan -- ingatan serve"


def _read(project_dir: Path) -> tuple[Path, str, dict[str, Any], dict[str, Any]]:
    """The file's path, its text, its content and its `mcpServers` object (added if absent)."""
    path = project_dir / MCP_FILE
    try:
        before = path.read_bytes().decode("utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}. {BY_HAND}") from exc
    data: dict[str, Any] = {}
    if before.strip():
        try:
            parsed = json.loads(before)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path} is not valid JSON ({exc}). {BY_HAND}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError(f"{path} does not hold a JSON object. {BY_HAND}")
        data = parsed  # pyright: ignore[reportUnknownVariableType]
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ConfigError(f"`mcpServers` in {path} is not a JSON object. {BY_HAND}")
    return path, before, data, servers  # pyright: ignore[reportUnknownVariableType]


def _start_of(entry: Any) -> str | None:
    """How an entry starts a server: its command line or its URL. None when it has neither."""
    if not isinstance(entry, dict):
        return None
    command, args, url = entry.get("command"), entry.get("args"), entry.get("url")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if isinstance(command, str) and command.strip():
        words = [str(arg) for arg in args] if isinstance(args, list) else []  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        return " ".join([command, *words])
    if isinstance(url, str) and url.strip():
        return url
    return None


_DEFAULT_START = _start_of(SERVER_ENTRY)


def own_start(project_dir: Path) -> str | None:
    """How the `ingatan` entry of `<project_dir>/.mcp.json` starts the server, when that is
    not `ingatan serve`: its command line, or its URL. None when there is no such entry.

    Raises `ConfigError` when the file cannot be read as JSON.
    """
    start = _start_of(_read(project_dir)[3].get(SERVER_NAME))
    return None if start == _DEFAULT_START else start


def mcp_entry_change(project_dir: Path) -> ConfigChange | None:
    """The change that makes `<project_dir>/.mcp.json` run `ingatan serve`.

    None when the file already has an `ingatan` entry that starts a server: the default
    one, or one of the user's own (see `own_start`), which is never rewritten. An entry
    that starts nothing (an `env` block alone, for example) is completed and keeps its
    other keys. Raises `ConfigError` when the file cannot be merged into.
    """
    path = project_dir / MCP_FILE

    def mutate(data: dict[str, Any]) -> bool:
        servers = data.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ConfigError(f"`mcpServers` in {path} is not a JSON object. {BY_HAND}")
        existing = servers.get(SERVER_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if _start_of(existing) is not None:
            return False
        entry: dict[str, Any] = (
            {**existing, **SERVER_ENTRY} if isinstance(existing, dict) else dict(SERVER_ENTRY)  # pyright: ignore[reportUnknownArgumentType]
        )
        servers[SERVER_NAME] = entry
        return True

    return merge_json_file(path, mutate, by_hand_hint=BY_HAND)


def global_mcp_change(home_dir: Path | None = None) -> ConfigChange | None:
    """Register `ingatan serve` globally in `~/.claude.json` under `mcpServers.ingatan`."""
    user_home = home_dir if home_dir is not None else Path.home()
    path = user_home / ".claude.json"
    cmd = resolve_ingatan_command()
    env = managed_env("claude-code")

    def mutate(data: dict[str, Any]) -> bool:
        servers = data.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ConfigError(f"`mcpServers` in {path} is not a JSON object. {BY_HAND}")
        existing = servers.get(SERVER_NAME)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if _start_of(existing) is not None:
            return False
        base = dict(existing) if isinstance(existing, dict) else {}  # pyright: ignore[reportUnknownArgumentType]
        servers[SERVER_NAME] = {
            **base,
            "type": "stdio",
            "command": cmd,
            "args": ["serve"],
            "env": env,
        }
        return True

    return merge_json_file(path, mutate, by_hand_hint=BY_HAND)


def global_hooks_change(home_dir: Path | None = None) -> ConfigChange | None:
    """Register Ingatan's Claude Code hooks in `~/.claude/settings.json`."""
    user_home = home_dir if home_dir is not None else Path.home()
    settings_path = user_home / SETTINGS_FILE
    cmd = resolve_ingatan_command()
    # Keep bare `ingatan` when resolved via fallback; use resolved path when available so
    # desktop/IDE runs without interactive shell PATH still reach the hook binary.
    entries: dict[str, dict[str, Any]] = json.loads(json.dumps(HOOK_ENTRIES))
    for entry in entries.values():
        for handler in entry.get("hooks", []):
            handler["command"] = cmd
            args = list(handler.get("args", []))
            if "--harness" not in args:
                args.extend(["--harness", "claude-code", "--agent", "claude-code"])
            handler["args"] = args

    migrated = False

    def mutate(data: dict[str, Any]) -> bool:
        nonlocal migrated
        hooks = data.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ConfigError(f"`hooks` in {settings_path} is not a JSON object. {_HOOKS_BY_HAND}")
        changed = False
        for event, entry in entries.items():
            current = hooks.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if current is None:
                hooks[event] = [entry]
                changed = True
            elif not isinstance(current, list):
                raise ConfigError(
                    f"`hooks.{event}` in {settings_path} is not a list. {_HOOKS_BY_HAND}"
                )
            elif not _has_ingatan_hook(current):
                current.append(entry)  # pyright: ignore[reportUnknownMemberType]
                changed = True
        stop_entries = hooks.get("Stop")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        for entry in stop_entries if isinstance(stop_entries, list) else []:  # pyright: ignore[reportUnknownVariableType]
            handlers = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            for handler in handlers if isinstance(handlers, list) else []:  # pyright: ignore[reportUnknownVariableType]
                if _runs_stop_hook(handler) and handler.get("async") is True:  # pyright: ignore[reportUnknownMemberType]
                    del handler["async"]  # pyright: ignore[reportUnknownMemberType]
                    migrated = True
        return changed or migrated

    raw_change = merge_json_file(settings_path, mutate, by_hand_hint=_HOOKS_BY_HAND)
    if raw_change is None:
        return None
    return ConfigChange(
        path=raw_change.path,
        before=raw_change.before,
        after=raw_change.after,
        note=_MIGRATION_NOTE if migrated else "",
    )


def global_install_changes(home_dir: Path | None = None) -> list[ConfigChange]:
    """Changes for global Claude Code setup (`~/.claude.json` + `~/.claude/settings.json`)."""
    changes: list[ConfigChange] = []
    for change in (global_mcp_change(home_dir), global_hooks_change(home_dir)):
        if change is not None:
            changes.append(change)
    return changes


# ---- hooks ------------------------------------------------------------------------------

SETTINGS_FILE = Path(".claude") / "settings.json"
# Receipts and failure recall concern shell commands only: no process is started for the
# other tools.
_SHELL_MATCHER = "Bash|PowerShell"


def _hook(event: str, timeout: int) -> dict[str, Any]:
    return {"type": "command", "command": "ingatan", "args": ["hook", event], "timeout": timeout}


# One entry per Claude Code event, as docs/setup-claude-code.md shows them.
HOOK_ENTRIES: dict[str, dict[str, Any]] = {
    "SessionStart": {
        "matcher": "startup|resume|clear|compact|fork",
        "hooks": [
            {
                "type": "command",
                "command": "ingatan",
                "args": ["hook", "session-start"],
                "timeout": 30,
            }
        ],
    },
    "UserPromptSubmit": {
        "hooks": [
            {
                "type": "command",
                "command": "ingatan",
                "args": ["hook", "user-prompt"],
                "timeout": 15,
            }
        ]
    },
    # Not `"async": true`: Claude Code kills a background hook when a headless run
    # (`claude -p`) ends, and the capture never finishes. Stop now holds up the end of a
    # turn until the hook returns, which `hooks.run` keeps short and always exit 0.
    "Stop": {
        "hooks": [
            {
                "type": "command",
                "command": "ingatan",
                "args": ["hook", "stop"],
                "timeout": 30,
            }
        ]
    },
    # `async`: a successful call never gets context back, so it need not wait for the hook.
    # (The receipt of the very last call of a headless run can be lost; see Stop above.)
    "PostToolUse": {
        "matcher": _SHELL_MATCHER,
        "hooks": [{**_hook("post-tool-use", 15), "async": True}],
    },
    # Failed calls arrive here; not async, so that recalled facts reach the agent at once.
    "PostToolUseFailure": {
        "matcher": _SHELL_MATCHER,
        "hooks": [_hook("post-tool-use-failure", 15)],
    },
    "PreCompact": {"hooks": [_hook("pre-compact", 30)]},
    "SubagentStart": {"hooks": [_hook("subagent-start", 15)]},
}
_MIGRATION_NOTE = (
    "The capture hook (Stop) is no longer run in the background: Claude Code cuts a "
    "background hook off when a headless run ends, so nothing was captured there."
)
_HOOKS_BY_HAND = "Add the hooks yourself as docs/setup-claude-code.md shows."


def _runs_ingatan_hook(handler: Any) -> bool:
    """Whether one hook handler already calls `ingatan hook ...`, in whatever spelling."""
    if not isinstance(handler, dict):
        return False
    command = handler.get("command")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    args = handler.get("args")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    words = [str(command or "")]
    if isinstance(args, list):
        words += [str(arg) for arg in args]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    line = " ".join(words)
    return "ingatan" in line and " hook " in f" {line} "


def _runs_stop_hook(handler: Any) -> bool:
    """Whether one hook handler runs `ingatan hook stop`, in whatever spelling."""
    if not _runs_ingatan_hook(handler):
        return False
    command = str(handler.get("command") or "")  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    raw_args = handler.get("args")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    args = [str(arg) for arg in raw_args] if isinstance(raw_args, list) else []  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    tokens = f"{command} {' '.join(args)}".split()
    if "hook" not in tokens:
        return False
    hook_idx = tokens.index("hook")
    return "stop" in tokens[hook_idx + 1 :]


def _has_ingatan_hook(entries: Any) -> bool:
    if not isinstance(entries, list):
        return False
    for entry in entries:  # pyright: ignore[reportUnknownVariableType]
        handlers = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(handlers, list) and any(_runs_ingatan_hook(h) for h in handlers):  # pyright: ignore[reportUnknownVariableType]
            return True
    return False


def _user_level_events(settings_path: Path) -> set[str]:
    """Events whose Ingatan hook is already in the user-level settings (for another file)."""
    user_file = Path.home() / SETTINGS_FILE
    try:
        if user_file.resolve() == settings_path.resolve() or not user_file.is_file():
            return set()
        parsed = json.loads(user_file.read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        return set()
    hooks = parsed.get("hooks") if isinstance(parsed, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not isinstance(hooks, dict):
        return set()
    return {
        event
        for event in HOOK_ENTRIES
        if _has_ingatan_hook(hooks.get(event))  # pyright: ignore[reportUnknownMemberType]
    }


def hooks_change(settings_path: Path) -> ConfigChange | None:
    """The change that adds Ingatan's hooks to the Claude Code settings file.

    An event that already has a hook calling `ingatan hook` is left as it is, and so is
    everything else in the file. None when nothing is missing. Raises `ConfigError` when
    the file cannot be merged into.
    """
    migrated = False

    def mutate(data: dict[str, Any]) -> bool:
        nonlocal migrated
        hooks = data.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ConfigError(f"`hooks` in {settings_path} is not a JSON object. {_HOOKS_BY_HAND}")
        changed = False
        # An event the user-level file already runs would fire twice here (the brief injected
        # twice, episodes offered twice), so it is left out of the project file.
        covered = _user_level_events(settings_path)
        if covered:
            print(
                f"ingatan: {Path.home() / SETTINGS_FILE} already runs the Ingatan hooks "
                f"({', '.join(e for e in HOOK_ENTRIES if e in covered)}) for every project; "
                f"adding them to {settings_path} would run them twice, so those were skipped.",
                file=sys.stderr,
            )
        for event, entry in HOOK_ENTRIES.items():
            if event in covered:
                continue
            current = hooks.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if current is None:
                hooks[event] = [json.loads(json.dumps(entry))]
                changed = True
            elif not isinstance(current, list):
                raise ConfigError(
                    f"`hooks.{event}` in {settings_path} is not a list. {_HOOKS_BY_HAND}"
                )
            elif not _has_ingatan_hook(current):
                current.append(json.loads(json.dumps(entry)))  # pyright: ignore[reportUnknownMemberType]
                changed = True
        # Migration: older installs wrote the Stop hook with `"async": true`. Only Ingatan's own
        # Stop handler loses that key; anyone else's hook keeps theirs.
        stop_entries = hooks.get("Stop")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        for entry in stop_entries if isinstance(stop_entries, list) else []:  # pyright: ignore[reportUnknownVariableType]
            handlers = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            for handler in handlers if isinstance(handlers, list) else []:  # pyright: ignore[reportUnknownVariableType]
                if _runs_stop_hook(handler) and handler.get("async") is True:  # pyright: ignore[reportUnknownMemberType]
                    del handler["async"]  # pyright: ignore[reportUnknownMemberType]
                    migrated = True
        return changed or migrated

    raw_change = merge_json_file(settings_path, mutate, by_hand_hint=_HOOKS_BY_HAND)
    if raw_change is None:
        return None
    return ConfigChange(
        path=raw_change.path,
        before=raw_change.before,
        after=raw_change.after,
        note=_MIGRATION_NOTE if migrated else "",
    )
