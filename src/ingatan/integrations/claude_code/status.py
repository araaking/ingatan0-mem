"""Read-only capture health inspection for `ingatan hooks status` and `ingatan doctor` (F4)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ingatan.integrations._rescue import CLAIMED_GRACE_SECONDS, CLAIMED_SUFFIX
from ingatan.integrations._shared import launcher_problem
from ingatan.integrations.claude_code.install import (
    SETTINGS_FILE,
    _has_ingatan_hook,  # pyright: ignore[reportPrivateUsage]
    _runs_ingatan_hook,  # pyright: ignore[reportPrivateUsage]
    _runs_stop_hook,  # pyright: ignore[reportPrivateUsage]
    has_old_matcher,
    hook_entries,
    user_settings_path,
)
from ingatan.scope import Scope, db_path, resolve_hook_opt_in

__all__ = [
    "CaptureHealth",
    "HookInstallState",
    "inspect_capture_health",
    "one_line_summary",
    "render_status",
]

ERROR_LOG_NAME = "capture-errors.log"
PENDING_DIR = "pending"
RECENT_ERROR_LINES = 5
# Pending prompt files older than this (or piling up with no episodes) point to a Stop hook issue.
STALE_PENDING_SECONDS = 300.0
PILING_PENDING_COUNT = 3


@dataclass(frozen=True)
class HookInstallState:
    path: Path
    exists: bool
    installed_events: tuple[str, ...] = ()
    missing_events: tuple[str, ...] = ()
    has_async_stop: bool = False
    parse_error: str | None = None
    needs_path: bool = False
    # An Ingatan hook still has the matcher of an earlier version.
    old_matcher: bool = False
    # What is wrong with the program an Ingatan hook starts.
    broken: str | None = None

    @property
    def all_installed(self) -> bool:
        return bool(self.installed_events) and not self.missing_events


@dataclass(frozen=True)
class CaptureHealth:
    last_episode_at: str | None = None
    pending_episodes: int = 0
    pending_prompt_files: int = 0
    oldest_pending_age_seconds: float | None = None
    recent_errors: tuple[str, ...] = ()
    last_error_at: str | None = None
    project_hooks: HookInstallState | None = None
    user_hooks: HookInstallState | None = None
    ingatan_on_path: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _uses_existing_abs_command(handler: Any) -> bool:
    if not isinstance(handler, dict):
        return False
    cmd = str(handler.get("command") or "").strip()  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    if not cmd:
        return False
    target = Path(cmd)
    return target.is_absolute() and target.is_file()


def _inspect_settings(path: Path) -> HookInstallState:
    if not path.is_file():
        return HookInstallState(path=path, exists=False, missing_events=tuple(hook_entries()))
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return HookInstallState(
            path=path, exists=True, missing_events=tuple(hook_entries()), parse_error=str(exc)
        )
    if not isinstance(raw, dict):
        return HookInstallState(
            path=path,
            exists=True,
            missing_events=tuple(hook_entries()),
            parse_error="not a JSON object",
        )
    hooks_obj: Any = raw.get("hooks")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not isinstance(hooks_obj, dict):
        return HookInstallState(path=path, exists=True, missing_events=tuple(hook_entries()))
    installed: list[str] = []
    missing: list[str] = []
    has_async_stop = False
    needs_path = False
    broken: str | None = None
    for event in hook_entries():
        entries: Any = hooks_obj.get(event)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if _has_ingatan_hook(entries):
            installed.append(event)
        else:
            missing.append(event)
        if isinstance(entries, list):
            for entry in entries:  # pyright: ignore[reportUnknownVariableType]
                handlers: Any = entry.get("hooks") if isinstance(entry, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                for handler in handlers if isinstance(handlers, list) else []:  # pyright: ignore[reportUnknownVariableType]
                    if _runs_ingatan_hook(handler) and not _uses_existing_abs_command(handler):
                        broken = broken or launcher_problem(
                            str(handler.get("command") or ""),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                            is_line=not isinstance(handler.get("args"), list),  # pyright: ignore[reportUnknownMemberType]
                        )
                        needs_path = True
                    if (
                        event == "Stop"
                        and _runs_stop_hook(handler)
                        and handler.get("async") is True  # pyright: ignore[reportUnknownMemberType]
                    ):
                        has_async_stop = True
    return HookInstallState(
        path=path,
        exists=True,
        installed_events=tuple(installed),
        missing_events=tuple(missing),
        has_async_stop=has_async_stop,
        needs_path=needs_path,
        old_matcher=has_old_matcher(hooks_obj),  # pyright: ignore[reportUnknownArgumentType]
        broken=broken,
    )


def _inspect_episodes(scope: Scope | None, home: Path) -> tuple[str | None, int, str | None]:
    """`(newest turn, how many wait for digest, why the memory file could not be read)`."""
    if scope is None:
        return None, 0, None
    path = db_path(home, scope.business)
    if not path.is_file():
        return None, 0, None
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return None, 0, str(exc)
    try:
        # A tool receipt is not a captured turn: it must not hide a Stop hook that fails.
        columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(episodes)")}
        if not columns:  # a file that was never migrated holds no turn
            return None, 0, None
        turn = "actor_role NOT IN ('tool', 'tool_error')" if "actor_role" in columns else "1"
        row = conn.execute(
            f"SELECT max(CASE WHEN {turn} THEN created_at END), "
            f"sum(CASE WHEN status = 'pending' AND {turn} THEN 1 ELSE 0 END) "
            "FROM episodes WHERE agent = ?",
            (scope.agent,),
        ).fetchone()
        return (str(row[0]) if row[0] is not None else None), int(row[1] or 0), None
    except sqlite3.Error as exc:
        return None, 0, str(exc)
    finally:
        conn.close()


def _inspect_pending(home: Path) -> tuple[int, float | None]:
    folder = home / PENDING_DIR
    if not folder.is_dir():
        return 0, None
    now = time.time()
    count = 0
    oldest: float | None = None
    for path in [*folder.glob("*.json"), *folder.glob(f"*{CLAIMED_SUFFIX}")]:
        try:
            age = max(0.0, now - path.stat().st_mtime)
        except OSError:
            continue
        if path.name.endswith(CLAIMED_SUFFIX) and age < CLAIMED_GRACE_SECONDS:
            continue  # a Stop is at work on it
        count += 1
        if oldest is None or age > oldest:
            oldest = age
    return count, oldest


def _inspect_errors(home: Path) -> tuple[tuple[str, ...], str | None]:
    path = home / ERROR_LOG_NAME
    if not path.is_file():
        return (), None
    try:
        lines = [
            line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line
        ]
    except OSError:
        return (), None
    if not lines:
        return (), None
    tail = tuple(lines[-RECENT_ERROR_LINES:])
    last_ts = tail[-1].split("\t", 1)[0] if "\t" in tail[-1] else None
    return tail, last_ts


def _format_age(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"


def inspect_capture_health(
    scope: Scope | None,
    home: Path,
    *,
    project_dir: Path | None = None,
    user_home: Path | None = None,
) -> CaptureHealth:
    """Read-only report of Claude Code capture hooks, pending prompts, episodes, and errors."""
    last_ep, pending_eps, unreadable = _inspect_episodes(scope, home)
    pending_files, oldest_age = _inspect_pending(home)
    recent_errors, last_error_at = _inspect_errors(home)
    proj_state = _inspect_settings((project_dir or Path.cwd()) / SETTINGS_FILE)
    user_state = _inspect_settings(user_settings_path(user_home))
    on_path = shutil.which("ingatan") is not None

    warnings: list[str] = []
    if unreadable and scope is not None:
        warnings.append(
            f"{db_path(home, scope.business)} cannot be read ({unreadable}), so nothing is known "
            "about captured turns. Run `ingatan doctor`."
        )
    if proj_state.has_async_stop:
        warnings.append(
            f'{proj_state.path} still has `"async": true` on the Stop hook '
            "(headless runs kill async hooks before capture finishes). "
            "Fix with `ingatan hooks install`."
        )
    if user_state.has_async_stop:
        warnings.append(
            f'{user_state.path} still has `"async": true` on the Stop hook '
            "(headless runs kill async hooks before capture finishes). "
            "Fix with `ingatan hooks install --user`."
        )
    if proj_state.path.resolve() != user_state.path.resolve():
        both = [e for e in proj_state.installed_events if e in user_state.installed_events]
        if both:
            warnings.append(
                f"Ingatan hooks ({', '.join(both)}) are in both {user_state.path} and "
                f"{proj_state.path}, so they run twice. Remove them from one of the two files."
            )
    if resolve_hook_opt_in("usage_reminder"):
        for state, flag in ((proj_state, ""), (user_state, " --user")):
            if state.old_matcher:
                warnings.append(
                    f"{state.path} does not show Ingatan's own tool calls to the hook, so the "
                    f"usage reminder cannot see them. Run `ingatan hooks install{flag}`."
                )
    for state, fix in (
        (proj_state, "Correct or remove it, then run `ingatan hooks install`."),
        (user_state, "Run `ingatan hooks install --user`."),
    ):
        if state.broken:
            warnings.append(
                f"An Ingatan hook in {state.path} {state.broken}, so nothing is captured. {fix}"
            )
    installed = {*proj_state.installed_events, *user_state.installed_events}
    missing = [e for e in hook_entries() if e not in installed]
    if installed and missing:
        flag = " --user" if user_state.installed_events else ""
        warnings.append(
            f"No Ingatan hook for {', '.join(missing)}. Add it with `ingatan hooks install{flag}`."
        )
    if pending_files >= PILING_PENDING_COUNT or (
        pending_files > 0 and oldest_age is not None and oldest_age >= STALE_PENDING_SECONDS
    ):
        age_note = f" (oldest {_format_age(oldest_age)})" if oldest_age is not None else ""
        ep_note = " with no captured episodes" if last_ep is None else ""
        warnings.append(
            f"{pending_files} pending prompt file(s) waiting in {home / PENDING_DIR}{age_note}"
            f"{ep_note}: Stop hook may not be running or finishing. "
            "Run `ingatan hooks install` and inspect `capture-errors.log`. A later session start "
            "or stop saves them as episodes; one left by an older version that cannot be "
            "attributed is removed after 7 days."
        )
    if (proj_state.needs_path or user_state.needs_path) and not on_path:
        warnings.append(
            "`ingatan` was not found on PATH; Claude Code hooks cannot invoke it until it is."
        )
    if recent_errors:
        when = f" (last at {last_error_at})" if last_error_at else ""
        warnings.append(
            f"capture-errors.log has recent error(s){when}. Inspect `{home / ERROR_LOG_NAME}`."
        )

    return CaptureHealth(
        last_episode_at=last_ep,
        pending_episodes=pending_eps,
        pending_prompt_files=pending_files,
        oldest_pending_age_seconds=oldest_age,
        recent_errors=recent_errors,
        last_error_at=last_error_at,
        project_hooks=proj_state,
        user_hooks=user_state,
        ingatan_on_path=on_path,
        warnings=tuple(warnings),
    )


def _describe_hooks(label: str, state: HookInstallState | None) -> str:
    if state is None or not state.exists:
        return f"{label} hooks: not installed ({state.path if state else SETTINGS_FILE})"
    if state.parse_error:
        return f"{label} hooks: unreadable ({state.path}: {state.parse_error})"
    if not state.installed_events:
        return f"{label} hooks: not installed ({state.path})"
    async_tag = " [WARNING: Stop has async=true]" if state.has_async_stop else ""
    missing_tag = f" (missing: {', '.join(state.missing_events)})" if state.missing_events else ""
    return (
        f"{label} hooks: {', '.join(state.installed_events)} ({state.path}){missing_tag}{async_tag}"
    )


def render_status(health: CaptureHealth) -> str:
    """Multi-line report for `ingatan hooks status`."""
    lines = [
        f"Last captured episode: {health.last_episode_at or 'none'}",
        f"Episodes waiting for digest: {health.pending_episodes}",
    ]
    if health.pending_prompt_files:
        age = (
            f", oldest {_format_age(health.oldest_pending_age_seconds)}"
            if health.oldest_pending_age_seconds is not None
            else ""
        )
        lines.append(f"Pending prompt files: {health.pending_prompt_files}{age}")
    else:
        lines.append("Pending prompt files: 0")
    lines.append(f"ingatan on PATH: {'yes' if health.ingatan_on_path else 'no'}")
    lines.append(_describe_hooks("Project", health.project_hooks))
    lines.append(_describe_hooks("User", health.user_hooks))
    if health.recent_errors:
        lines.append(f"Last capture error: {health.last_error_at or 'unknown'}")
        for entry in health.recent_errors:
            lines.append(f"  {entry}")
    else:
        lines.append("Capture errors: none")
    if health.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in health.warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines)


def one_line_summary(health: CaptureHealth) -> tuple[str, str, list[str]]:
    """`(status, detail, notes)` for the `capture` check in `ingatan doctor`."""
    has_async = bool(
        (health.project_hooks and health.project_hooks.has_async_stop)
        or (health.user_hooks and health.user_hooks.has_async_stop)
    )
    piling = health.pending_prompt_files >= PILING_PENDING_COUNT or (
        health.pending_prompt_files > 0
        and health.oldest_pending_age_seconds is not None
        and health.oldest_pending_age_seconds >= STALE_PENDING_SECONDS
    )
    hooks_installed = bool(
        (health.project_hooks and health.project_hooks.installed_events)
        or (health.user_hooks and health.user_hooks.installed_events)
    )
    parts = [
        f"last episode {health.last_episode_at or 'none'}",
        f"{health.pending_episodes} waiting for digest",
        f"{health.pending_prompt_files} pending prompt(s)",
    ]
    if hooks_installed:
        parts.append("hooks installed")
    detail = ", ".join(parts)
    notes = list(health.warnings)
    broken = any(
        state is not None and state.broken for state in (health.project_hooks, health.user_hooks)
    )
    if broken or has_async or (piling and health.last_episode_at is None):
        return "FAIL", detail, notes
    return "pass", detail, notes
