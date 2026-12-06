"""Claude Code hook entry points (`ingatan hook <event>`), T-19.

Events:

- `session-start`: print the brief as SessionStart `additionalContext` (FR-47). With the
  digest offer (FR-49) except when the session continues (`source` is `compact` or `resume`).
- `user-prompt`: keep the (redacted) prompt in `<home>/pending/<session_id>.json`.
- `stop`: pair the stored prompt with the final reply and call `episodes.capture` (FR-44).
  Only those two texts are ever stored: no tool input or output, no file contents.

Rules (NFR-14): `run` always returns 0 (never 2, which would block), never prints a
traceback, prints nothing but the intended output, and logs failures to
`<home>/capture-errors.log`. A hook with no resolvable scope does nothing.

`stop` is installed without `async` (a background hook is killed when a headless run ends), so
it holds up the end of every turn: keep it short and silent on stdout.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ingatan import episodes, timeutil
from ingatan.errors import ConfigError
from ingatan.redact import redact
from ingatan.scope import Scope, data_home, find_config, open_context, resolve_scope

__all__ = ["EVENTS", "run"]

ERROR_LOG_NAME = "capture-errors.log"
PENDING_DIR = "pending"
PENDING_MAX_AGE_SECONDS = 7 * 24 * 3600
# Stop renames the stored prompt to `<session>.<random>.claimed` before reading it, so a prompt
# that arrives meanwhile has its own file. A claimed file lives for one capture: anything this
# old was left by a Stop that died.
CLAIMED_SUFFIX = ".claimed"
# A per-prompt file this much older than the one a Stop claims belongs to a turn whose Stop
# will not come (it was interrupted); one younger may only have a slow Stop.
ORPHAN_GRACE_SECONDS = 600
CLAIMED_MAX_AGE_SECONDS = 3600
# Sources on which the session continues: inject the brief but do not offer episodes again.
NO_OFFER_SOURCES = frozenset({"compact", "resume"})
# Transcript fallback: read the file from the end in growing chunks up to this size.
_TAIL_START = 256 * 1024
_TAIL_MAX = 64 * 1024 * 1024
# A prompt is cut to what is kept plus this margin before it is redacted, then to what is
# kept: redaction never reads a huge paste, and a secret that straddles the cut is still
# long enough to be recognised.
_REDACT_MARGIN = 512
# Longest prompt id kept in a pending file name (a UUID is 36).
_PROMPT_ID_MAX = 64


# --------------------------------------------------------------------------- plumbing


def _read_payload() -> dict[str, Any]:
    """Hook JSON from stdin. Bytes, decoded as UTF-8 (Windows console code pages are not
    trusted). Anything that is not a JSON object gives an empty payload."""
    stream = sys.stdin
    raw: bytes
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        raw = buffer.read()
    else:
        text = stream.read()
        raw = text.encode("utf-8", errors="replace") if isinstance(text, str) else bytes(text)
    data = json.loads(raw.decode("utf-8", errors="replace").lstrip("﻿"))
    return data if isinstance(data, dict) else {}  # pyright: ignore[reportUnknownVariableType]


def _log_failure(home: Path | None, exc: BaseException, where: str) -> None:
    try:
        folder = home if home is not None else data_home()
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            folder.chmod(0o700)
        message = redact(f"hook {where}: {type(exc).__name__}: {exc}")
        message = message.replace("\r", " ").replace("\n", " ")
        with (folder / ERROR_LOG_NAME).open("a", encoding="utf-8") as handle:
            handle.write(f"{timeutil.iso(timeutil.now())}\t{message}\n")
        with contextlib.suppress(OSError):
            (folder / ERROR_LOG_NAME).chmod(0o600)
    except Exception:  # a hook must never fail loudly
        pass


def _scope(payload: Mapping[str, Any]) -> Scope | None:
    """Scope from the hook's `cwd` (nearest `.ingatan.toml`) with env overrides, or None."""
    cwd = payload.get("cwd")
    start = Path(cwd) if isinstance(cwd, str) and cwd.strip() else None
    try:
        # A hook's stderr reaches nobody: the first-use report is left to the server and CLI.
        return resolve_scope(start, os.environ, report_project_choice=False)
    except ConfigError as exc:
        # No configuration at all is the normal state of a project that does not use
        # Ingatan: stay silent. A configuration that exists but is broken is logged.
        configured = (
            find_config(start) is not None
            or bool(os.environ.get("INGATAN_BUSINESS"))
            or bool(os.environ.get("INGATAN_AGENT"))
        )
        if configured:
            _log_failure(None, exc, "scope")
        return None


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _safe_name(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", session_id)[:128]


def _pending_path(scope: Scope, session_id: str, prompt_id: str = "") -> Path:
    """`pending/<session>.json`, or `pending/<session>.<prompt_id>.json` when the hook
    payload names the prompt. The installer no longer runs Stop in the background, but an
    older install still does, and prompts can be queued: the next prompt can be stored
    before the Stop of this one has run, and a file of its own is not overwritten by it."""
    name = _safe_name(session_id)
    if prompt_id:
        name = f"{name}.{_safe_name(prompt_id)[:_PROMPT_ID_MAX]}"
    return scope.home / PENDING_DIR / f"{name}.json"


# --------------------------------------------------------------------------- handlers


def _session_start(payload: dict[str, Any], scope: Scope) -> str | None:
    from ingatan import brief  # lazy: the brief module is not needed by capture events

    offer = _text(payload.get("source")) not in NO_OFFER_SOURCES
    ctx = open_context(scope)
    try:
        text = brief.build(ctx, offer_episodes=offer)
        try:
            episodes.purge(ctx)  # retention (OQ-13); never worth failing the injection for
        except Exception as exc:
            _log_failure(scope.home, exc, "purge")
    finally:
        ctx.close()
    if not text or not text.strip():
        return None
    # ASCII-escaped JSON stays valid whatever encoding the console or pipe uses.
    return json.dumps(
        {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}}
    )


def _user_prompt(payload: dict[str, Any], scope: Scope) -> str | None:
    session_id = _text(payload.get("session_id")).strip()
    prompt = _text(payload.get("prompt"))
    if not session_id or not prompt.strip():
        return None
    path = _pending_path(scope, session_id, _text(payload.get("prompt_id")).strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        scope.home.chmod(0o700)
        path.parent.chmod(0o700)
    _prune_pending(path.parent)
    stored = redact(prompt[: episodes.TRUNCATE_AT + _REDACT_MARGIN])[: episodes.TRUNCATE_AT]
    body = json.dumps({"prompt": stored, "ts": timeutil.iso(timeutil.now())}, ensure_ascii=False)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
        with contextlib.suppress(OSError):
            os.chmod(temp_name, 0o600)
        os.replace(temp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    return None


def _prune_pending(folder: Path) -> None:
    """Drop pending files nobody came back for (an interrupted turn never reaches Stop)."""
    now = time.time()
    for pattern, max_age in (
        ("*.json", PENDING_MAX_AGE_SECONDS),
        (f"*{CLAIMED_SUFFIX}", CLAIMED_MAX_AGE_SECONDS),
    ):
        for old in folder.glob(pattern):
            with contextlib.suppress(OSError):
                if old.stat().st_mtime < now - max_age:
                    old.unlink()


def _drop_older_prompts(own: Path, claimed: Path) -> None:
    """Remove this session's per-prompt files older than the one just claimed.

    A turn that was interrupted never reaches Stop, and its file is no longer overwritten by
    the next prompt, so it would stay for PENDING_MAX_AGE_SECONDS. A newer file is the next
    prompt, waiting for its own Stop: it is never touched. An older file is also kept for
    ORPHAN_GRACE_SECONDS: a Stop that runs async (an older install) can finish out of order
    (a slow start of Stop 1 while a quick turn 2 has already stopped), so an older file may
    still have its Stop on the way. `_prune_pending` removes whatever is never claimed.
    """
    session = own.name.split(".", 1)[0]
    try:
        claimed_at = claimed.stat().st_mtime
    except OSError:
        return
    for other in own.parent.glob(f"{session}.*.json"):
        with contextlib.suppress(OSError):
            if other != own and other.stat().st_mtime < claimed_at - ORPHAN_GRACE_SECONDS:
                other.unlink()


def _stop(payload: dict[str, Any], scope: Scope) -> str | None:
    if payload.get("stop_hook_active") is True:
        return None
    session_id = _text(payload.get("session_id")).strip()
    if not session_id:
        return None
    # The prompt's own file when the payload names it; else, or when no such file exists
    # (the two events need not carry the same id), the one file of the session.
    prompt_id = _text(payload.get("prompt_id")).strip()
    paths = [_pending_path(scope, session_id)]
    if prompt_id:
        paths.insert(0, _pending_path(scope, session_id, prompt_id))
    # Claim the file with an atomic rename. An older install runs Stop async and prompts can
    # be queued, so the next prompt can arrive while this one is still capturing: it then
    # writes a file this Stop neither reads nor deletes, and a prompt Stop already claimed
    # cannot be overwritten.
    claimed: Path | None = None
    for path in paths:
        candidate = path.with_name(f"{path.stem}.{uuid.uuid4().hex}{CLAIMED_SUFFIX}")
        try:
            os.replace(path, candidate)
        except FileNotFoundError:
            continue
        claimed = candidate
        if prompt_id and path == paths[0]:
            _drop_older_prompts(path, claimed)
        break
    if claimed is None:
        return None
    try:
        with contextlib.suppress(OSError):
            os.utime(claimed)  # the file kept the prompt's age: restart it for the prune
        pending = json.loads(claimed.read_text(encoding="utf-8"))
        user_text = _text(pending.get("prompt")) if isinstance(pending, dict) else ""  # pyright: ignore[reportUnknownMemberType]
        if not user_text.strip():
            return None
        reply = _text(payload.get("last_assistant_message"))
        if not reply.strip():
            reply = _last_assistant_text(_text(payload.get("transcript_path")))
        # `capture` redacts and truncates, logs its own failures and never raises.
        episodes.capture(scope, user_text, reply, session=session_id)
    finally:
        with contextlib.suppress(OSError):
            claimed.unlink()
    return None


def _content_text(content: Any) -> str:
    """Only `text` blocks. `thinking`, `tool_use` and `tool_result` are never read."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:  # pyright: ignore[reportUnknownVariableType]
        if (
            isinstance(block, dict)
            and block.get("type") == "text"  # pyright: ignore[reportUnknownMemberType]
            and isinstance(block.get("text"), str)  # pyright: ignore[reportUnknownMemberType]
        ):
            parts.append(block["text"].strip())  # pyright: ignore[reportUnknownMemberType]
    return "\n".join(p for p in parts if p)


def _last_assistant_text(transcript_path: str) -> str:
    """Fallback when Stop carries no `last_assistant_message`: scan the transcript backward.

    Takes the last non-sidechain `assistant` line that has text blocks, looking back no
    further than the user's prompt of this turn: a turn that ended without text has an empty
    reply, not the previous turn's. Transcripts can be huge, so the file is read from the end
    in growing chunks.
    """
    if not transcript_path:
        return ""
    try:
        with open(transcript_path, "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            chunk = _TAIL_START
            while True:
                start = max(0, size - chunk)
                handle.seek(start)
                data = handle.read(size - start)
                lines = data.split(b"\n")
                if start > 0:
                    lines = lines[1:]  # the first line may be cut in half
                found, reached_prompt = _scan_lines(lines)
                if found or reached_prompt or start == 0 or chunk >= _TAIL_MAX:
                    return found
                chunk *= 4
    except OSError:
        return ""


def _scan_lines(lines: list[bytes]) -> tuple[str, bool]:
    """The last reply text in `lines`, and whether the scan reached the turn's own prompt."""
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            entry = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("isSidechain"):  # pyright: ignore[reportUnknownMemberType]
            continue
        kind = entry.get("type")  # pyright: ignore[reportUnknownMemberType]
        if kind not in ("assistant", "user"):
            continue
        message = entry.get("message")  # pyright: ignore[reportUnknownMemberType]
        if not isinstance(message, dict):
            continue
        text = _content_text(message.get("content"))  # pyright: ignore[reportUnknownMemberType]
        if kind == "user":
            # A user line with text is a prompt; one with only `tool_result` blocks is a
            # tool answer inside the same turn.
            if text:
                return "", True
            continue
        if text:
            return text, False
    return "", False


_Handler = Callable[[dict[str, Any], Scope], "str | None"]
EVENTS: dict[str, _Handler] = {
    "session-start": _session_start,
    "user-prompt": _user_prompt,
    "stop": _stop,
}
# The names Claude Code itself gives these events (`hook_event_name` in the payload).
EVENT_ALIASES: dict[str, str] = {
    "sessionstart": "session-start",
    "userpromptsubmit": "user-prompt",
    "user-prompt-submit": "user-prompt",
}


# --------------------------------------------------------------------------- entry point


def run(event: str) -> int:
    """Run one hook event. Always returns 0 and prints only the intended output."""
    output: str | None = None
    home: Path | None = None
    try:
        name = event.strip().lower()
        handler = EVENTS.get(EVENT_ALIASES.get(name, name))
        if handler is None:
            # Exit 0 all the same (a hook must not break the session), but leave a trace:
            # a misspelt event in settings.json would otherwise capture nothing, unseen.
            _log_failure(
                data_home(),
                ValueError(f"unknown hook event {event!r}; use one of {', '.join(EVENTS)}"),
                "hook",
            )
            return 0
        payload = _read_payload()
        scope = _scope(payload)
        if scope is None:
            return 0
        home = scope.home
        # Anything a library prints by accident must not reach Claude Code's stdout.
        with contextlib.redirect_stdout(io.StringIO()):
            output = handler(payload, scope)
    except Exception as exc:
        _log_failure(home, exc, event)
        output = None
    if output:
        try:
            with contextlib.suppress(Exception):
                sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
            sys.stdout.write(output)
            sys.stdout.flush()
        except Exception as exc:
            _log_failure(home, exc, event)
    return 0
