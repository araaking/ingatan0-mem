"""Answer the hook calls that have nothing to do before Ingatan itself is loaded.

Two events come far more often than there is something to record: Antigravity's
`PreInvocation` runs before every call of the model, though only the first of a turn carries a
new prompt, and `PostToolUse` runs after every shell command, though only checks and failures
are kept. Loading the hooks module takes most of the time such a call costs. So this module
imports nothing of Ingatan, and when in any doubt it leaves the call to `hooks.run`.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from typing import Any

__all__ = ["CHECK_WORDS", "SHELL_TOOLS", "answer", "codex_exit_code"]

# The same as `episodes.VERIFICATION_KEYWORDS` and `hooks._SHELL_TOOLS` (a test compares them).
CHECK_WORDS = (
    *("test", "lint", "build", "check", "pytest", "ruff", "pyright", "mypy", "cargo", "npm"),
    *("vitest", "jest"),
)
SHELL_TOOLS = ("bash", "shell", "run_command", "powershell")
_PRE_INVOCATION = ("pre-invocation", "preinvocation")
_POST_TOOL = ("post-tool-use", "posttooluse")
_ANTIGRAVITY_NO_STEP = json.dumps({"injectSteps": [], "terminationBehavior": ""})
_OUTCOME_KEYS = (
    *("error", "result", "tool_response", "toolResponse", "exit_code", "exitCode"),
    *("is_error", "isError", "interrupted", "is_interrupt", "isInterrupt"),
)
# The payload is there at once. Whoever keeps us waiting is left to `hooks.run`, which has the
# deadline and the log for it.
_WAIT_SECONDS = 0.25
_SESSION_TAIL_BYTES = 2 * 1024 * 1024


def answer(event: str, harness: str) -> str | None:
    """What to print for a call with nothing to do (may be ""); None when it needs the hooks.

    Then what was read from stdin is put back.
    """
    name, client = event.strip().lower(), harness.strip().casefold()
    if name in _PRE_INVOCATION:
        if client != "antigravity":
            return None
    elif name not in _POST_TOOL:
        return None
    raw = _read_stdin()
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
        if name in _PRE_INVOCATION:
            number = payload.get("invocationNum")
            later = isinstance(number, int) and not isinstance(number, bool) and number > 0
            return _ANTIGRAVITY_NO_STEP if later else None
        if _unremarkable(payload, client):
            return "{}" if client == "antigravity" else ""
    except (ValueError, TypeError, AttributeError, RecursionError):
        pass
    return None


class _Replay(io.RawIOBase):
    """What was read from stdin, then the rest of it."""

    def __init__(self, start: bytes, stream: Any) -> None:
        self._start = start
        self._stream = stream  # kept: when it goes, so does the descriptor

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        size = len(buffer)
        data = self._start[:size]
        self._start = self._start[size:]
        if not data:
            data = os.read(self._stream.fileno(), size)
        buffer[: len(data)] = data
        return len(data)


def _read_stdin() -> bytes | None:
    """All of stdin, put back for the next reader; None when it does not end soon."""
    if os.name == "nt":  # no `select` on a pipe
        return None
    try:
        import select

        stream = sys.stdin
        fd = stream.fileno()
    except (OSError, ValueError, AttributeError):
        return None
    parts: list[bytes] = []
    ended = False
    give_up = time.monotonic() + _WAIT_SECONDS
    try:
        while (left := give_up - time.monotonic()) > 0 and select.select([fd], [], [], left)[0]:
            part = os.read(fd, 1 << 16)
            if not part:
                ended = True
                break
            parts.append(part)
    except (OSError, ValueError):
        return None
    raw = b"".join(parts)
    sys.stdin = io.TextIOWrapper(io.BufferedReader(_Replay(raw, stream)), encoding="utf-8")
    return raw if ended else None


def _unremarkable(payload: dict[str, Any], client: str) -> bool:
    """A shell command that surely succeeded, checks nothing, and follows no failure."""
    call = payload.get("toolCall") if client == "antigravity" else None
    tool = call.get("name") if isinstance(call, dict) else payload.get("tool_name")
    given = call.get("args") if isinstance(call, dict) else payload.get("tool_input")
    command = given.get("command", given.get("CommandLine")) if isinstance(given, dict) else None
    session = payload.get("conversationId" if client == "antigravity" else "session_id")
    if not (isinstance(command, str) and isinstance(tool, str) and isinstance(session, str)):
        return False
    lowered = command.casefold()
    if tool.strip().casefold() not in SHELL_TOOLS or "ingatan" in lowered:
        return False
    if any(word in lowered for word in CHECK_WORDS) or not _succeeded(payload, client):
        return False
    home = (os.environ.get("INGATAN_HOME") or "").strip() or os.path.join("~", ".ingatan")
    name = re.sub(r"[^A-Za-z0-9_-]", "_", session.strip())[:128]
    failures = os.path.join(os.path.expanduser(home), "pending", f"{name}.failures")
    return not os.path.exists(failures)


def _succeeded(payload: dict[str, Any], client: str) -> bool:
    said = {key: payload[key] for key in _OUTCOME_KEYS if payload.get(key) not in (None, "")}
    if client == "antigravity":
        return not said  # it names an error only when there was one
    response = said.pop("tool_response", None)
    if said:
        return False
    if client == "codex":
        path, call = payload.get("transcript_path"), payload.get("tool_use_id")
        return (
            isinstance(response, str)
            and isinstance(path, str)
            and isinstance(call, str)
            and codex_exit_code(path, call) == 0
        )
    if not isinstance(response, dict) or response.get("success") is False:
        return False
    return not any(response.get(key) for key in _OUTCOME_KEYS)


def codex_exit_code(transcript_path: str, tool_use_id: str) -> int | None:
    """How a Codex command ended, or None when that cannot be told.

    Codex hands PostToolUse the output of a command as plain text, without its exit code
    (0.179). By then its session file has a `CommandExecution` item for the call, with the
    code; a command that still runs has none.
    """
    if not transcript_path or not tool_use_id:
        return None
    try:
        with open(transcript_path, "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _SESSION_TAIL_BYTES))
            data = handle.read(_SESSION_TAIL_BYTES)
    except (OSError, ValueError):
        return None
    wanted = tool_use_id.encode("utf-8", errors="replace")
    for line in reversed(data.split(b"\n")):
        if b'"CommandExecution"' not in line or wanted not in line:
            continue
        try:
            item = json.loads(line)["payload"]["item"]
            code = item["exit_code"] if item["id"] == tool_use_id else None
        except (ValueError, LookupError, TypeError):
            continue
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None
