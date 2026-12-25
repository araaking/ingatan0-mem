"""Cross-harness hook payload normalization, output formatting, and transcript cursor reads."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan import timeutil
from ingatan.integrations._quick import codex_exit_code
from ingatan.redact.tags import strip_blocks, strip_private
from ingatan.scope import Scope

__all__ = [
    "HOOK_HARNESSES",
    "NormalizedHookPayload",
    "codex_exit_code",
    "format_hook_output",
    "normalize_hook_payload",
    "read_transcript_assistant_delta",
]

HOOK_HARNESSES = ("claude-code", "codex", "antigravity")
_CURSOR_DIR = "cursors"
_MAX_CURSOR_READ_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class NormalizedHookPayload:
    harness: str
    session_id: str
    cwd: str
    prompt_id: str
    prompt: str
    source: str
    transcript_path: str
    last_assistant_message: str
    stop_hook_active: bool
    invocation_num: int | None
    termination_reason: str
    continuation_active: bool
    tool_name: str = ""
    tool_command: str = ""
    tool_exit_code: int | None = None
    tool_error: str = ""
    # The whole error or output of a failed call (`tool_error` is only its start).
    tool_failure_text: str = ""
    is_interrupt: bool = False
    agent_type: str = ""
    tool_use_id: str = ""


# Claude Code's `PostToolUseFailure.error` opens with `Exit code N`; Antigravity's `result`
# with `Command exited with code N`.
_EXIT_LINE = re.compile(r"\A\s*(?:command )?(?:exit(?:ed with)? code):? (-?\d+)\.?", re.IGNORECASE)


def _exit_line(text: str) -> int | None:
    match = _EXIT_LINE.match(text)
    return int(match.group(1)) if match else None


def _first_str(payload: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _first_cwd(payload: Mapping[str, Any]) -> str:
    direct = _first_str(payload, ("cwd", "working_directory", "workingDirectory"))
    if direct:
        return direct
    for key in ("workspacePaths", "workspace_paths", "workspace_roots"):
        items = payload.get(key)
        if isinstance(items, list) and items and isinstance(items[0], str) and items[0].strip():  # pyright: ignore[reportUnknownVariableType]
            return items[0]
    return ""


def _optional_int(payload: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _optional_bool(payload: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    for key in keys:
        val = payload.get(key)
        if isinstance(val, bool):
            return val
    return False


def _tool_outcome(payload: Mapping[str, Any], harness: str) -> tuple[int | None, str]:
    """`(exit code, error text)` of a finished tool call. The code is None when the payload
    does not say how the call ended."""
    interrupted = ("is_error", "isError", "interrupted", "is_interrupt")
    raw_resp = payload.get("tool_response")
    if raw_resp is None:
        raw_resp = payload.get("toolResponse")
    code = _optional_int(payload, ("exit_code", "exitCode"))
    if raw_resp is None:
        error = _first_str(payload, ("error",))
        result = _first_str(payload, ("result",))
        if code is None:
            code = _exit_line(error or result)
        if error:
            return (1 if code is None else code), error
        if code is None and _optional_bool(payload, interrupted):
            code = 1
        return code, result if code else ""
    if isinstance(raw_resp, Mapping):
        resp: Mapping[str, Any] = raw_resp  # pyright: ignore[reportUnknownVariableType]
        code = _optional_int(resp, ("exit_code", "exitCode"))
        if code is None:
            # Text on stderr alone is not a failure: progress and warnings go there too.
            failed = _optional_bool(resp, interrupted) or resp.get("success") is False
            if failed or _first_str(resp, ("error",)):
                code = 1
            elif harness != "codex" or "success" in resp or "isError" in resp:
                code = 0
        if code == 0:
            return code, ""
        text = _first_str(resp, ("stderr", "error")) or _first_str(resp, ("stdout", "output"))
        return code, text
    if isinstance(raw_resp, str):
        if _optional_bool(payload, interrupted) or raw_resp.lstrip().casefold().startswith(
            ("error", "exit code")
        ):
            return (_exit_line(raw_resp) or 1), raw_resp
        if code is None and harness != "codex":
            code = 0
        return code, raw_resp if code else ""
    if code is None and _optional_bool(payload, interrupted):
        code = 1
    return code, ""


def _typed_in_antigravity(text: str) -> str:
    """The request itself. Antigravity can hand it over in `<USER_REQUEST>`, followed by blocks
    of its own (the local time, a change of model)."""
    if "<USER_REQUEST>" not in text:
        return text
    # Private parts first: a tag inside one must not pair with a tag of the host outside it.
    rest, had_private = strip_private(text)
    rest, _ = strip_blocks(rest, tags=("additional_metadata", "user_settings_change"))
    rest = rest.strip()
    if rest.startswith("<USER_REQUEST>") and rest.endswith("</USER_REQUEST>"):
        rest = rest[len("<USER_REQUEST>") : -len("</USER_REQUEST>")].strip()
    # Nothing but private text must still be seen as that, and not as an empty prompt.
    return rest or ("<private></private>" if had_private else "")


def normalize_hook_payload(
    payload: Mapping[str, Any], harness: str = "claude-code"
) -> NormalizedHookPayload:
    """Normalize stdin JSON fields from Claude Code, Codex CLI, or Antigravity."""
    normalized_harness = harness.strip().casefold() or "claude-code"
    tool_name = _first_str(payload, ("tool_name", "toolName")).strip()
    raw_input = payload.get("tool_input")
    if not isinstance(raw_input, Mapping):
        raw_input = payload.get("toolInput")
    call = payload.get("toolCall")  # Antigravity: {"name": ..., "args": {"CommandLine": ...}}
    if isinstance(call, Mapping):
        call_map: Mapping[str, Any] = call  # pyright: ignore[reportUnknownVariableType]
        tool_name = tool_name or _first_str(call_map, ("name",)).strip()
        raw_input = call_map.get("args") if raw_input is None else raw_input
    tool_command = (
        _first_str(raw_input, ("command", "CommandLine")).strip()  # pyright: ignore[reportUnknownArgumentType]
        if isinstance(raw_input, Mapping)
        else ""
    )
    tool_exit_code, failure_text = _tool_outcome(payload, normalized_harness)
    tool_error = failure_text.strip()[:256]
    prompt = _first_str(payload, ("prompt", "lastUserInput", "last_user_input", "user_prompt"))
    return NormalizedHookPayload(
        harness=normalized_harness,
        session_id=_first_str(
            payload, ("session_id", "sessionId", "conversationId", "conversation_id")
        ).strip(),
        cwd=_first_cwd(payload).strip(),
        prompt_id=_first_str(payload, ("prompt_id", "turn_id", "turnId", "promptId")).strip(),
        prompt=_typed_in_antigravity(prompt) if normalized_harness == "antigravity" else prompt,
        source=_first_str(payload, ("source",)).strip(),
        transcript_path=_first_str(payload, ("transcript_path", "transcriptPath")).strip(),
        last_assistant_message=_first_str(
            payload, ("last_assistant_message", "lastAssistantMessage")
        ),
        stop_hook_active=_optional_bool(payload, ("stop_hook_active", "stopHookActive")),
        invocation_num=_optional_int(payload, ("invocationNum", "invocation_num")),
        termination_reason=_first_str(payload, ("terminationReason", "termination_reason")).strip(),
        continuation_active=_optional_bool(payload, ("continuationActive", "continuation_active")),
        tool_name=tool_name,
        tool_command=tool_command,
        tool_exit_code=tool_exit_code,
        tool_error=tool_error,
        tool_failure_text=failure_text,
        is_interrupt=_optional_bool(payload, ("is_interrupt", "isInterrupt")),
        agent_type=_first_str(payload, ("agent_type", "agentType")).strip(),
        tool_use_id=_first_str(payload, ("tool_use_id",)).strip(),
    )


def format_hook_output(harness: str, event: str, text: str | None) -> str | None:
    """Format stdout JSON according to the harness contract."""
    if harness == "antigravity":
        if event == "session-start":
            if not text:
                return "{}"
            return json.dumps(
                {"injectSteps": [{"systemMessage": {"systemMessage": text}}]},
                ensure_ascii=False,
            )
        if event == "user-prompt":
            steps = [{"systemMessage": {"systemMessage": text}}] if text else []
            return json.dumps(
                {"injectSteps": steps, "terminationBehavior": ""},
                ensure_ascii=False,
            )
        return "{}"

    # Claude Code & Codex share hookSpecificOutput JSON.
    if not text:
        return None
    event_names = {
        "session-start": "SessionStart",
        "user-prompt": "UserPromptSubmit",
        "pre-tool-use": "PreToolUse",
        "post-tool-use": "PostToolUse",
        "post-tool-use-failure": "PostToolUseFailure",
        "subagent-start": "SubagentStart",
        "pre-compact": "PreCompact",
    }
    hook_event_name = event_names.get(event, "UserPromptSubmit")
    return json.dumps(
        {"hookSpecificOutput": {"hookEventName": hook_event_name, "additionalContext": text}}
    )


def _cursor_file(scope: Scope, transcript_path: str) -> Path:
    key = hashlib.sha256(
        os.path.normcase(os.path.abspath(transcript_path)).encode("utf-8")
    ).hexdigest()[:24]
    return scope.home / "pending" / _CURSOR_DIR / f"{key}.json"


def _load_cursor(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        offset = data.get("offset") if isinstance(data, dict) else None  # pyright: ignore[reportUnknownMemberType]
        if isinstance(offset, int) and offset >= 0:
            return offset
    except (OSError, ValueError):
        pass
    return 0


def _save_cursor(path: Path, offset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.parent.chmod(0o700)
    body = json.dumps({"offset": offset, "ts": timeutil.iso(timeutil.now())})
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".cur-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
        with contextlib.suppress(OSError):
            os.chmod(temp_name, 0o600)
        os.replace(temp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)


# Antigravity writes one step per line: `{"step_index": 2, "type": "PLANNER_RESPONSE", ...}`.
_ANTIGRAVITY_STEPS = {"planner_response": "assistant", "user_input": "user"}


def _extract_generic_text(entry: Mapping[str, Any]) -> tuple[str, str]:
    """Return `(role_kind, text)` for Claude Code or generic/Antigravity/Codex JSONL entries."""
    if entry.get("isSidechain"):
        return "", ""
    # Claude Code format: {"type": "assistant"|"user", "message": {"content": ...}}
    msg = entry.get("message")
    kind = str(entry.get("type") or entry.get("role") or entry.get("author") or "").casefold()
    content: Any = msg.get("content") if isinstance(msg, Mapping) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if content is None:
        content = entry.get("content") if "content" in entry else entry.get("text")
    text = _flatten_content(content)
    if kind in _ANTIGRAVITY_STEPS or "step_index" in entry:
        # Its other steps are tools, `BROWSER_SUBAGENT` among them, and what they returned.
        return _ANTIGRAVITY_STEPS.get(kind, ""), _typed_in_antigravity(text)
    if "assistant" in kind or "model" in kind or "agent" in kind:
        return "assistant", text
    if "user" in kind or "human" in kind:
        return "user", text
    return "", ""


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:  # pyright: ignore[reportUnknownVariableType]
        if isinstance(block, dict):
            btype = block.get("type")  # pyright: ignore[reportUnknownMemberType]
            if btype in (None, "text", "output_text"):
                val = block.get("text")  # pyright: ignore[reportUnknownMemberType]
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
    return "\n".join(parts)


def _is_complete_json_object(data: bytes) -> bool:
    try:
        return isinstance(json.loads(data.decode("utf-8")), dict)
    except ValueError:
        return False


def read_transcript_assistant_delta(scope: Scope, transcript_path: str) -> str:
    """Incrementally read new lines from `transcript_path` and return the latest assistant reply.

    Advances a byte cursor under `<INGATAN_HOME>/pending/cursors/` so repeated `Stop` calls
    avoid re-scanning gigabyte transcripts. Returns `""` when no new assistant text is found.
    """
    if not transcript_path:
        return ""
    target = Path(transcript_path)
    try:
        size = target.stat().st_size
    except OSError:
        return ""
    if size <= 0:
        return ""

    cursor_file = _cursor_file(scope, transcript_path)
    offset = _load_cursor(cursor_file)
    if offset > size:
        offset = 0
    if offset == size:
        return ""
    if size - offset > _MAX_CURSOR_READ_BYTES:
        offset = size - _MAX_CURSOR_READ_BYTES

    try:
        with target.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(size - offset)
    except OSError:
        return ""

    last_nl = data.rfind(b"\n")
    if last_nl != -1:
        slice_bytes = data[: last_nl + 1]
        consumed = last_nl + 1
    elif len(data) >= _MAX_CURSOR_READ_BYTES or _is_complete_json_object(data):
        # No newline yet: only take the bytes if they are a whole object (or hopelessly long).
        slice_bytes = data
        consumed = len(data)
    else:
        # Half-flushed line: leave it for the next call.
        slice_bytes = b""
        consumed = 0

    latest_reply = ""
    for line in slice_bytes.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        role_kind, text = _extract_generic_text(entry)  # pyright: ignore[reportUnknownArgumentType]
        if role_kind == "assistant" and text:
            latest_reply = text
        elif role_kind == "user" and text:
            # A new user turn started inside the delta: reset reply until a later assistant turn.
            latest_reply = ""

    with contextlib.suppress(OSError):
        _save_cursor(cursor_file, offset + consumed)
    return latest_reply
