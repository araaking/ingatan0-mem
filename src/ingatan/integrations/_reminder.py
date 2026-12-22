"""One line that says memory exists, for a session that goes long without using it.

`pending/<session>.usage` counts prompts and reminders; `pending/<session>.used` appears once
the session has called memory. Neither holds any text.
"""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path

from ingatan.db import health
from ingatan.integrations._rescue import PENDING_DIR, safe_name, write_private
from ingatan.scope import Scope, open_context

__all__ = ["LINE", "REMIND_AT", "USAGE_SUFFIX", "USED_SUFFIX", "is_memory_call", "note_use", "tick"]

USAGE_SUFFIX = ".usage"
USED_SUFFIX = ".used"
# The prompts at which a session that never called memory is reminded: twice at most.
REMIND_AT = (8, 24)
LINE = (
    "Ingatan: this project has stored memory and none has been looked up in this session. "
    "Call recall(query) before relying on memory for past decisions, names, prices or "
    "preferences, and remember(text) to keep a durable one."
)
_MCP_TOOL = re.compile(r"mcp__(?:plugin_\w*?_)?ingatan__")
_CLI_CALL = re.compile(r"\bingatan\s+(?:recall|remember|brief|confirm|supersede|history|ask)\b")


def is_memory_call(tool_name: str, command: str) -> bool:
    return bool(_MCP_TOOL.match(tool_name) or _CLI_CALL.search(command))


def _file(scope: Scope, session_id: str, suffix: str) -> Path:
    return scope.home / PENDING_DIR / f"{safe_name(session_id)}{suffix}"


def note_use(scope: Scope, session_id: str) -> None:
    if not session_id:
        return
    path = _file(scope, session_id, USED_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)


def tick(scope: Scope, session_id: str) -> str | None:
    """Count one prompt; the reminder when it is due and there is something to recall."""
    if _file(scope, session_id, USED_SUFFIX).exists():
        return None
    path = _file(scope, session_id, USAGE_SUFFIX)
    prompts = 0
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        prompts = int(json.loads(path.read_text(encoding="utf-8"))["prompts"])
    prompts += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    write_private(path, json.dumps({"prompts": prompts}))
    if prompts not in REMIND_AT or health.notice(scope.home, [scope.business, "global"]):
        return None
    ctx = open_context(scope, borrowed=True)
    try:
        for conn in ctx.connections():
            found = conn.execute(
                f"SELECT 1 FROM facts WHERE {ctx.visible_sql(conn)} "
                "AND superseded_by IS NULL AND retracted_at IS NULL LIMIT 1",
                ctx.params,
            ).fetchone()
            if found:
                return LINE
    finally:
        ctx.close()
    return None
