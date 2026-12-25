"""Plain-text rendering of log entries and diffs for the CLI.

Everything the CLI prints that an agent, a model or a file wrote goes through `safe`,
`one_line` or `shorten`. Stored text is data: a control character in it must not move the
cursor, erase a line, change colours or set the terminal title, and a bidi override must not
reorder what the user reads, or the text a reviewer approves would not be the text shown.
"""

from __future__ import annotations

import json
import unicodedata
from typing import TYPE_CHECKING, Any

from ingatan.redact.hidden import show_hidden

if TYPE_CHECKING:
    from ingatan.audit import Diff, LogEntry

__all__ = ["format_value", "log_line", "one_line", "render_diff", "safe", "shorten"]

NO_CONTENT = "(no content: the fact was forgotten)"

# Characters that change the order in which text is displayed (Unicode bidi controls).
_BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def _escape(char: str) -> str:
    code = ord(char)
    if code > 0xFFFF:
        return f"\\U{code:08x}"
    return f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}"


def safe(text: str, *, keep_newlines: bool = False) -> str:
    """`text` with every control character (C0, DEL, C1, ESC included), every bidi control and
    every character that is never drawn written as a visible escape such as `\\x1b`, `\\u202e`
    or `\\u200b`: a reviewer must see all the text that a model would read.

    With `keep_newlines`, a line feed stays a line break (for multi-line messages).
    """
    out: list[str] = []
    for char in show_hidden(text, _escape):
        if keep_newlines and char == "\n":
            out.append(char)
        elif char in _BIDI or unicodedata.category(char) == "Cc":
            out.append(_escape(char))
        else:
            out.append(char)
    return "".join(out)


def one_line(text: str) -> str:
    """`text` on one line, whitespace runs as one space, and nothing in it left active."""
    return safe(" ".join(text.split()))


def shorten(text: str, width: int = 70) -> str:
    flat = one_line(text)
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def format_value(value: Any) -> str:
    if isinstance(value, str):
        return safe(value)
    return safe(json.dumps(value, ensure_ascii=False))


def _summary(entry: LogEntry) -> str:
    if entry.change is None:
        return NO_CONTENT
    after: dict[str, Any] = entry.change.get("after") or {}
    before: dict[str, Any] = entry.change.get("before") or {}
    text = after.get("text") or (after.get("payload") or {}).get("text") or before.get("text")
    if text:
        return shorten(str(text))
    if entry.op == "confirm" and after.get("reason"):
        return "reason: " + shorten(str(after["reason"]))
    if entry.op == "retract" and after.get("retract_reason"):
        return "never true: " + shorten(str(after["retract_reason"]))
    if entry.op == "supersede":
        if after.get("superseded_by"):
            return one_line(f"superseded by {after['superseded_by']}")
        if after.get("pending_proposal"):
            return one_line(f"change waits for approval ({after['pending_proposal']})")
    if entry.op == "link" and after.get("dst_id"):
        relation = after.get("relation") or "related_to"
        return one_line(f"linked to {after['dst_id']} ({relation})")
    if entry.op == "unlink" and after.get("dst_id"):
        relation = after.get("relation")
        suffix = f" ({relation})" if relation else ""
        return one_line(f"unlinked from {after['dst_id']}{suffix}")
    if entry.op == "pin":
        return "pinned" if after.get("pinned") else "unpinned"
    if entry.op == "decay" and "confidence" in after:
        return one_line(f"confidence {before.get('confidence')} -> {after.get('confidence')}")
    if entry.op == "conflict":
        others = ", ".join(str(other) for other in after.get("conflicts_with") or [])
        return one_line(f"possible conflict with {others} (found once the vector arrived)")
    if entry.op == "undo":
        return one_line(f"undoes entry {after.get('undoes')} ({after.get('undone_op')})")
    return ""


def log_line(entry: LogEntry) -> str:
    target = entry.fact_id or "-"
    tier = entry.tier or "-"
    head = safe(f"#{entry.id}  {entry.ts}  {entry.agent}  {entry.op}  {target}  [{tier}]")
    summary = _summary(entry)
    return f"{head}  {summary}" if summary else head


def render_diff(diff: Diff, entry: LogEntry) -> str:
    lines = [
        safe(f"Log entry #{entry.id}: {entry.op} of {entry.fact_id or '-'}"),
        safe(f"When: {entry.ts}   By: {entry.agent}   Tier: {entry.tier or '-'}"),
        "",
    ]
    if diff.before is None and diff.after is None:
        lines.append("No content is stored for this entry: the content was forgotten.")
        lines.append("There is nothing to compare.")
        return "\n".join(lines)
    before = diff.before
    after = diff.after
    if before is None:
        lines.append("Before: nothing (this entry created something).")
    if after is None:
        lines.append("After: nothing (this entry removed something).")
    keys: list[str] = list(dict.fromkeys([*(before or {}).keys(), *(after or {}).keys()]))
    unchanged: list[str] = []
    for key in keys:
        old_present = before is not None and key in before
        new_present = after is not None and key in after
        old = before[key] if old_present and before is not None else None
        new = after[key] if new_present and after is not None else None
        if old_present and new_present and old == new:
            unchanged.append(key)
            continue
        lines.append(f"{safe(key)}:")
        if old_present:
            lines.append(f"  - {format_value(old)}")
        if new_present:
            lines.append(f"  + {format_value(new)}")
    if unchanged:
        lines.append("")
        lines.append("Unchanged: " + safe(", ".join(unchanged)))
    return "\n".join(lines)
