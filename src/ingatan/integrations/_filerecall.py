"""Stored facts that name a file which is about to be edited. Word match only, no model."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from typing import Any

from ingatan import timeutil
from ingatan.db._filenames import file_mentions, names_file
from ingatan.scope import Context

__all__ = ["edited_paths", "facts_naming"]

MAX_PATHS = 5
_EDIT_TOOLS = ("edit", "write", "multiedit", "notebookedit", "apply_patch")
_PATCH_FILE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+?)\s*$", re.MULTILINE)


def edited_paths(tool_name: str, tool_input: Any, cwd: str) -> list[str]:
    """The files an edit call is about to change, as `/` paths (`cwd` put before relative ones)."""
    if tool_name.casefold() not in _EDIT_TOOLS or not isinstance(tool_input, dict):
        return []
    found: list[str] = []
    for key in ("file_path", "notebook_path"):
        value = tool_input.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(value, str) and value.strip():
            found.append(value)
    command = tool_input.get("command")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if isinstance(command, str):  # Codex: the patch text of `apply_patch`
        found += _PATCH_FILE.findall(command[:200_000])
    paths: list[str] = []
    for item in found[:MAX_PATHS]:
        path = item.strip().replace("\\", "/")
        if cwd and not path.startswith("/") and path[1:2] != ":":
            path = f"{cwd.replace(chr(92), '/').rstrip('/')}/{path}"
        paths.append(path)
    return paths


def facts_naming(
    ctx: Context, paths: Sequence[str], skip: set[str], limit: int
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """Current facts the caller may see that name one of `paths`, rules and procedures first."""
    now = timeutil.iso(timeutil.now())
    matches: list[tuple[tuple[bool, bool], str, sqlite3.Connection, sqlite3.Row]] = []
    for name in dict.fromkeys(path.rsplit("/", 1)[-1] for path in paths):
        escaped = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        for conn in ctx.connections():
            rows = conn.execute(
                f"SELECT * FROM facts WHERE {ctx.visible_sql(conn)} "
                "AND superseded_by IS NULL AND retracted_at IS NULL "
                "AND (valid_to IS NULL OR valid_to > :now) "
                "AND (text LIKE :like ESCAPE '\\' OR entities LIKE :like ESCAPE '\\' "
                "OR keywords LIKE :like ESCAPE '\\')",
                {**ctx.params, "now": now, "like": f"%{escaped}%"},
            ).fetchall()
            for row in rows:
                if row["id"] in skip or row["category"] == "preference":
                    continue
                said = f"{row['text']}\n{row['entities']}\n{row['keywords']}"
                if any(names_file(m, p) for m in file_mentions(said) for p in paths):
                    rank = (row["category"] not in ("rule", "procedure"), not row["pinned"])
                    matches.append((rank, str(row["created_at"]), conn, row))
    matches.sort(key=lambda item: item[1], reverse=True)  # newest first within a rank
    matches.sort(key=lambda item: item[0])
    unique: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    for _, _, conn, row in matches:
        unique.setdefault(str(row["id"]), (conn, row))
    return list(unique.values())[:limit]
