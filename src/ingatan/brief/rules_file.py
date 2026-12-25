"""Static standing-rules file (`rules/AGENTS.md`, G3 from eling).

Active `rule` / `preference` facts (kind stable) are rendered to a compact,
prompt-prefix-friendly Markdown file so coding agents load them once at the
top of the prompt. Bounded to 180 lines / 20,000 bytes, written atomically
(temp file + `os.replace`). Hooks that already load AGENTS.md skip the
`## Rule` block here on purpose — the file is the source, not the brief.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

from ingatan.scope import Context
from ingatan.search import is_valid_sql, open_conflict_ids
from ingatan.search.feedback import misleading_fact_ids

__all__ = ["MAX_BYTES", "MAX_LINES", "render_rules", "rules_path", "sync_rules_file"]

MAX_LINES = 180
MAX_BYTES = 20_000
HEADER = "# Ingatan standing rules (generated — do not edit by hand)\n"


def rules_path(ctx: Context) -> Path:
    """Per-business standing-rules file: `<INGATAN_HOME>/<business>.AGENTS.md`."""
    return ctx.scope.home / f"{ctx.scope.business}.AGENTS.md"


def render_rules(ctx: Context) -> str:
    """Render stable rule/preference facts visible to `ctx`, bounded.

    Facts that are currently doubted (open conflict, pending proposal, changed
    sources, or rated misleading) are left out so unverified rules are not promoted as
    standing rules. Duplicate rule texts are deduplicated case-insensitively
    (first wins).
    """
    from ingatan import timeutil

    stamp = timeutil.iso(timeutil.now())
    doubted = open_conflict_ids(ctx) | misleading_fact_ids(ctx, reference=timeutil.parse(stamp))
    lines: list[str] = [HEADER.rstrip()]
    seen_texts: set[str] = set()
    for conn in ctx.connections():
        rows = conn.execute(
            f"SELECT * FROM facts WHERE {is_valid_sql()} "
            f"AND {ctx.visible_sql(conn)} "
            "AND category IN ('rule', 'preference') AND kind = 'stable' "
            "AND pending_proposal IS NULL "
            "ORDER BY pinned DESC, use_count DESC, last_used DESC, valid_from DESC, seq DESC",
            {"now": stamp, **ctx.params},
        ).fetchall()
        for row in rows:
            fid = str(row["id"])
            if fid in doubted:
                continue
            keys = row.keys()
            if "sources_changed_at" in keys and row["sources_changed_at"] is not None:
                continue
            text = " ".join(str(row["text"]).split())
            norm = text.casefold()
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
            lines.append(f"- [{fid}] {text}")
    # Bound: whole lines only, never cut mid-line.
    out: list[str] = []
    total = 0
    for line in lines:
        if len(out) >= MAX_LINES:
            break
        cost = len(line.encode("utf-8")) + 1
        if out and total + cost > MAX_BYTES:
            break
        out.append(line)
        total += cost
    return "\n".join(out) + "\n"


def sync_rules_file(ctx: Context) -> Path:
    """Render and atomically write the rules file. Returns its path."""
    path = rules_path(ctx)
    content = render_rules(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.parent.chmod(0o700)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".AGENTS.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        with contextlib.suppress(OSError):
            tmp_path.chmod(0o600)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return path
