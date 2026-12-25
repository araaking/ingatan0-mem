"""Import Claude Code's project memory Markdown files as searchable Ingatan notes (F16).

Claude Code stores project-scoped memory notes under:
  `~/.claude/projects/<encoded-cwd>/memory/*.md`
where `<encoded-cwd>` replaces every character that is not an ASCII letter or digit (path
separators, colons, dots, spaces, underscores) with `-`.
Each file is ingested through `ingest.ingest_path` with a 64 KiB cap, symlink escape
protection, redaction, idempotent file hashing, and YAML frontmatter heading extraction.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ingatan.errors import NotFoundError
from ingatan.ingest import IngestReport, ingest_path
from ingatan.scope import Context

__all__ = [
    "CLAUDE_MEMORY_MAX_BYTES",
    "apply_frontmatter_heading",
    "encode_project_dir",
    "ingest_claude_memory",
    "locate_claude_memory_dir",
]

CLAUDE_MEMORY_MAX_BYTES = 64 * 1024

_ENCODE_RE = re.compile(r"[^A-Za-z0-9]")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_FIELD_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.+?)\s*$")


def encode_project_dir(cwd: Path) -> str:
    """Encode a project working directory the way Claude Code names its `projects/` folder."""
    return _ENCODE_RE.sub("-", str(cwd.resolve()))


def _claude_home(given: Path | None) -> Path:
    """Claude Code's own folder: `~/.claude`, or the one `CLAUDE_CONFIG_DIR` names."""
    if given is not None:
        return given
    moved = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    return Path(moved).expanduser() if moved else Path.home() / ".claude"


def locate_claude_memory_dir(
    cwd: Path | None = None, *, claude_home: Path | None = None
) -> Path | None:
    """Return Claude Code's project `memory` folder for `cwd`, or None if it does not exist."""
    base = _claude_home(claude_home) / "projects"
    if not base.is_dir():
        return None
    target_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
    encoded = encode_project_dir(target_cwd)
    direct = base / encoded / "memory"
    if direct.is_dir():
        return direct
    # Case-insensitive fallback (e.g. drive-letter case difference on Windows).
    folded = encoded.casefold()
    try:
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and entry.name.casefold() == folded:
                candidate = entry / "memory"
                if candidate.is_dir():
                    return candidate
    except OSError:
        return None
    return None


def apply_frontmatter_heading(content: str, fallback_name: str) -> str:
    """Turn YAML frontmatter `name`/`description` into a Markdown H1 heading."""
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return content
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        m = _FIELD_RE.match(line.strip())
        if m:
            val = m.group(2).strip().strip('"').strip("'")
            if val:
                fields[m.group(1).casefold()] = val
    body = content[match.end() :].lstrip("\r\n")
    name = fields.get("name", "").strip()
    desc = fields.get("description", "").strip()
    if name and desc and desc.casefold() != name.casefold():
        heading = f"{name} — {desc}"
    else:
        heading = name or desc or fallback_name
    if not body:
        return f"# {heading}\n"
    # If the body already begins with an H1 heading, keep the frontmatter heading above it
    # only when they differ; otherwise prepend `# heading`.
    first_line = body.splitlines()[0].lstrip()
    if first_line.startswith("# ") and first_line[2:].strip().casefold() == heading.casefold():
        return body
    return f"# {heading}\n\n{body}"


def ingest_claude_memory(
    ctx: Context,
    *,
    cwd: Path | None = None,
    memory_dir: Path | None = None,
    claude_home: Path | None = None,
    force: bool = False,
) -> IngestReport:
    """Ingest Markdown files from Claude Code's project memory folder as searchable notes."""
    if memory_dir is not None:
        folder = Path(memory_dir).expanduser()
        if not folder.is_dir():
            raise NotFoundError(f"Claude Code memory folder not found at {folder}.")
    else:
        target_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
        located = locate_claude_memory_dir(target_cwd, claude_home=claude_home)
        if located is None:
            base = _claude_home(claude_home) / "projects"
            expected = base / encode_project_dir(target_cwd) / "memory"
            raise NotFoundError(
                f"No Claude Code memory folder found for this project (looked in {expected})."
            )
        folder = located
    return ingest_path(
        ctx,
        folder,
        max_bytes=CLAUDE_MEMORY_MAX_BYTES,
        preprocess=apply_frontmatter_heading,
        mode="claude-memory",
        force=force,
    )
