"""Split Markdown into heading sections (ATX headings only)."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["HEADING_SEPARATOR", "Section", "extract_wikilinks", "split_sections"]

# Joins the headings of a section's ancestors: `Toko B > Ongkir`.
HEADING_SEPARATOR = " > "

_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*))?$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_WIKILINK = re.compile(r"\[\[([^\[\]\n]{1,200})\]\]")


def _strip_closing_hashes(title: str) -> str:
    """Strip optional CommonMark closing `#` sequence in O(N) without regex backtracking."""
    stripped = title.strip()
    if not stripped.endswith("#"):
        return stripped
    without_hashes = stripped.rstrip("#")
    if not without_hashes:
        return ""
    if without_hashes[-1] in (" ", "\t"):
        return without_hashes.rstrip(" \t")
    return stripped


def extract_wikilinks(text: str) -> list[str]:
    """Raw `[[…]]` targets in `text`, in order, deduplicated preserve-first."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _WIKILINK.findall(text or ""):
        raw = match.strip()
        if raw and raw not in seen:
            seen.add(raw)
            out.append(raw)
    return out


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


def split_sections(markdown: str, fallback_heading: str) -> list[Section]:
    """One section per heading. Text before the first heading is headed `fallback_heading`.

    A section's heading is the path of its ancestors, built from the heading levels
    (`Toko B > Ongkir`): a section's own title says little when two parents have a child of
    the same name, and a parent that has no text of its own would otherwise leave no trace.

    `#` lines inside fenced code blocks are not headings. Sections whose body is empty
    are left out.
    """
    sections: list[Section] = []
    heading = fallback_heading
    trail: list[tuple[int, str]] = []  # (level, title) of the headings above this point
    body: list[str] = []
    fence: str | None = None  # the opening fence string while inside a code block

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(Section(heading, text))

    for line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        fence_match = _FENCE.match(line)
        if fence is not None:
            if (
                fence_match
                and fence_match.group(1)[0] == fence[0]
                and len(fence_match.group(1)) >= len(fence)
                and not line.strip().strip(fence[0])
            ):
                fence = None
            body.append(line)
            continue
        if fence_match:
            opener = fence_match.group(1)
            rest = line[fence_match.end() :]
            # CommonMark: a backtick fence's info string cannot contain backticks
            # (e.g. ```inline``` is an inline code span, not an opening fence).
            if opener[0] != "`" or "`" not in rest:
                fence = opener
            body.append(line)
            continue
        heading_match = _HEADING.match(line)
        if heading_match:
            flush()
            title = _strip_closing_hashes(heading_match.group(2) or "")
            level = len(heading_match.group(1))
            while trail and trail[-1][0] >= level:
                trail.pop()
            trail.append((level, title or fallback_heading))
            heading = HEADING_SEPARATOR.join(name for _, name in trail)
            body = []
            continue
        body.append(line)
    flush()
    return sections
