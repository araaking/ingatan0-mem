"""Strip balanced `<private>`, `<ingatan-context>` and harness blocks in one linear pass.

Blocks are removed before pending files are written, before redaction and before truncation
so private text and Ingatan's own injected context never enter storage or capture queues.
Only balanced pairs are removed; an unclosed opening tag stays as ordinary text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ingatan.redact.hidden import strip_hidden

__all__ = [
    "CONTEXT_TAG",
    "DEFAULT_STRIP_TAGS",
    "HARNESS_TAGS",
    "PRIVATE_TAG",
    "neutralize_context_tags",
    "strip_blocks",
    "strip_private",
    "wrap_context",
]

PRIVATE_TAG = "private"
CONTEXT_TAG = "ingatan-context"
HARNESS_TAGS: tuple[str, ...] = ("system-reminder",)
DEFAULT_STRIP_TAGS: tuple[str, ...] = (PRIVATE_TAG, CONTEXT_TAG, *HARNESS_TAGS)

# Tags that carry meaning around the text an agent reads: Ingatan's wrapper, and those that
# agent hosts put around what the user, a tool or the host itself says. A hook's output is
# placed inside `<system-reminder>`, so `</system-reminder>` in a stored fact would end that
# block and let the rest of the fact speak as the host.
_WRAPPER_NAMES = (
    r"ingatan[-_ ]context|system[-_]reminder|system|task[-_]notification|"
    r"user[-_]prompt[-_]submit[-_]hook|function_calls|function_results|"
    r"tool_use|tool_results?"
)
# Any spelling a model may read as the tag: spaces, attributes, `/>`, look-alike brackets.
_WRAPPER_TAG_RE = re.compile(
    r"[<\uff1c\u2039\u3008\ufe64]\s{0,20}(/?)\s{0,20}"
    rf"({_WRAPPER_NAMES})"
    r"(?:[\s/][^<>\uff1c\uff1e]{0,200})?[>\uff1e\u203a\u3009\ufe65]",
    re.IGNORECASE,
)


def neutralize_context_tags(text: str, replacement: str | None = None) -> str:
    """Rewrite every wrapper tag in `text` in square brackets, so that stored data cannot
    open or close a block of the host or of Ingatan (`</system-reminder>` becomes
    `[/system-reminder]`), or replace each by `replacement`. Characters nobody sees go too:
    text stored before they were removed on writing may still hold some. The result is never
    longer than `text` when no replacement is given."""

    def bracketed(match: re.Match[str]) -> str:
        if replacement is not None:
            return replacement
        name = match.group(2).lower()
        return f"[{CONTEXT_TAG}]" if name.startswith("ingatan") else f"[{match.group(1)}{name}]"

    return _WRAPPER_TAG_RE.sub(bracketed, strip_hidden(text))


def strip_blocks(text: str, *, tags: Sequence[str] = DEFAULT_STRIP_TAGS) -> tuple[str, bool]:
    """Remove every balanced `<tag>...</tag>` block for `tags` (case-insensitive).

    Runs in one pass over `text` with a small per-tag stack so adversarial inputs (such as
    hundreds of kilobytes of unclosed tags) stay strictly linear. Returns `(cleaned, stripped)`
    where `stripped` is True when at least one balanced block was removed.
    """
    if not text or "<" not in text or not tags:
        return text, False
    tag_set = frozenset(t.casefold() for t in tags if t)
    if not tag_set:
        return text, False
    # Maximum characters allowed between `<` and `>` for a matching tag (allowing `/` and
    # modest whitespace such as `< private >`).
    max_inner = max(len(t) for t in tag_set) + 8
    stacks: dict[str, list[int]] = {t: [] for t in tag_set}
    spans: list[tuple[int, int]] = []

    pos = 0
    length = len(text)
    while pos < length:
        idx = text.find("<", pos)
        if idx == -1:
            break
        end = text.find(">", idx + 1, min(length, idx + max_inner + 2))
        if end == -1:
            pos = idx + 1
            continue
        inner = text[idx + 1 : end].strip()
        if inner.startswith("/"):
            name = inner[1:].strip().casefold()
            if name in tag_set and stacks[name]:
                open_pos = stacks[name].pop()
                spans.append((open_pos, end + 1))
                pos = end + 1
                continue
        else:
            name = inner.casefold()
            if name in tag_set:
                stacks[name].append(idx)
                pos = end + 1
                continue
        pos = idx + 1

    if not spans:
        return text, False
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, finish in spans:
        if merged and start <= merged[-1][1]:
            if finish > merged[-1][1]:
                merged[-1] = (merged[-1][0], finish)
        else:
            merged.append((start, finish))

    parts: list[str] = []
    cursor = 0
    for start, finish in merged:
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = finish
    if cursor < length:
        parts.append(text[cursor:])
    return "".join(parts), True


def strip_private(text: str) -> tuple[str, bool]:
    """Remove balanced `<private>...</private>` blocks (case-insensitive)."""
    return strip_blocks(text, tags=(PRIVATE_TAG,))


def wrap_context(text: str) -> str:
    """Wrap injected Ingatan context in `<ingatan-context>...</ingatan-context>`.

    Any wrapper tag inside `text` is neutralized first (see `neutralize_context_tags`), so
    stored data cannot break out of this block or of the one the host puts around it.
    """
    if not text or not text.strip():
        return text
    safe = neutralize_context_tags(text)
    return f"<{CONTEXT_TAG}>\n{safe}\n</{CONTEXT_TAG}>"
