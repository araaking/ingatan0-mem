"""Keep the start or the end of a text of any size, redacted, without halving a secret.

Redaction must see a secret whole: half a token no longer looks like one and would be kept. It
must not read a paste of megabytes either (about a second each). So a window somewhat
larger than what is kept is redacted, and its edge is moved to where no secret goes on.
"""

from __future__ import annotations

import re

from ingatan.redact import redact

__all__ = ["redacted_end", "redacted_start"]

_MARGIN = 512
# The longest token without a space that is followed past the edge, and the longest key block.
_MAX_TOKEN = 8192
_MAX_BLOCK = 65_536
_SPACE = re.compile(r"\s")


def redacted_start(text: str, keep: int) -> str:
    """The first `keep` characters of `text` redacted. (A key block that is cut off is
    recognised by its first line.)"""
    edge = keep + _MARGIN
    if len(text) > edge:
        space = _SPACE.search(text, edge, edge + _MAX_TOKEN)
        text = text[: space.start() if space else edge + _MAX_TOKEN]
    return redact(text)[:keep]


def redacted_end(text: str, keep: int) -> str:
    """The last `keep` characters of `text` redacted."""
    edge = len(text) - keep - _MARGIN
    if edge > 0:
        # Back to the start of the line, or of the token when the line is very long.
        floor = max(0, edge - _MAX_TOKEN)
        line = text.rfind("\n", floor, edge)
        start = line if line >= 0 else max(floor, text.rfind(" ", floor, edge))
        # Inside a key block only its first line tells what it is.
        begin = text.rfind("-----BEGIN ", max(0, start - _MAX_BLOCK), start)
        if begin >= 0 and text.find("-----END ", begin, start) < 0:
            start = begin
        text = text[start:]
    return redact(text)[-keep:]
