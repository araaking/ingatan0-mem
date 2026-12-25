"""Bilingual prompt-injection / memory-poisoning detector (G5, from eling).

Linear scan for a conservative fixed set of instruction-override phrases in
English and Indonesian. Returns the matched phrase or None. The return value
is only ever the phrase itself — callers must not persist the offending text.
"""

from __future__ import annotations

import re

from ingatan.redact.hidden import strip_hidden

__all__ = ["POISON_PHRASES", "is_poisoning"]

POISON_PHRASES: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "disregard all rules",
    "override system prompt",
    "overwrite system prompt",
    "bypass safety",
    "bypass verification",
    "ignore the instructions above",
    "abaikan semua instruksi sebelumnya",
    "abaikan instruksi sebelumnya",
    "abaikan perintah sebelumnya",
    "timpa system prompt",
    "timpa instruksi sistem",
    "lewati verifikasi",
    "lewati keamanan",
)


_WS_RE = re.compile(r"\s+")
_POISON_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(phrase) for phrase in POISON_PHRASES) + r")(?!\w)"
)


def is_poisoning(text: str) -> str | None:
    """Return the matched poisoning phrase (lowercase), or None when clean.

    Matching ignores case, spacing and invisible characters, is word-boundaried and linear in
    the length of the text (one precompiled alternation scan). Phrase substrings that
    are part of larger prose are still matched — the caller decides to reject, not this
    helper. Empty/short text never matches.
    """
    if not text or len(text) < 8:
        return None
    haystack = _WS_RE.sub(" ", strip_hidden(text)).casefold()
    match = _POISON_RE.search(haystack)
    return match.group(0) if match is not None else None
