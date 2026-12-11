"""Bilingual prompt-injection / memory-poisoning detector (G5, from eling).

Linear scan for a conservative fixed set of instruction-override phrases in
English and Indonesian. Returns the matched phrase or None. The return value
is only ever the phrase itself — callers must not persist the offending text.
"""

from __future__ import annotations

import re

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


def is_poisoning(text: str) -> str | None:
    """Return the matched poisoning phrase (lowercase), or None when clean.

    Matching is case-insensitive, word-boundaried and linear in the length of
    the text (one alternation scan, not one pattern per position). Phrase
    substrings that are part of larger prose are still matched — the caller
    decides to reject, not this helper. Empty/short text never matches.
    """
    if not text or len(text) < 8:
        return None
    haystack = text.casefold()
    for phrase in POISON_PHRASES:
        if phrase in haystack and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", haystack):
            return phrase
    return None
