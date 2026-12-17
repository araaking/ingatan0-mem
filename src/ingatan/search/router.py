"""Zero-LLM regex query intent router for recall rendering and dispatch."""

from __future__ import annotations

import re
from typing import Literal

from ingatan.search.mmr import has_long_identifier

__all__ = ["QueryIntent", "classify_query_intent"]

QueryIntent = Literal["temporal_sequence", "identifier", "multi_hop", "preference", "default"]

_TEMPORAL_SEQUENCE_RE = re.compile(
    r"\b(?:"
    r"urutan|kronologis?|"
    r"berapa\s+(?:hari|minggu|pekan|bulan|tahun)\s+(?:antara|sejak|dari)|"
    r"sebelum\s+atau\s+sesudah|lebih\s+dulu(?:an)?|mana\s+yang\s+pertama|"
    r"dari\s+awal\s+sampai\s+akhir|lini\s+masa|riwayat\s+waktu|"
    r"in\s+what\s+order|chronolog\w*|timeline|"
    r"how\s+many\s+(?:days|weeks|months|years)\s+(?:between|apart|elapsed|passed|since)|"
    r"before\s+or\s+after|which\s+(?:happened|came|occurred)\s+first|"
    r"order\s+of\s+events|sequence\s+of"
    r")\b",
    re.IGNORECASE,
)
_BACKTICK_OR_PATH_RE = re.compile(r"`[^`]+`|[A-Za-z0-9_.-]+[/\\][A-Za-z0-9_.-]+")
_MULTI_HOP_RE = re.compile(
    r"\b(?:"
    r"siapa\s+yang\s+mengelola.*(?:layanan|vendor|pemasok|sistem|server)|"
    r"di\s+kota\s+mana.*(?:pemasok|vendor|kantor|gudang)|"
    r"(?:pemasok|vendor)\s+.*\b(?:berlokasi|beralamat|berada)|"
    r"where\s+does\s+the\s+.*(?:supplier|vendor|provider)|"
    r"who\s+manages\s+the\s+.*(?:service|vendor|supplier|system)"
    r")\b",
    re.IGNORECASE,
)
_PREFERENCE_RE = re.compile(
    r"\b(?:preferensi|suka|favorit|biasanya|prefer|favorite|likes?\s+to)\b",
    re.IGNORECASE,
)


def classify_query_intent(query: str) -> QueryIntent:
    """Classify `query` into one of the deterministic recall routing intents."""
    text = (query or "").strip()
    if not text:
        return "default"
    if _TEMPORAL_SEQUENCE_RE.search(text):
        return "temporal_sequence"
    if has_long_identifier(text) or _BACKTICK_OR_PATH_RE.search(text):
        return "identifier"
    if _MULTI_HOP_RE.search(text):
        return "multi_hop"
    if _PREFERENCE_RE.search(text):
        return "preference"
    return "default"
