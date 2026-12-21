"""Dual-layer feedback signals: bilingual classifier, failure burst tracker, tail cap.

Ported from `MemOS/apps/memos-local-plugin/core/feedback/ALGORITHMS.md` and
`classifier.ts` with first-class English and Indonesian support:

- `classify_user_feedback(text)`: deterministic rule-based classifier producing
  `ClassifiedFeedback(shape, confidence, prefer, avoid)` for
  `positive | negative | preference | instruction | unknown`.
- `FailureWindowTracker`: rolling step-window burst detector with the
  anti-flapping "no success in window" guard.
- `context_hash(tool_id, context)`: stable 16-char SHA-1 key.
- `cap_trace_tail(text, max_chars)`: truncates long traces preserving the error tail.

Zero LLM, zero network, zero DB writes.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ClassifiedFeedback",
    "FailureBurst",
    "FailureRecord",
    "FailureWindowTracker",
    "FeedbackShape",
    "cap_trace_tail",
    "classify_user_feedback",
    "context_hash",
]

FeedbackShape = Literal["positive", "negative", "preference", "instruction", "unknown"]


@dataclass(frozen=True)
class ClassifiedFeedback:
    """Deterministic classification of one user feedback message."""

    shape: FeedbackShape
    confidence: float
    prefer: str | None = None
    avoid: str | None = None


@dataclass(frozen=True)
class FailureRecord:
    """One recorded tool failure inside a rolling step window."""

    tool_id: str
    context: str
    step: int
    error: str = ""


@dataclass(frozen=True)
class FailureBurst:
    """Triggered when failures hit `failure_threshold` with no success in window."""

    context_hash: str
    tool_id: str
    context: str
    window_start: int
    latest_step: int
    count: int
    occurrences: tuple[FailureRecord, ...]


@dataclass
class _FailureState:
    window_start: int
    occurrences: list[FailureRecord]


def _clean_clause(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().strip("\"'`").strip(" ,;:.")
    return cleaned or None


# End of clause: sentence punctuation only at whitespace or end-of-line, preserving dots in
# filenames (`sync_report.py`) and versions (`v2.0`).
_CLAUSE_END = r"(?:[.!?](?:\s|$)|\n|$)"

# Rule order matters: first match wins.
_PREFERENCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English: "use X instead of Y"
    re.compile(
        rf"\buse\s+(?P<prefer>.+?)\s+instead\s+of\s+(?P<avoid>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # English: "prefer X over Y"
    re.compile(
        rf"\bprefer\s+(?P<prefer>.+?)\s+over\s+(?P<avoid>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # English: "don't use Y, use X"
    re.compile(
        r"\b(?:don'?t|do\s+not)\s+use\s+(?P<avoid>.+?)\s*[,;]\s*"
        rf"(?:use\s+)?(?P<prefer>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # English: "X instead of Y"
    re.compile(
        rf"(?P<prefer>[^,!?\n]+?)\s+instead\s+of\s+(?P<avoid>[^,!?\n]+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # Indonesian: "jangan (pakai|gunakan) Y, (pakai|gunakan) X"
    re.compile(
        r"\bjangan\s+(?:pakai|gunakan)?\s*(?P<avoid>.+?)\s*[,;]\s*(?:sebaiknya\s+)?"
        rf"(?:pakai|gunakan)\s+(?P<prefer>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # Indonesian: "(pakai|gunakan) X (jangan|daripada|bukan) Y"
    re.compile(
        r"\b(?:pakai|gunakan)\s+(?P<prefer>.+?)\s*[,;]?\s*"
        rf"(?:jangan|daripada|bukan)\s+(?:pakai\s+|gunakan\s+)?(?P<avoid>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # Indonesian: "lebih (baik|suka) X daripada Y"
    re.compile(
        r"\blebih\s+(?:baik|suka)\s+(?:pakai\s+|gunakan\s+)?(?P<prefer>.+?)\s+"
        rf"daripada\s+(?:pakai\s+|gunakan\s+)?(?P<avoid>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
    # English: "next time: X"
    re.compile(rf"\bnext\s+time\s*[:：]?\s*(?P<prefer>.+?){_CLAUSE_END}", re.IGNORECASE),
    # Indonesian: "lain kali: X" / "ke depannya: X"
    re.compile(
        rf"\b(?:lain\s+kali|ke\s+depannya)\s*[:：]?\s*(?P<prefer>.+?){_CLAUSE_END}",
        re.IGNORECASE,
    ),
)

_SOFT_PREFERENCE_RE = re.compile(
    r"\b(?:prefer|instead|should\s+use|lebih\s+baik\s+pakai|lebih\s+suka|"
    r"mending|sebaiknya\s+pakai|ganti\s+ke|alih\s+ke)\b",
    re.IGNORECASE,
)

_NEGATIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English
    re.compile(r"\bwrong\b"),
    re.compile(r"\bnot\s+(?:right|correct|what|that)\b"),
    re.compile(r"\bdon'?t\s+do\b"),
    re.compile(r"\bdo\s+not\s+do\b"),
    re.compile(r"\bstop\s+that\b"),
    re.compile(r"\bno[,.!? ]"),
    re.compile(r"^(?:no|nope|nah)[.!?]?$"),
    # Indonesian
    re.compile(r"\bsalah\b"),
    re.compile(r"\bkeliru\b"),
    re.compile(r"\bbukan\s+(?:itu|begitu|gitu|seperti\s+itu|yang\s+itu)\b"),
    re.compile(r"\btidak\s+(?:benar|tepat|cocok|sesuai)\b"),
    re.compile(r"\bkurang\s+tepat\b"),
    re.compile(r"\bjangan\s+(?:begitu|gitu|lakukan\s+itu)\b"),
    re.compile(r"^(?:tidak|bukan|nggak|gak|enggak|jangan)[.!?]?$"),
)

_POSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English
    re.compile(r"\b(?:great|perfect|awesome|nice\s+work|well\s+done|works|fixed)\b"),
    re.compile(r"\bthanks?\b"),
    re.compile(r"^(?:yes|ok|okay|sure)[.!?]?$"),
    # Indonesian
    re.compile(
        r"\b(?:bagus|mantap|keren|sempurna|benar|tepat|cocok|sesuai|sip|oke|ok|"
        r"berhasil|selesai|beres)\b"
    ),
    re.compile(r"\bterima\s+kasih\b"),
    re.compile(r"\bmakasih\b"),
    re.compile(r"^(?:ya|iya|betul|siap)[.!?]?$"),
)

_IMPERATIVE_VERBS = frozenset(
    {
        # English
        "add",
        "build",
        "call",
        "check",
        "create",
        "delete",
        "deploy",
        "fix",
        "install",
        "open",
        "read",
        "remove",
        "restart",
        "run",
        "send",
        "test",
        "try",
        "update",
        "use",
        "write",
        # Indonesian
        "baca",
        "bangun",
        "buat",
        "buka",
        "cek",
        "coba",
        "ganti",
        "gunakan",
        "hapus",
        "instal",
        "jalankan",
        "kirim",
        "pakai",
        "panggil",
        "pasang",
        "perbarui",
        "periksa",
        "perbaiki",
        "tambah",
        "tambahkan",
        "tulis",
        "ubah",
    }
)

_INSTRUCTION_CONNECTIVE_RE = re.compile(
    r"\b(?:then|also|next)\s+(?:run|delete|create|install|try|use|call|check|fix)\b"
    r"|\b(?:lalu|kemudian|juga|selanjutnya)\s+"
    r"(?:jalankan|hapus|buat|pasang|coba|pakai|gunakan|cek|kirim|perbaiki)\b",
    re.IGNORECASE,
)
_FIRST_WORD_RE = re.compile(r"[A-Za-z]+")


def classify_user_feedback(text: str) -> ClassifiedFeedback:
    """Classify raw user feedback deterministically (EN/ID, no LLM)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ClassifiedFeedback(shape="unknown", confidence=0.0)

    normalized = cleaned.casefold()

    for pattern in _PREFERENCE_PATTERNS:
        match = pattern.search(cleaned)
        if match is None:
            continue
        groups = match.groupdict()
        prefer = _clean_clause(groups.get("prefer"))
        avoid = _clean_clause(groups.get("avoid"))
        if prefer or avoid:
            return ClassifiedFeedback(
                shape="preference",
                confidence=0.8,
                prefer=prefer,
                avoid=avoid,
            )

    if _SOFT_PREFERENCE_RE.search(normalized):
        return ClassifiedFeedback(shape="preference", confidence=0.55)

    if any(p.search(normalized) for p in _NEGATIVE_PATTERNS):
        return ClassifiedFeedback(shape="negative", confidence=0.75)

    if any(p.search(normalized) for p in _POSITIVE_PATTERNS):
        return ClassifiedFeedback(shape="positive", confidence=0.75)

    first = _FIRST_WORD_RE.search(cleaned)
    if (first is not None and first.group(0).casefold() in _IMPERATIVE_VERBS) or (
        _INSTRUCTION_CONNECTIVE_RE.search(normalized) is not None
    ):
        return ClassifiedFeedback(shape="instruction", confidence=0.55)

    return ClassifiedFeedback(shape="unknown", confidence=0.3)


def context_hash(tool_id: str, context: str = "") -> str:
    """Stable 16-hex-char SHA-1 identifier for a `(tool_id, context)` pair."""
    payload = f"{tool_id}\n{context}".encode()
    return hashlib.sha1(payload).hexdigest()[:16]


class FailureWindowTracker:
    """Rolling step-window failure burst detector with anti-flapping guard."""

    def __init__(self, failure_threshold: int = 3, failure_window: int = 10) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1.")
        if failure_window < 1:
            raise ValueError("failure_window must be >= 1.")
        self.failure_threshold = failure_threshold
        self.failure_window = failure_window
        self._states: dict[str, _FailureState] = {}
        self._last_success: dict[str, int] = {}

    def record_success(self, tool_id: str, context: str, step: int) -> None:
        """Record a successful invocation at `step` for anti-flapping checks."""
        key = context_hash(tool_id, context)
        prev = self._last_success.get(key)
        if prev is None or step >= prev:
            self._last_success[key] = step

    def record_failure(
        self,
        tool_id: str,
        context: str,
        step: int,
        *,
        error: str = "",
    ) -> FailureBurst | None:
        """Record a failure at `step`; return `FailureBurst` if the burst rule fires."""
        key = context_hash(tool_id, context)
        min_step = step - self.failure_window + 1
        rec = FailureRecord(tool_id=tool_id, context=context, step=step, error=error)

        state = self._states.get(key)
        if state is None:
            pruned = [rec]
            self._states[key] = _FailureState(window_start=min_step, occurrences=pruned)
        else:
            pruned = [o for o in state.occurrences if o.step >= min_step]
            pruned.append(rec)
            state.window_start = min_step
            state.occurrences = pruned

        last_ok = self._last_success.get(key)
        no_success_in_window = last_ok is None or last_ok < min_step
        if len(pruned) >= self.failure_threshold and no_success_in_window:
            return FailureBurst(
                context_hash=key,
                tool_id=tool_id,
                context=context,
                window_start=min_step,
                latest_step=step,
                count=len(pruned),
                occurrences=tuple(pruned),
            )
        return None

    def clear(self, key: str) -> None:
        """Clear failure state and success marker for one `context_hash`."""
        self._states.pop(key, None)
        self._last_success.pop(key, None)

    def reset(self) -> None:
        """Drop all tracked failure windows and success markers."""
        self._states.clear()
        self._last_success.clear()


def cap_trace_tail(text: str, max_chars: int) -> str:
    """Truncate `text` preserving the final `max_chars` characters with a `...` prefix."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return "..." + text[-max_chars:]
