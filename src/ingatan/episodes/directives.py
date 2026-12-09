"""Chat directives: an explicit memory instruction typed by the user ("remember: ...").

`detect_directive(prompt)` is a pure function (no I/O) that recognises a short, one-line
English or Indonesian prompt that asks for something to be remembered, and returns the text
to store. The UserPromptSubmit hook saves it as a business fact; nothing here writes.

Two styles:

- remember-style (`REMEMBER_TRIGGERS`): the stored text is what follows the trigger,
  `"ingat ya, ongkir toko-a Rp 15.000"` gives `"ongkir toko-a Rp 15.000"`.
- rule-style (`RULE_TRIGGERS`): the stored text is the whole sentence as written, first
  letter capitalised, `"mulai sekarang semua harga pakai rupiah"` gives
  `"Mulai sekarang semua harga pakai rupiah"`.

It favours missing a directive over inventing one. A trigger counts only at the start of
the prompt (after an optional `tolong`/`please`/`btw`/`eh`), and a prompt is ignored when it
is a question, longer than `MAX_DIRECTIVE_CHARS`, more than one line, leaves fewer than
`MIN_WORDS` words after the trigger, or mentions forgetting anything (`FORGET_PHRASES`):
`forget` on shared tiers is the user's CLI command only. `jangan lupa` ("don't forget") is
not a trigger: it is usually a reminder for the session at hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "FILLER_PREFIXES",
    "FORGET_PHRASES",
    "MAX_DIRECTIVE_CHARS",
    "MIN_WORDS",
    "NOT_RULE_PHRASES",
    "QUESTION_PHRASES",
    "REMEMBER_TRIGGERS",
    "RULE_TRIGGERS",
    "Directive",
    "detect_directive",
]

# The text after one of these is stored.
REMEMBER_TRIGGERS: tuple[str, ...] = (
    # English
    "remember:",
    "remember that",
    "please remember",
    # Indonesian
    "ingat:",
    "ingat bahwa",
    "ingat ya",
    "tolong ingat",
    "catat:",
    "catat bahwa",
    "tolong catat",
)
# The whole sentence is stored. A trailing space means the trigger must be followed by
# whitespace ("always " matches "always reply ...", not "always-on ...").
RULE_TRIGGERS: tuple[str, ...] = (
    # English
    "from now on",
    "always ",
    "never ",
    # Indonesian
    "mulai sekarang",
    "mulai hari ini",
    "selalu ",
    "jangan pernah ",
)
# A rule trigger followed by one of these is not a rule ("never mind, ...").
NOT_RULE_PHRASES: tuple[str, ...] = ("never mind",)
# Asking whether something is remembered is not an instruction to remember it.
QUESTION_PHRASES: tuple[str, ...] = (
    "ingat gak",
    "ingat nggak",
    "ingat ga",
    "ingat tidak",
    "masih ingat",
    "do you remember",
    "remember when",
)
# Never acted on, anywhere in the prompt: forgetting is the user's CLI command only.
FORGET_PHRASES: tuple[str, ...] = ("lupakan", "hapus memori", "forget")
# Politeness or filler words skipped before the trigger is looked for.
FILLER_PREFIXES: tuple[str, ...] = ("tolong", "please", "btw", "eh")
# Words that join a remember-style trigger to its text ("remember that ...", "ingat ya, ...").
_CONNECTORS: tuple[str, ...] = ("that", "bahwa", "ya", "yah")

MAX_DIRECTIVE_CHARS = 280
MIN_WORDS = 3
# How many filler words may precede the trigger ("eh tolong ingat ...").
_MAX_FILLERS = 2


@dataclass(frozen=True)
class Directive:
    """A recognised memory instruction: the text to store and how it was recognised."""

    text: str
    style: str  # "remember" or "rule"
    trigger: str  # the trigger as listed in REMEMBER_TRIGGERS / RULE_TRIGGERS


def _phrase_pattern(phrase: str) -> str:
    """Regex for `phrase`: any run of whitespace between its words, and a word boundary at
    an end that is a letter or digit (`ingat ya` does not match `ingat yang`). A trailing
    space in `phrase` asks for whitespace after it."""
    words = phrase.split()
    body = r"\s+".join(re.escape(word) for word in words)
    start = r"(?<!\w)" if phrase[:1].isalnum() else ""
    if phrase.endswith(" "):
        end = r"(?=\s)"
    elif phrase[-1:].isalnum():
        end = r"(?!\w)"
    else:
        end = ""
    return f"{start}{body}{end}"


def _compile_starts(phrases: tuple[str, ...]) -> list[tuple[str, re.Pattern[str]]]:
    # Longest first, so a longer trigger wins over a shorter one with the same start.
    ordered = sorted(phrases, key=len, reverse=True)
    return [(p, re.compile(r"\A" + _phrase_pattern(p), re.IGNORECASE)) for p in ordered]


def _compile_any(phrases: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(_phrase_pattern(p) for p in phrases), re.IGNORECASE)


_REMEMBER_RES = _compile_starts(REMEMBER_TRIGGERS)
_RULE_RES = _compile_starts(RULE_TRIGGERS)
_NOT_RULE_RE = re.compile(
    r"\A(?:" + "|".join(_phrase_pattern(p) for p in NOT_RULE_PHRASES) + ")", re.IGNORECASE
)
_QUESTION_RE = _compile_any(QUESTION_PHRASES)
# A forget phrase also matches its longer forms ("forgetting", "lupakanlah", "hapus memorinya").
_FORGET_RE = re.compile(
    "|".join(r"(?<!\w)" + r"\s+".join(map(re.escape, p.split())) for p in FORGET_PHRASES),
    re.IGNORECASE,
)
_FILLER_RE = re.compile(
    r"\A(?:" + "|".join(map(re.escape, FILLER_PREFIXES)) + r")(?!\w)[\s,.!:;-]*", re.IGNORECASE
)
_CONNECTOR_RE = re.compile(
    r"\A(?:" + "|".join(map(re.escape, _CONNECTORS)) + r")(?!\w)", re.IGNORECASE
)
# Separators between a trigger and its text, and punctuation that only ends the sentence.
# Neither has `-` or a leading `.`: "-10%" and ".env" keep their first character.
_LEAD_PUNCT = " \t,:;–—"
_TRAIL_PUNCT = " \t,.:;!–—"
# Filler at the end: "..., ya", "... ya", "... yah", "..., ok".
_TRAILING_FILLER_RE = re.compile(r"(?:[\s,]+(?:ya|yah)|\s*,\s*(?:ok|oke|okay))\Z", re.IGNORECASE)
_WORD_RE = re.compile(r"\w")


def _word_count(text: str) -> int:
    return sum(1 for token in text.split() if _WORD_RE.search(token))


def _strip_trailing_filler(text: str) -> str:
    """Drop the trailing punctuation and `ya`/`yah`/`, ok` that only close the sentence."""
    current = text.rstrip(_TRAIL_PUNCT)
    while True:
        shorter = _TRAILING_FILLER_RE.sub("", current).rstrip(_TRAIL_PUNCT)
        if shorter == current:
            return current
        current = shorter


def _strip_leading_connectors(text: str) -> str:
    """`that ...`, `bahwa ...`, `ya, ...` and separators between a trigger and its text."""
    current = text.lstrip(_LEAD_PUNCT)
    for _ in range(3):
        match = _CONNECTOR_RE.match(current)
        if match is None:
            break
        current = current[match.end() :].lstrip(_LEAD_PUNCT)
    return current


def _candidates(text: str) -> list[str]:
    """`text`, then `text` with up to `_MAX_FILLERS` leading filler words removed."""
    found = [text]
    current = text
    for _ in range(_MAX_FILLERS):
        match = _FILLER_RE.match(current)
        if match is None:
            break
        current = current[match.end() :]
        found.append(current)
    return found


def _is_excluded(text: str) -> bool:
    if text.endswith("?") or _QUESTION_RE.search(text):
        return True
    return _FORGET_RE.search(text) is not None


def _match(candidate: str) -> Directive | None:
    for trigger, pattern in _REMEMBER_RES:
        match = pattern.match(candidate)
        if match is None:
            continue
        rest = _strip_trailing_filler(_strip_leading_connectors(candidate[match.end() :]))
        if _word_count(rest) < MIN_WORDS:
            return None
        return Directive(text=rest, style="remember", trigger=trigger)
    if _NOT_RULE_RE.match(candidate):
        return None
    for trigger, pattern in _RULE_RES:
        match = pattern.match(candidate)
        if match is None:
            continue
        sentence = _strip_trailing_filler(candidate)
        if _word_count(sentence[match.end() :]) < MIN_WORDS:
            return None
        return Directive(text=sentence[:1].upper() + sentence[1:], style="rule", trigger=trigger)
    return None


def detect_directive(prompt: str) -> Directive | None:
    """The memory instruction in `prompt`, or None when it is not clearly one.

    Pure: no I/O and no state. Case-insensitive. See the module docstring for the rules.
    """
    stripped = (prompt or "").strip()
    if not stripped or len(stripped) > MAX_DIRECTIVE_CHARS:
        return None
    if sum(1 for line in stripped.splitlines() if line.strip()) > 1:
        return None
    text = " ".join(stripped.split())
    if _is_excluded(text):
        return None
    for candidate in _candidates(text):
        found = _match(candidate)
        if found is not None:
            return found
    return None
