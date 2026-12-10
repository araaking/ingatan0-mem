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

A question is a trailing `?`, a question phrase (`QUESTION_PHRASES`), or a question or
request word anywhere in the prompt (`QUESTION_WORDS`: "why", "kenapa", "can you", "bisa
gak", ...), because people often type a question without the `?`.

A frequency word opens a rule only when it states what to do (`TENTATIVE_TRIGGERS`:
"always", "never", "selalu", "jangan pernah"). It is not a rule when the next word describes
what happens (`STATE_WORDS`: "selalu error", "never seen") or, for "always"/"never", is an
English "-ing" word ("always getting a timeout"). Such a rule is `tentative` unless it is
asked for with `tolong`/`please`: "always use X" may be a passing remark, so the hook queues
it for approval instead of saving it. "from now on", "mulai sekarang", "mulai hari ini" and
every remember-style trigger are never tentative.

`catat` is also "write this down in a file" (`tolong catat hasil rapat ke notes.md`). For
the `catat` triggers only, a text that names where to write (`CATAT_DESTINATION_RE`: `ke`,
`di`, `dalam` or `pada` followed by file, sheet, dokumen, notes, or a name that ends in a
known document or code extension such as `laporan.xlsx` or `notes.md`; a domain like
`toko-a.com` is not one) is a task, not something to remember, and is ignored.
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
    "QUESTION_WORDS",
    "REMEMBER_TRIGGERS",
    "RULE_TRIGGERS",
    "STATE_WORDS",
    "TENTATIVE_TRIGGERS",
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
# Frequency words: a subset of RULE_TRIGGERS. They also open complaints and remarks ("selalu
# error ...", "never seen ..."), so a rule they open is `tentative` unless asked for politely.
TENTATIVE_TRIGGERS: tuple[str, ...] = ("always ", "never ", "selalu ", "jangan pernah ")
# After a tentative trigger, the first word being one of these means the sentence says what
# happens, not what to do. English "-ing" words after "always"/"never" count too.
STATE_WORDS: tuple[str, ...] = (
    # Indonesian
    "error",
    "gagal",
    "muncul",
    "crash",
    "kena",
    "lemot",
    "lambat",
    "kepikiran",
    "begini",
    "begitu",
    "gini",
    "gitu",
    # English
    "been",
    "seen",
    "had",
    "got",
    "gotten",
    "heard",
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
# A question or a request, even without a "?", when found anywhere in the prompt.
QUESTION_WORDS: tuple[str, ...] = (
    # English
    "why",
    "how come",
    "can you",
    "could you",
    "would you",
    "will you",
    # Indonesian
    "kenapa",
    "mengapa",
    "gimana",
    "bagaimana",
    "apakah",
    "kok",
    "bisakah",
    "bisa gak",
    "bisa nggak",
    "bisa ga",
)
# Never acted on, anywhere in the prompt: forgetting is the user's CLI command only.
FORGET_PHRASES: tuple[str, ...] = ("lupakan", "hapus memori", "forget")
# Politeness or filler words skipped before the trigger is looked for.
FILLER_PREFIXES: tuple[str, ...] = ("tolong", "please", "btw", "eh")
# Words that join a remember-style trigger to its text ("remember that ...", "ingat ya, ...").
_CONNECTORS: tuple[str, ...] = ("that", "bahwa", "ya", "yah")

# Triggers that, with `catat`, may mean "write this in a file" rather than "remember this".
_CATAT_TRIGGERS = ("catat:", "catat bahwa", "tolong catat")
# Where a `catat` text says to write: "ke notes.md", "di sheet", "dalam dokumen proyek".
CATAT_DESTINATION_RE = re.compile(
    r"(?<!\w)(?:ke|di|dalam|pada)\s+(?:"
    r"(?:file|berkas|sheet|spreadsheet|dokumen|doc|docs|note|notes|catatan|readme|changelog|todo)(?!\w)"
    r"|\S*\.(?:md|txt|csv|tsv|json|toml|yaml|yml|xlsx|xls|docx|doc|pdf|pptx|ppt|log|ini|cfg"
    r"|py|ts|js|html|sql)(?!\w)"
    r")",
    re.IGNORECASE,
)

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
    # A bare frequency rule ("always use X") that was not asked for with tolong/please.
    tentative: bool = False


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
_QUESTION_WORDS_RE = _compile_any(QUESTION_WORDS)
_STATE_WORDS = frozenset(STATE_WORDS)
_ING_RE = re.compile(r"[a-z]+ing\Z")
# Base-form verbs that end in "ing": "always bring ..." is an instruction, not a state.
_ING_VERBS = frozenset(
    {"bring", "sing", "ring", "sting", "swing", "spring", "string", "cling", "fling", "wring"}
    | {"ping", "sling"}
)
_FIRST_WORD_RE = re.compile(r"\w+")
# "tolong"/"please" before the trigger: the user is asking, so the rule is not tentative.
_REQUEST_FILLERS = ("tolong", "please")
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


def _candidates(text: str) -> list[tuple[str, bool]]:
    """`text`, then `text` with up to `_MAX_FILLERS` leading filler words removed. Each comes
    with whether a request filler (`tolong`/`please`) was among the words removed."""
    found = [(text, False)]
    current = text
    requested = False
    for _ in range(_MAX_FILLERS):
        match = _FILLER_RE.match(current)
        if match is None:
            break
        if match.group().strip(" \t,.!:;-").casefold() in _REQUEST_FILLERS:
            requested = True
        current = current[match.end() :]
        found.append((current, requested))
    return found


def _is_excluded(text: str) -> bool:
    if text.endswith("?") or _QUESTION_RE.search(text) or _QUESTION_WORDS_RE.search(text):
        return True
    return _FORGET_RE.search(text) is not None


def _describes_state(trigger: str, after_trigger: str) -> bool:
    """Whether the sentence after a frequency word says what happens ("selalu error",
    "always getting a timeout") rather than what to do."""
    first = _FIRST_WORD_RE.match(after_trigger.lstrip())
    if first is None:
        return False
    word = first.group().casefold()
    if word in _STATE_WORDS:
        return True
    if word in _ING_VERBS:
        return False
    return trigger.strip() in ("always", "never") and _ING_RE.match(word) is not None


def _match(candidate: str, requested: bool) -> Directive | None:
    for trigger, pattern in _REMEMBER_RES:
        match = pattern.match(candidate)
        if match is None:
            continue
        rest = _strip_trailing_filler(_strip_leading_connectors(candidate[match.end() :]))
        if _word_count(rest) < MIN_WORDS:
            return None
        if trigger in _CATAT_TRIGGERS and CATAT_DESTINATION_RE.search(rest):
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
        tentative = trigger in TENTATIVE_TRIGGERS
        if tentative and _describes_state(trigger, sentence[match.end() :]):
            return None
        return Directive(
            text=sentence[:1].upper() + sentence[1:],
            style="rule",
            trigger=trigger,
            tentative=tentative and not requested,
        )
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
    for candidate, requested in _candidates(text):
        found = _match(candidate, requested)
        if found is not None:
            return found
    return None
