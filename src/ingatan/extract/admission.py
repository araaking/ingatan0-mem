"""Admission gate: which captured turns are worth sending to the model.

A model call costs time or money, and most turns of a conversation hold nothing to
remember: greetings, "ok", "thanks", "lanjut", a bare question. `admit` is a cheap,
deterministic, offline check (no model, no network) that keeps those turns away from
`extract_pending`. It errs towards admitting: a turn is rejected only when nothing in it
looks durable.

A turn is admitted when any of these holds, checked in this order:

1. the user corrects something (`episodes.detect_signal`);
2. the user text has a durable cue (`DURABLE_CUES`, English and Indonesian);
3. it holds a number, price or date (a digit, in a text of at least two words or two digits);
4. the user text is longer than `LONG_CHARS`.

Otherwise it is rejected when the user text is empty, only acknowledgements, thanks or
greetings (`FILLER_WORDS`), a short question (at most `SHORT_QUESTION_WORDS` words that start
with one of `QUESTION_STARTS` or end with `?`), or shorter than `MIN_STATEMENT_WORDS` words.
A longer turn is not rejected as a question: it usually states something and then asks.
Anything else is admitted.
"""

from __future__ import annotations

import re

from ingatan import episodes

__all__ = [
    "DURABLE_CUES",
    "FILLER_WORDS",
    "LONG_CHARS",
    "MIN_STATEMENT_WORDS",
    "QUESTION_STARTS",
    "SHORT_QUESTION_WORDS",
    "admit",
]

# A user text longer than this is admitted without further checks.
LONG_CHARS = 200
# A short statement needs at least this many words to be admitted without another cue.
MIN_STATEMENT_WORDS = 4
# Only a turn of at most this many words is rejected as a question.
SHORT_QUESTION_WORDS = 10

# Phrases that say something should last (or is a decision). Matched as whole words.
DURABLE_CUES: tuple[str, ...] = (
    "remember",
    "always",
    "never",
    "from now on",
    "going forward",
    "prefer",
    "preference",
    "we use",
    "we'll use",
    "we decided",
    "decision",
    "deadline",
    "policy",
    "rule",
    "ingat",
    "selalu",
    "jangan",
    "mulai sekarang",
    "ke depannya",
    "lebih suka",
    "keputusan",
    "kita pakai",
    "kami pakai",
    "saya pakai",
    "kita putuskan",
    "aturan",
    "kebijakan",
    "harga",
    "do not",
    "don't",
    "don’t",
    "must",
    "wajib",
    "harus",
    "tidak boleh",
)

# Words that, when they are all a turn says, make it an acknowledgement, thanks or a
# greeting. Includes common chat spellings.
FILLER_WORDS: frozenset[str] = frozenset(
    {
        # acknowledgements
        "ok", "okay", "oke", "okey", "okee", "k", "kk", "sip", "siap", "yes", "yep", "yup",
        "ya", "yap", "yoi", "iya", "iyaa", "yaa", "baik", "boleh", "betul", "benar", "noted",
        "got", "it", "sure", "fine", "right", "alright", "no", "nope", "tidak", "nggak",
        "gak", "ga", "enggak", "sudah", "udah", "done", "deal", "lgtm",
        # continue
        "lanjut", "lanjutkan", "gas", "gass", "go", "ahead", "continue", "next", "proceed",
        "terus", "please", "tolong", "pls", "plis",
        # praise
        "mantap", "mantab", "good", "great", "nice", "cool", "bagus", "keren", "awesome",
        "perfect", "sempurna", "top", "wow",
        # thanks
        "thanks", "thank", "thx", "thanx", "tks", "ty", "you", "makasih", "makasi",
        "terima", "kasih", "terimakasih", "trims", "thankyou", "tq", "tengkyu",
        # greetings
        "hi", "hello", "hai", "halo", "hey", "hei", "pagi", "siang", "sore", "malam",
        "selamat", "bye", "dadah", "bro", "kak", "sis", "min", "mas", "mbak", "bang",
        "pak", "bu", "gan", "ka",
        # laughter and fillers
        "haha", "hehe", "wkwk", "wkwkwk", "lol", "hmm", "hm", "oh", "ah", "eh", "um", "ehm",
        "dong", "deh", "nih", "lah", "kok", "sih", "kan",
    }
)  # fmt: skip

# A short turn that starts with one of these is a question, not something to remember.
QUESTION_STARTS: frozenset[str] = frozenset(
    {
        "what", "why", "how", "when", "where", "who", "which", "can", "could", "should",
        "would", "is", "are", "do", "does", "did", "will", "apa", "kenapa", "mengapa",
        "bagaimana", "gimana", "kapan", "dimana", "siapa", "berapa", "bisakah",
        "apakah", "adakah",
    }
)  # fmt: skip

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_REPEATS = re.compile(r"(.)\1{2,}")
_DIGIT = re.compile(r"\d")
_CUE_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(cue) for cue in DURABLE_CUES) + r")(?!\w)",
    re.IGNORECASE,
)


def _words(text: str) -> list[str]:
    # "okeee" and "thanksss" are one word each: a run of three or more letters becomes one.
    return [_REPEATS.sub(r"\1", word.casefold()) for word in _WORD.findall(text)]


def admit(user_text: str, reply_text: str = "") -> bool:
    """Whether a captured turn should be sent to the model. Deterministic and offline.

    The decision rests on what the user wrote; `reply_text` only counts through the user's
    own words (a turn whose reply is long but whose user text is "ok" holds nothing the user
    stated). The reply is kept in the signature so a later rule can use it.
    """
    del reply_text
    text = (user_text or "").strip()
    if not text:
        return False
    if episodes.detect_signal(text) is not None:
        return True
    if _CUE_RE.search(text):
        return True
    words = _words(text)
    digits = len(_DIGIT.findall(text))
    if digits and (len(words) >= 2 or digits >= 2):
        return True
    if len(text) > LONG_CHARS:
        return True
    if not words or all(word in FILLER_WORDS for word in words):
        return False
    if len(words) <= SHORT_QUESTION_WORDS and (
        text.endswith(("?", "？")) or words[0] in QUESTION_STARTS
    ):
        return False
    return len(words) >= MIN_STATEMENT_WORDS
