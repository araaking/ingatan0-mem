"""Deterministic zero-LLM auto-entity extraction fallback for `remember`."""

from __future__ import annotations

import re

from ingatan.search.stopwords import STOPWORDS

__all__ = ["MAX_AUTO_ENTITIES", "auto_extract_entities"]

MAX_AUTO_ENTITIES = 6

_SPEAKER_PREFIX_RE = re.compile(
    r"(?im)^(?:user|assistant|system|human|ai|model|agent|asisten|pengguna)\s*:\s*"
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

_NON_PROPER_WORDS: frozenset[str] = frozenset(
    {
        # Days of week (EN + ID)
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
        "senin",
        "selasa",
        "rabu",
        "kamis",
        "jumat",
        "sabtu",
        "minggu",
        # Months (EN + ID)
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "januari",
        "februari",
        "maret",
        "mei",
        "juni",
        "juli",
        "agustus",
        "oktober",
        "desember",
        "agu",
        "agust",
        "okt",
        "des",
        # Generic roles / meta / boilerplate
        "user",
        "assistant",
        "system",
        "admin",
        "human",
        "model",
        "agent",
        "asisten",
        "pengguna",
        "note",
        "notes",
        "catatan",
        "fakta",
        "fact",
        "data",
        "info",
        "informasi",
        "update",
        "summary",
        "ringkasan",
        "status",
        "hasil",
        "result",
        "today",
        "tomorrow",
        "yesterday",
        "hari",
        "besok",
        "kemarin",
        # Currencies / units / timezones
        "rp",
        "idr",
        "usd",
        "sgd",
        "eur",
        "gbp",
        "jpy",
        "myr",
        "aud",
        "cny",
        "rmb",
        "wib",
        "wita",
        "wit",
        "utc",
        "gmt",
        "kg",
        "gr",
        "gram",
        "liter",
        "ml",
        "pcs",
        "box",
        "pack",
        "unit",
        # Greetings / boilerplate
        "halo",
        "hai",
        "hello",
        "hey",
        "hi",
        "bye",
        "goodbye",
        "wow",
        "woah",
        "whoa",
        "wah",
        "congrats",
        "congratulations",
        "anytime",
        "awesome",
        "cool",
        "nice",
        "great",
        "good",
        "selamat",
        "pagi",
        "siang",
        "sore",
        "malam",
        "morning",
        "afternoon",
        "evening",
        "night",
        "terima",
        "kasih",
        "thanks",
        "thank",
        "please",
        "mohon",
        "tolong",
        "maaf",
        "sorry",
        "baik",
        "oke",
        "okay",
        "yes",
        "yeah",
        "nope",
        "ya",
        "tidak",
        "bukan",
        "true",
        "false",
        "none",
        "null",
        # Discourse openers & temporal modifiers
        "sure",
        "right",
        "well",
        "actually",
        "anyway",
        "honestly",
        "really",
        "definitely",
        "probably",
        "maybe",
        "last",
        "next",
        "this",
        "that",
        "these",
        "those",
        "just",
        "still",
        "already",
        "wait",
        "look",
        "here",
        "there",
        "also",
        "meanwhile",
        "however",
        "since",
        "until",
        "after",
        "before",
        "during",
        "about",
        "around",
        "lusa",
        "tadi",
        "nanti",
        "baru",
        "masih",
        "sudah",
        "belum",
    }
)

_VOCATIVE_OPENERS: frozenset[str] = frozenset(
    {
        "bye",
        "goodbye",
        "wow",
        "woah",
        "whoa",
        "wah",
        "hi",
        "hey",
        "hello",
        "halo",
        "hai",
        "congrats",
        "congratulations",
        "thanks",
        "thank",
        "sorry",
        "maaf",
        "please",
        "mohon",
        "tolong",
        "selamat",
        "good",
    }
)

_CORPORATE_PREFIXES: frozenset[str] = frozenset({"pt", "cv", "ud", "tb", "pd"})
_ROMAN_NUMERALS: frozenset[str] = frozenset({"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI"})
_CURRENCY_OR_TZ: frozenset[str] = frozenset(
    {
        "RP",
        "IDR",
        "USD",
        "SGD",
        "EUR",
        "GBP",
        "JPY",
        "MYR",
        "AUD",
        "CNY",
        "RMB",
        "WIB",
        "WITA",
        "WIT",
        "UTC",
        "GMT",
    }
)
_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        "py",
        "js",
        "ts",
        "tsx",
        "jsx",
        "sql",
        "json",
        "toml",
        "yaml",
        "yml",
        "md",
        "txt",
        "csv",
        "sh",
        "go",
        "rs",
        "rb",
        "java",
        "kt",
        "c",
        "cpp",
        "h",
        "hpp",
        "html",
        "css",
    }
)
_CONNECTORS: frozenset[str] = frozenset({"of", "de", "van", "von", "der", "den", "la", "le", "&"})

_CAP_WORD = (
    r"(?:(?:Dr|Mr|Mrs|Ms|Prof|Ir|Hj)\."
    r"|[A-Z]{2,8}"
    r"|[A-Z][a-zA-Z0-9\u00C0-\u024F]+(?:[-'][A-Za-z0-9\u00C0-\u024F]+)*)"
)
_CONN = r"(?:of|de|van|von|der|den|la|le|&)"
_TITLE_PHRASE_RE = re.compile(rf"\b{_CAP_WORD}(?:\s+(?:{_CONN}\s+)?{_CAP_WORD}){{1,3}}\b")
_CODE_IDENT_RE = re.compile(r"\b[A-Za-z0-9]+(?:[_.-][A-Za-z0-9]+)+\b")
_WORD_ALNUM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,}\b")
_PROPER_SINGLE_RE = re.compile(r"\b[A-Z][a-z\u00C0-\u024F]{2,}\b")


def _is_sentence_start(text: str, pos: int) -> bool:
    """True if `pos` begins a line/sentence or immediately follows a colon/bullet."""
    idx = pos - 1
    while idx >= 0 and text[idx] in " \t\"'([“‘":
        idx -= 1
    if idx < 0:
        return True
    ch = text[idx]
    if ch in "\n.!?:":
        return True
    if ch in "-*•":
        before_bullet = idx - 1
        while before_bullet >= 0 and text[before_bullet] in " \t":
            before_bullet -= 1
        return before_bullet < 0 or text[before_bullet] == "\n"
    return False


def _follows_sentence_start_vocative(text: str, pos: int) -> bool:
    """True if `pos` immediately follows a sentence-start vocative/greeting word."""
    idx = pos - 1
    if idx < 0 or text[idx] not in " \t":
        return False
    while idx >= 0 and text[idx] in " \t":
        idx -= 1
    if idx < 0:
        return False
    end = idx + 1
    while idx >= 0 and text[idx].isalpha():
        idx -= 1
    start = idx + 1
    if start >= end:
        return False
    prev_word = text[start:end]
    return _is_sentence_start(text, start) and prev_word.casefold() in _VOCATIVE_OPENERS


def _is_non_entity_word(word: str) -> bool:
    low = word.rstrip(".").casefold()
    return low in STOPWORDS or low in _NON_PROPER_WORDS


def _trim_phrase_boilerplate(phrase: str, at_start: bool) -> str | None:
    """Drop leading/trailing non-entity words from a Title-Case phrase when needed."""
    del at_start
    parts = phrase.split()
    while parts and (parts[0].casefold() in _CONNECTORS or _is_non_entity_word(parts[0])):
        parts.pop(0)
    while parts and (parts[-1].casefold() in _CONNECTORS or _is_non_entity_word(parts[-1])):
        parts.pop()
    if len(parts) < 2:
        return None
    content_words = [p for p in parts if p.casefold() not in _CONNECTORS]
    if not content_words or all(_is_non_entity_word(w) for w in content_words):
        return None
    if any(w.rstrip(".").upper() in _CURRENCY_OR_TZ for w in content_words):
        return None
    return " ".join(parts)


def _is_technical_identifier(tok: str) -> bool:
    if not any(ch.isalpha() and ch.isascii() for ch in tok):
        return False
    if "_" in tok:
        return True
    if "." in tok and "-" not in tok:
        ext = tok.rsplit(".", 1)[-1].casefold()
        return ext in _FILE_EXTENSIONS
    if "-" in tok:
        parts = [p for p in tok.split("-") if p]
        if len(parts) < 2 or len(parts) > 5:
            return False
        if all(p.isdigit() or p.casefold() in STOPWORDS for p in parts):
            return False
        if len(parts) == 2:
            a, b = parts[0].casefold(), parts[1].casefold()
            # Filter Indonesian reduplications (tiba-tiba, sehari-hari, berkali-kali).
            if a == b or a.endswith(b) or b.endswith(a):
                return False
        if not any(len(p) >= 2 and any(c.isalpha() and c.isascii() for c in p) for p in parts):
            return False
        has_digit = any(ch.isdigit() and ch.isascii() for ch in tok)
        has_upper = any("A" <= ch <= "Z" for ch in tok)
        if has_digit or has_upper:
            return True
        if len(parts) >= 3:
            lowered = [p.casefold() for p in parts]
            if lowered[0] == lowered[-1]:
                return False
            return not any(p in STOPWORDS or p in _NON_PROPER_WORDS for p in lowered)
        return False
    return False


def auto_extract_entities(text: str, *, max_entities: int = MAX_AUTO_ENTITIES) -> list[str]:
    """Extract deterministic high-precision entity anchors from `text` (zero LLM calls)."""
    if max_entities <= 0 or not text or not text.strip():
        return []

    cleaned = _URL_RE.sub(" ", text)
    cleaned = "\n".join(_SPEAKER_PREFIX_RE.sub("", line) for line in cleaned.splitlines())

    candidates: list[tuple[int, str]] = []
    phrase_subwords: set[str] = set()

    # 1. Multi-word Title-Case phrases (e.g., "CV Mitra Jaya", "LGBT Support Group", "Dr. Smith").
    for m in _TITLE_PHRASE_RE.finditer(cleaned):
        trimmed = _trim_phrase_boilerplate(m.group(0), _is_sentence_start(cleaned, m.start()))
        if trimmed is None:
            continue
        candidates.append((m.start(), trimmed))
        for part in trimmed.split():
            cf = part.rstrip(".").casefold()
            if cf not in _CONNECTORS:
                phrase_subwords.add(cf)

    # 2. Distinctive technical/code identifiers, CamelCase, and uppercase acronyms.
    for m in _CODE_IDENT_RE.finditer(cleaned):
        tok = m.group(0)
        if _is_technical_identifier(tok):
            candidates.append((m.start(), tok))

    for m in _WORD_ALNUM_RE.finditer(cleaned):
        tok = m.group(0)
        if len(tok) >= 3 and any(c.islower() for c in tok) and any(c.isupper() for c in tok[1:]):
            candidates.append((m.start(), tok))
            continue
        if (
            2 <= len(tok) <= 8
            and tok.isalpha()
            and tok.isupper()
            and tok not in _CURRENCY_OR_TZ
            and tok not in _ROMAN_NUMERALS
            and tok.casefold() not in _CORPORATE_PREFIXES
            and not _is_non_entity_word(tok)
        ):
            candidates.append((m.start(), tok))

    # 3. Mid-sentence proper nouns (not at sentence/line start, not subsumed by kept phrase).
    for m in _PROPER_SINGLE_RE.finditer(cleaned):
        tok = m.group(0)
        if _is_sentence_start(cleaned, m.start()):
            continue
        if _follows_sentence_start_vocative(cleaned, m.start()):
            continue
        cf = tok.casefold()
        if cf in phrase_subwords or _is_non_entity_word(tok):
            continue
        candidates.append((m.start(), tok))

    candidates.sort(key=lambda item: (item[0], -len(item[1])))
    out: list[str] = []
    seen: set[str] = set()
    for _, ent in candidates:
        cf = ent.casefold()
        if cf in seen:
            continue
        seen.add(cf)
        out.append(ent)
        if len(out) >= max_entities:
            break
    return out
