"""Lightweight, dependency-free Indonesian & English stopwords and token helpers.

Used for:
- cleaning `recall` queries so generic function words do not pull in unrelated facts;
- filtering boilerplate and generic words in `similar_facts` conflict detection;
- auto-extracting fallback `keywords` in `remember` when none are provided.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ingatan.search import stem_id

__all__ = [
    "CONFLICT_NOISE_WORDS",
    "STOPWORDS",
    "distinct_dated_snapshots",
    "extract_auto_keywords",
    "extract_content_tokens",
    "extract_date_markers",
    "extract_figures",
    "extract_identifier_parts",
    "extract_identifier_phrases",
    "extract_quoted_phrases",
    "extract_resource_ids",
    "query_stopwords",
    "split_camel_case",
]

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Identifiers joined by _, -, or . (e.g. sync_report, sync_report.py, meta-ads)
_IDENTIFIER = re.compile(r"[A-Za-z0-9]+(?:[_.-][A-Za-z0-9]+)+")
# camelCase / PascalCase boundary: lower->Upper, or acronym end (JSONData -> JSON, Data).
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_QUOTED_PHRASE = re.compile(r'"([^"]{2,})"')
# Google Drive / Sheet IDs (typically 25-60 base64url chars) and URLs
_SHEET_OR_DRIVE_ID = re.compile(
    r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{25,}\b"
)
# A run of ID characters long enough to hold one. `_SHEET_OR_DRIVE_ID` alone tries every
# word boundary inside a run and scans to its end each time: quadratic on a long run without
# a digit (8,000 characters of "a-b-c-..." took a quarter of a second). It is only run on a
# run that can match: one with a letter and a digit, which it then matches at once.
_ID_RUN = re.compile(r"[A-Za-z0-9_-]{25,}")
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_DIGIT = re.compile(r"\d")
_URL = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)

_MONTHS: dict[str, int] = {
    "jan": 1,
    "januari": 1,
    "january": 1,
    "feb": 2,
    "februari": 2,
    "february": 2,
    "mar": 3,
    "maret": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "mei": 5,
    "may": 5,
    "jun": 6,
    "juni": 6,
    "june": 6,
    "jul": 7,
    "juli": 7,
    "july": 7,
    "agu": 8,
    "agust": 8,
    "agustus": 8,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "okt": 10,
    "oktober": 10,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "des": 12,
    "desember": 12,
    "dec": 12,
    "december": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ISO_DATE = re.compile(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}}(?:\s*[-–]\s*\d{{1,2}})?)\s+({_MONTH_ALT})\b(?:\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}}(?:\s*[-–]\s*\d{{1,2}})?)\b(?:,?\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
# A number as written in text: `120`, `100.000`, `15.00`, `12,5`. It may follow a letter
# (`Rp100.000`) but not a digit or a separator, so a number is read from its first digit.
_FIGURE = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*")
_THOUSANDS = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
_WEEK_MARKER = re.compile(r"\b(?:w(\d{1,2})|minggu\s+(?:ke[- ]?)?(\d{1,2}))\b", re.IGNORECASE)

_SNAPSHOT_CUES: frozenset[str] = frozenset(
    {
        "analisa",
        "analisis",
        "audit",
        "bulanan",
        "cuaca",
        "daily",
        "harian",
        "jadwal",
        "laporan",
        "log",
        "metrik",
        "metrics",
        "mingguan",
        "monthly",
        "performa",
        "prakiraan",
        "progres",
        "progress",
        "recap",
        "rekap",
        "report",
        "ringkasan",
        "runrate",
        "snapshot",
        "summary",
        "tarikan",
        "transaksi",
        "update",
        "weekly",
        "worklog",
    }
)
_EFFECTIVE_CHANGE_CUES: tuple[str, ...] = (
    "mulai",
    "berlaku",
    "sejak",
    "effective",
    "starting",
    "naik jadi",
    "turun jadi",
    "diubah menjadi",
    "berubah menjadi",
    "ganti jadi",
    "diganti menjadi",
)

# Common Indonesian & English function words (never carry topic identity on their own).
STOPWORDS: frozenset[str] = frozenset(
    {
        # Indonesian
        "ada",
        "adalah",
        "agar",
        "akan",
        "apa",
        "apakah",
        "atau",
        "bagaimana",
        "bagi",
        "bahwa",
        "banyak",
        "baru",
        "beberapa",
        "belum",
        "berapa",
        "bersama",
        "bisa",
        "boleh",
        "bukan",
        "buat",
        "cara",
        "cuma",
        "dalam",
        "dan",
        "dapat",
        "dari",
        "dengan",
        "di",
        "dia",
        "dibuat",
        "dimana",
        "dipakai",
        "ditambah",
        "dulu",
        "hanya",
        "harus",
        "ia",
        "ini",
        "itu",
        "jadi",
        "jangan",
        "jika",
        "juga",
        "kalau",
        "kami",
        "kapan",
        "karena",
        "ke",
        "kenapa",
        "ketika",
        "kita",
        "lagi",
        "lain",
        "lalu",
        "lebih",
        "lewat",
        "mana",
        "masih",
        "mau",
        "memang",
        "mengapa",
        "mereka",
        "mulai",
        "namun",
        "nanti",
        "nya",
        "oleh",
        "pada",
        "pakai",
        "paling",
        "para",
        "per",
        "perlu",
        "pernah",
        "punya",
        "saat",
        "saja",
        "sama",
        "sampai",
        "sangat",
        "saya",
        "sebagai",
        "sebelum",
        "sebuah",
        "secara",
        "sedang",
        "sehingga",
        "sejak",
        "sekarang",
        "sekitar",
        "selain",
        "selalu",
        "selama",
        "semua",
        "sendiri",
        "seperti",
        "sering",
        "serta",
        "setelah",
        "setiap",
        "siapa",
        "sudah",
        "supaya",
        "tapi",
        "telah",
        "tentang",
        "terdapat",
        "terhadap",
        "terjadi",
        "terkait",
        "tersebut",
        "tetap",
        "tetapi",
        "tiap",
        "tidak",
        "tiga",
        "untuk",
        "waktu",
        "walau",
        "walaupun",
        "yang",
        # English
        # A word belongs here when its Indonesian counterpart is in the list above (`why` for
        # `kenapa`, `many` for `banyak`, `during` for `selama`): a question asked in either
        # language must be reduced to the same topic words.
        "about",
        "after",
        "again",
        "ago",
        "all",
        "also",
        "always",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "couldn",
        "d",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "done",
        "during",
        "each",
        "ever",
        "every",
        "few",
        "for",
        "from",
        "go",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "just",
        "like",
        "ll",
        "m",
        "made",
        "make",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "no",
        "not",
        "now",
        "of",
        "off",
        "often",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "see",
        "several",
        "she",
        "should",
        "shouldn",
        "since",
        "so",
        "some",
        "still",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "use",
        "used",
        "using",
        "ve",
        "very",
        "was",
        "wasn",
        "way",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
    }
)

# `won` is in the list for what the word index makes of `won't`. On its own it is a verb.
_WON_VERB = re.compile(r"\bwon\b(?!['\u2019]t\b)", re.IGNORECASE)
_STOPWORDS_BUT_WON = STOPWORDS - {"won"}


def query_stopwords(query: str) -> frozenset[str]:
    """`STOPWORDS` for one question: "who won the cup" asks about winning, "it won't start" not."""
    return _STOPWORDS_BUT_WON if _WON_VERB.search(query) else STOPWORDS


# High-frequency agent/tooling/document boilerplate words that cause false-positive conflicts
# when two unrelated facts mention them (e.g. "Disimpan oleh asisten", "Google Sheet", "MCP").
CONFLICT_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "agent",
        "agen",
        "asisten",
        "assistant",
        "catatan",
        "claude",
        "data",
        "disimpan",
        "doc",
        "docs",
        "dokumen",
        "fakta",
        "file",
        "google",
        "hermes",
        "info",
        "informasi",
        "ingatan",
        "link",
        "log",
        "mcp",
        "memori",
        "memory",
        "note",
        "notes",
        "rekap",
        "recap",
        "server",
        "session",
        "sesi",
        "sheet",
        "sheets",
        "spreadsheet",
        "tab",
        "tool",
        "tools",
        "update",
        "via",
    }
)


def extract_content_tokens(
    *texts: str,
    exclude: frozenset[str] = frozenset(),
    include_noise: bool = False,
    min_length: int = 3,
) -> set[str]:
    """Meaningful lowercase tokens for semantic-free overlap comparison."""
    found: set[str] = set()
    for text in texts:
        found.update(map(str.casefold, _WORD.findall(text)))
    # Subtracted one set at a time: a union of the lists would be rebuilt on every call.
    found.difference_update(STOPWORDS, exclude)
    if not include_noise:
        found.difference_update(CONFLICT_NOISE_WORDS)
    return {low for low in found if len(low) >= min_length and not low.isdigit()}


def extract_figures(text: str) -> set[str]:
    """The numbers in `text`, in a form that compares equal however they are written.

    `Rp 100.000`, `Rp100,000` and `100000` are one figure; `12,5` and `12.5` are one figure.
    A group of three digits after a separator is a thousands group, anything else is a
    decimal part. Dates, amounts, quantities and codes made of digits all come out as numbers.
    """
    figures: set[str] = set()
    for found in _FIGURE.findall(text):
        if _THOUSANDS.fullmatch(found):
            figures.add(re.sub(r"[.,]", "", found))
        else:
            figures.add(found.replace(",", "."))
    return figures


def split_camel_case(token: str) -> list[str]:
    """Split one token at camelCase / PascalCase boundaries.

    `syncReport` -> `["sync", "Report"]`, `getUserById` -> `["get", "User", "By",
    "Id"]`, `JSONData` -> `["JSON", "Data"]`. A token with no boundary (all lower,
    all upper, or too short) is returned as-is. Parts smaller than two chars
    are kept only if the original had a boundary: `myId` -> `["my", "Id"]`.
    """
    if len(token) < 4:
        return [token]
    if not any(ch.isalpha() for ch in token):
        return [token]
    if not (any(ch.islower() for ch in token) and any(ch.isupper() for ch in token)):
        return [token]
    parts = _CAMEL_BOUNDARY.split(token)
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return [token]
    return parts


def extract_identifier_parts(query: str) -> list[str]:
    """Split whole query tokens at identifier/camel boundaries for extra search signal.

    Every query word is split into its `_IDENTIFIER`-joined pieces (snake/kebab/dot)
    and its camelCase pieces. Returns lowercased distinct parts shorter than the
    original token that are at least two characters. Examples:
    `syncReport` -> `["sync", "report"]`, `sync_report.py` -> `["sync", "report"]`.
    """
    seen: set[str] = set()
    parts_out: list[str] = []
    for token in _WORD.findall(query or ""):
        pieces: list[str] = []
        # camel split first, then split each piece at _, -, . (already word-split, so
        # snake/kebab/dot only matter for the original joined form).
        for camel_piece in split_camel_case(token):
            for sub in re.split(r"[_\-\.]+", camel_piece):
                if sub:
                    pieces.append(sub)
        for piece in pieces:
            low = piece.casefold()
            if len(low) >= 2 and low not in seen and low != token.casefold():
                seen.add(low)
                parts_out.append(piece)
    # Joined identifiers (`sync_report.py`) are a single _WORD token already split above,
    # but re-check with _IDENTIFIER for full coverage.
    for match in _IDENTIFIER.findall(query or ""):
        for sub in _WORD.findall(match):
            low = sub.casefold()
            if len(low) >= 2 and low not in seen:
                # Only add if it is not already the whole token.
                seen.add(low)
                parts_out.append(sub)
    return parts_out[:40]


def extract_quoted_phrases(query: str) -> list[str]:
    """Quoted `"…"` spans of the query, each one phrase (kept in order, no quotes)."""
    out: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_PHRASE.findall(query or ""):
        phrase = match.strip()
        if len(phrase) < 2:
            continue
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            out.append(phrase)
    return out


def extract_identifier_phrases(query: str) -> list[str]:
    """Turn joined identifiers like `sync_report` or `sync_report.py` into FTS5 phrase strings."""
    phrases: list[str] = []
    seen: set[str] = set()
    for match in _IDENTIFIER.findall(query):
        parts = [p for p in _WORD.findall(match) if p]
        if len(parts) < 2:
            continue
        # Strip common file extensions from the phrase so `sync_report` matches `sync_report.py`.
        if len(parts) >= 3 and parts[-1].casefold() in {"py", "md", "js", "ts", "json", "toml"}:
            parts = parts[:-1]
        phrase = " ".join(parts)
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            phrases.append(phrase)
    # camelCase identifiers: `syncReport` -> `"sync report"` phrase as well.
    for token in _WORD.findall(query or ""):
        pieces = split_camel_case(token)
        if len(pieces) < 2:
            continue
        phrase = " ".join(pieces)
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            phrases.append(phrase)
    return phrases


def extract_resource_ids(text: str) -> set[str]:
    """Distinct external resource IDs (Google Sheet/Drive IDs and URLs) present in `text`."""
    ids: set[str] = set()
    for url in _URL.findall(text):
        ids.add(url.rstrip(".,;:").casefold())
    for run in _ID_RUN.finditer(text):
        found = run.group()
        if not (_ASCII_LETTER.search(found) and _DIGIT.search(found)):
            continue  # nothing inside this run can match
        # The character after the run decides the closing word boundary, so it stays in view.
        end = min(len(text), run.end() + 1)
        for sid in _SHEET_OR_DRIVE_ID.findall(text, run.start(), end):
            ids.add(sid)
    return ids


def _norm_day_span(raw: str) -> str:
    parts = [str(int(p)) for p in re.split(r"\s*[-–]\s*", raw.strip()) if p.isdigit()]
    return "-".join(parts)


def extract_date_markers(text: str) -> set[str]:
    """Explicit calendar dates, date ranges, or week numbers mentioned in `text`."""
    markers: set[str] = set()
    for y, m, d in _ISO_DATE.findall(text):
        markers.add(f"{int(d)}/{int(m)}/{y}")
    for day_raw, mon_raw, year in _DAY_MONTH.findall(text):
        span = _norm_day_span(day_raw)
        mon = _MONTHS[mon_raw.casefold()]
        if span:
            markers.add(f"{span}/{mon}/{year}" if year else f"{span}/{mon}")
    for mon_raw, day_raw, year in _MONTH_DAY.findall(text):
        span = _norm_day_span(day_raw)
        mon = _MONTHS[mon_raw.casefold()]
        if span:
            markers.add(f"{span}/{mon}/{year}" if year else f"{span}/{mon}")
    for w1, w2 in _WEEK_MARKER.findall(text):
        num = int(w1 or w2)
        if 1 <= num <= 53:
            markers.add(f"w{num}")
    return markers


def _dates_overlap(a: set[str], b: set[str]) -> bool:
    """Same date in both sets. A mention with no year matches that day in any year."""
    if not a.isdisjoint(b):
        return True
    for yearless, dated in ((a, b), (b, a)):
        stripped = {m.rsplit("/", 1)[0] for m in dated if m.count("/") == 2}
        if any(m.count("/") == 1 and m in stripped for m in yearless):
            return True
    return False


def _has_effective_change_cue(lowered: str) -> bool:
    for cue in _EFFECTIVE_CHANGE_CUES:
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", lowered):
            return True
    return False


def _has_snapshot_cue(text: str) -> bool:
    return any(w.casefold() in _SNAPSHOT_CUES for w in _WORD.findall(text))


def distinct_dated_snapshots(text_a: str, text_b: str) -> bool:
    """True when two texts describe periodic snapshots/logs for different dates or weeks.

    Standing updates that use effective-date phrasing ("mulai 10 Nov", "berlaku sejak ...")
    return False so real rule or price updates still trigger conflict detection.
    """
    dates_a = extract_date_markers(text_a)
    dates_b = extract_date_markers(text_b)
    if not dates_a or not dates_b or _dates_overlap(dates_a, dates_b):
        return False
    low_a, low_b = text_a.casefold(), text_b.casefold()
    if _has_effective_change_cue(low_a) or _has_effective_change_cue(low_b):
        return False
    if _has_snapshot_cue(text_a) or _has_snapshot_cue(text_b):
        return True
    # Week markers (W46 vs W47) or explicit date ranges (1-8 Nov vs 9-15 Nov) are periodic.
    periodic_a = any(m.startswith("w") or "-" in m for m in dates_a)
    periodic_b = any(m.startswith("w") or "-" in m for m in dates_b)
    return periodic_a and periodic_b


def extract_auto_keywords(
    text: str, entities: Sequence[str] = (), *, max_keywords: int = 12
) -> list[str]:
    """Derive fallback search keywords from `text` and `entities` when caller omits `keywords`."""
    seen: set[str] = set()
    out: list[str] = []

    def add(word: str) -> bool:
        key = word.casefold().strip()
        if not key or key in seen:
            return False
        seen.add(key)
        out.append(key)
        return len(out) >= max_keywords

    # Keep short entity names first, then meaningful content tokens from text.
    for entity in entities:
        for part in _WORD.findall(entity):
            low = part.casefold()
            if len(low) >= 2 and low not in STOPWORDS and add(low):
                return out

    base_words: list[str] = []
    for part in _WORD.findall(text):
        low = part.casefold()
        if len(low) >= 3 and not low.isdigit() and low not in STOPWORDS:
            base_words.append(low)
            if add(low):
                return out

    # Add Indonesian affix-stripped roots for better recall on inflected queries.
    for word in base_words:
        for root in stem_id.candidates(word):
            if root not in STOPWORDS and add(root):
                return out

    # Ultra-short text fallback (e.g. "x" or "Rp 50"): keep any word token so keywords is non-empty.
    if not out:
        for part in _WORD.findall(text):
            if add(part.casefold()):
                return out
    return out
