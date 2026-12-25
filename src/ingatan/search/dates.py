"""Rule-based Indonesian & English date parsing for date-aware `recall` (F8, D4).

Turns natural date phrases in a recall query into a UTC ISO `[start, end]` window computed
in the user's configured time zone (default: machine local time zone). Only recognized
phrases are removed from the query string; bare words such as `lalu` or `ini` are untouched.
"""

from __future__ import annotations

import calendar
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo

from ingatan import timeutil
from ingatan.db._dates import MONTH_MAP, extract_fact_dates
from ingatan.errors import ValidationError

__all__ = [
    "DateWindow",
    "TemporalHints",
    "as_of_moment",
    "day_end",
    "extract_fact_dates",
    "parse_between",
    "parse_query_date_window",
    "parse_temporal_hints",
    "shown_date",
    "temporal_alignment_score",
]

_MONTH_ALT = "|".join(sorted(MONTH_MAP, key=len, reverse=True))

# Ordered from most specific to least specific so multi-word phrases win cleanly.
_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:\s*[-–]\s*(\d{{1,2}}))?\s+({_MONTH_ALT})\b(?:,?\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(?:\s*[-–]\s*(\d{{1,2}}))?\b(?:,?\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_ALT})\s+(20\d{{2}})\b", re.IGNORECASE)
_QUARTER_RE = re.compile(r"\b(?:q|kuartal\s*)([1-4])\s*(20\d{2})\b", re.IGNORECASE)
# A week number needs a year: a bare `W32` (a jeans size) or `minggu ke-3` is not a date.
_WEEK_RE = re.compile(
    r"\b(?:(?:w(\d{1,2})|minggu\s+(?:ke[- ]?)?(\d{1,2}))\s+(20\d{2})|(20\d{2})-?w(\d{1,2}))\b",
    re.IGNORECASE,
)

# Relative phrases (strictly anchored word boundaries so bare `lalu`/`ini` never match).
_WORD_NUMS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "satu": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
    "enam": 6,
    "tujuh": 7,
    "delapan": 8,
    "sembilan": 9,
    "sepuluh": 10,
}
_WORD_NUM_EN = "a|an|one|two|three|four|five|six|seven|eight|nine|ten"
_WORD_NUM_ID = "satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh"
_N_AGO_RE = re.compile(
    rf"\b(\d{{1,3}}|{_WORD_NUM_ID})\s+(hari|minggu|pekan|bulan|tahun)\s+(?:yang\s+)?lalu\b"
    rf"|\b(sehari|seminggu|sepekan|sebulan|setahun)\s+(?:yang\s+)?lalu\b"
    rf"|\b(\d{{1,3}}|{_WORD_NUM_EN})\s+(days?|weeks?|months?|years?)\s+ago\b",
    re.IGNORECASE,
)
_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "senin": 0,
    "tuesday": 1,
    "selasa": 1,
    "wednesday": 2,
    "rabu": 2,
    "thursday": 3,
    "kamis": 3,
    "friday": 4,
    "jumat": 4,
    "saturday": 5,
    "sabtu": 5,
    "sunday": 6,
    "minggu": 6,
    "ahad": 6,
}
_LAST_WEEKDAY_RE = re.compile(
    r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b(senin|selasa|rabu|kamis|jumat|sabtu|ahad)\s+(?:yang\s+)?lalu\b",
    re.IGNORECASE,
)
_FULL_MONTHS = (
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
    "januari",
    "februari",
    "maret",
    "mei",
    "juni",
    "juli",
    "agustus",
    "oktober",
    "desember",
)
_FULL_MONTH_ALT = "|".join(sorted(_FULL_MONTHS, key=len, reverse=True))
_IN_MONTH_RE = re.compile(
    rf"\b(?:(?:in|during)\s+({_FULL_MONTH_ALT})|(?:di\s+)?bulan\s+({_FULL_MONTH_ALT}))\b",
    re.IGNORECASE,
)
_FIXED_RELATIVE_RE = re.compile(
    r"\b("
    r"kemarin\s+lusa|day\s+before\s+yesterday|"
    r"hari\s+ini|today|"
    r"kemarin|yesterday|"
    r"besok|tomorrow|"
    r"minggu\s+ini|pekan\s+ini|this\s+week|"
    r"minggu\s+lalu|pekan\s+lalu|last\s+week|"
    r"bulan\s+ini|this\s+month|"
    r"bulan\s+lalu|last\s+month|"
    r"tahun\s+ini|this\s+year|"
    r"tahun\s+lalu|last\s+year"
    r")\b",
    re.IGNORECASE,
)
# "between A and B", "from A to B", "A sampai B". One side is an ISO date, a day with or
# without its month and year, or a month. `and` alone lists two dates, so it needs "between".
_SIDE = (
    r"(?:20\d{2}[-/]\d{1,2}[-/]\d{1,2}"
    rf"|\d{{1,2}}(?:\s+(?:{_MONTH_ALT}))?(?:,?\s+20\d{{2}})?"
    rf"|(?:{_MONTH_ALT})(?:\s+\d{{1,2}})?(?:,?\s+20\d{{2}})?)"
)
_RANGE_RE = re.compile(
    rf"\b(?:(?:between|antara)\s+(?:tanggal\s+)?({_SIDE})\s+(?:and|dan)\s+({_SIDE})"
    rf"|(?:(?:from|dari|mulai)\s+)?(?:tanggal\s+)?({_SIDE})"
    r"\s+(?:to|until|till|through|sampai(?:\s+dengan)?|hingga|s/d|[-–])\s+(?:tanggal\s+)?"
    rf"({_SIDE}))(?![\w-])",
    re.IGNORECASE,
)
_SIDE_PARTS_RE = re.compile(r"20\d{2}|\d{1,2}|[a-z]+", re.IGNORECASE)
# Optional leading preposition glued to a date phrase ("pada 12 Nov", "in Q3 2026").
_LEADING_PREP_RE = re.compile(
    r"(?:^|\s)(?:pada|di|sejak|selama|sekitar|in|on|during|from|since)\s+$",
    re.IGNORECASE,
)
_SPACES_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DateWindow:
    """A date window in both forms: UTC bounds (for `valid_from`, a real timestamp) and
    calendar dates `YYYY-MM-DD` (for `fact_dates`, whose mentions carry no zone)."""

    start: str
    end: str
    phrase: str
    start_date: str
    end_date: str


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _shift_months(anchor: date, delta_months: int) -> tuple[int, int]:
    total = anchor.year * 12 + (anchor.month - 1) + delta_months
    return total // 12, total % 12 + 1


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _side(text: str) -> tuple[int | None, int | None, int | None]:
    """`(year, month, day)` of one side of a range, None for what it leaves out."""
    parts = _SIDE_PARTS_RE.findall(text)
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        return int(parts[0]), int(parts[1]), int(parts[2])
    year = next((int(p) for p in parts if len(p) == 4 and p.isdigit()), None)
    month = next((MONTH_MAP[p.casefold()] for p in parts if not p.isdigit()), None)
    return year, month, next((int(p) for p in parts if len(p) < 3 and p.isdigit()), None)


def _range_dates(first: str, last: str, today: date) -> tuple[date, date] | None:
    """The first and last day of a range, or None when the words do not make one.

    What the first side leaves out it shares with the second ("3 to 7 May 2023"). A first day
    that would then come after the last one is of the year before ("28 Dec to 3 Jan").
    """
    (y1, m1, d1), (y2, m2, d2) = _side(first), _side(last)
    if m2 is None or not 1 <= m2 <= 12 or (d1 is None) != (d2 is None):
        return None
    if d2 is None and y2 is None:
        return None  # "may" and "mar" are words too: whole months need a year
    end_year = y2 or today.year
    m1 = m1 or m2
    if not 1 <= m1 <= 12:
        return None

    def start(year: int) -> date | None:
        return _safe_date(year, m1, d1 or 1)

    end = _safe_date(end_year, m2, d2) if d2 else _month_bounds(end_year, m2)[1]
    begin = start(y1 or end_year)
    if begin is not None and end is not None and begin > end and y1 is None:
        begin = start(end_year - 1)
    return (begin, end) if begin is not None and end is not None and begin <= end else None


def _strip_span(query: str, start: int, end: int) -> str:
    prefix = query[:start]
    suffix = query[end:]
    # Strip a single dangling preposition directly before the matched date phrase if present.
    prep = _LEADING_PREP_RE.search(prefix)
    if prep:
        prefix = prefix[: prep.start()] + " "
    return _SPACES_RE.sub(" ", f"{prefix} {suffix}").strip()


def parse_query_date_window(
    query: str,
    *,
    reference: datetime | None = None,
    tz_name: str = "",
) -> tuple[DateWindow | None, str]:
    """Extract the first recognized date phrase from `query` as a UTC `DateWindow`.

    Returns `(window, remaining_query)`. When no date phrase is recognized, returns
    `(None, query)` unchanged.
    """
    if not query or not query.strip():
        return None, query

    zone = timeutil.resolve_timezone(tz_name)
    ref_utc = reference if reference is not None else timeutil.now()
    today = ref_utc.astimezone(zone).date()

    def _finish(start_d: date, end_d: date, span: tuple[int, int]) -> tuple[DateWindow, str]:
        w_start, w_end = timeutil.local_day_bounds_utc(start_d, end_d, zone)
        phrase = query[span[0] : span[1]]
        window = DateWindow(w_start, w_end, phrase, start_d.isoformat(), end_d.isoformat())
        return window, _strip_span(query, span[0], span[1])

    # 0. A range, before any of its two dates is taken for the whole
    for m in _RANGE_RE.finditer(query):
        found = _range_dates(m.group(1) or m.group(3), m.group(2) or m.group(4), today)
        if found is not None:
            return _finish(*found, m.span())

    # 1. Explicit ISO date
    for m in _ISO_DATE_RE.finditer(query):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            return _finish(d, d, m.span())

    # 2. Day Month [Year]
    for m in _DAY_MONTH_RE.finditer(query):
        d1 = int(m.group(1))
        d2 = int(m.group(2)) if m.group(2) else d1
        month = MONTH_MAP[m.group(3).casefold()]
        year = int(m.group(4)) if m.group(4) else today.year
        s_d = _safe_date(year, month, d1)
        e_d = _safe_date(year, month, d2)
        if s_d is not None and e_d is not None and s_d <= e_d:
            return _finish(s_d, e_d, m.span())

    # 3. Month Day [Year]
    for m in _MONTH_DAY_RE.finditer(query):
        month = MONTH_MAP[m.group(1).casefold()]
        d1 = int(m.group(2))
        d2 = int(m.group(3)) if m.group(3) else d1
        year = int(m.group(4)) if m.group(4) else today.year
        s_d = _safe_date(year, month, d1)
        e_d = _safe_date(year, month, d2)
        if s_d is not None and e_d is not None and s_d <= e_d:
            return _finish(s_d, e_d, m.span())

    # 4. Month Year
    m = _MONTH_YEAR_RE.search(query)
    if m:
        s_d, e_d = _month_bounds(int(m.group(2)), MONTH_MAP[m.group(1).casefold()])
        return _finish(s_d, e_d, m.span())

    # 5. Quarter + Year
    m = _QUARTER_RE.search(query)
    if m:
        q = int(m.group(1))
        year = int(m.group(2))
        start_m = (q - 1) * 3 + 1
        end_m = start_m + 2
        s_d = date(year, start_m, 1)
        e_d = date(year, end_m, calendar.monthrange(year, end_m)[1])
        return _finish(s_d, e_d, m.span())

    # 6. ISO week with a year (W47 2026, 2026-W47, minggu ke-47 2026)
    for m in _WEEK_RE.finditer(query):
        week = int(m.group(1) or m.group(2) or m.group(5))
        year = int(m.group(3) or m.group(4))
        if 1 <= week <= 53:
            try:
                monday = date.fromisocalendar(year, week, 1)
                return _finish(monday, monday + timedelta(days=6), m.span())
            except ValueError:
                pass

    # 7. Relative "<N> <unit> lalu/ago" (digits, spelled-out numbers, and `a/se-` singulars)
    for m in _N_AGO_RE.finditer(query):
        se_unit = m.group(3)
        if se_unit:
            n = 1
            unit = se_unit.casefold()[2:]  # sehari -> hari, sebulan -> bulan
        else:
            raw_n = (m.group(1) or m.group(4)).casefold()
            n = _WORD_NUMS[raw_n] if raw_n in _WORD_NUMS else int(raw_n)
            unit = (m.group(2) or m.group(5)).casefold()
        if 0 < n <= 3650:
            if unit in ("hari", "day", "days"):
                target = today - timedelta(days=n)
                return _finish(target, target, m.span())
            if unit in ("minggu", "pekan", "week", "weeks"):
                anchor = today - timedelta(days=7 * n)
                monday = anchor - timedelta(days=anchor.weekday())
                return _finish(monday, monday + timedelta(days=6), m.span())
            if unit in ("bulan", "month", "months"):
                yr, mo = _shift_months(today, -n)
                s_d, e_d = _month_bounds(yr, mo)
                return _finish(s_d, e_d, m.span())
            if unit in ("tahun", "year", "years"):
                yr = today.year - n
                if yr >= 1970:
                    return _finish(date(yr, 1, 1), date(yr, 12, 31), m.span())

    # 8. Fixed relative phrases
    m = _FIXED_RELATIVE_RE.search(query)
    if m:
        key = _SPACES_RE.sub(" ", m.group(1).casefold())
        if key in ("hari ini", "today"):
            return _finish(today, today, m.span())
        if key in ("kemarin", "yesterday"):
            d = today - timedelta(days=1)
            return _finish(d, d, m.span())
        if key in ("kemarin lusa", "day before yesterday"):
            d = today - timedelta(days=2)
            return _finish(d, d, m.span())
        if key in ("besok", "tomorrow"):
            d = today + timedelta(days=1)
            return _finish(d, d, m.span())
        if key in ("minggu ini", "pekan ini", "this week"):
            monday = today - timedelta(days=today.weekday())
            return _finish(monday, monday + timedelta(days=6), m.span())
        if key in ("minggu lalu", "pekan lalu", "last week"):
            monday = today - timedelta(days=today.weekday() + 7)
            return _finish(monday, monday + timedelta(days=6), m.span())
        if key in ("bulan ini", "this month"):
            s_d, e_d = _month_bounds(today.year, today.month)
            return _finish(s_d, e_d, m.span())
        if key in ("bulan lalu", "last month"):
            yr, mo = _shift_months(today, -1)
            s_d, e_d = _month_bounds(yr, mo)
            return _finish(s_d, e_d, m.span())
        if key in ("tahun ini", "this year"):
            return _finish(date(today.year, 1, 1), date(today.year, 12, 31), m.span())
        if key in ("tahun lalu", "last year"):
            return _finish(date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), m.span())

    # 9. "last <Weekday>" / "<Hari> lalu"
    m = _LAST_WEEKDAY_RE.search(query)
    if m:
        wd_name = (m.group(1) or m.group(2)).casefold()
        target_wd = _WEEKDAYS[wd_name]
        days_back = (today.weekday() - target_wd) % 7 or 7
        target = today - timedelta(days=days_back)
        return _finish(target, target, m.span())

    # 10. Preposition-anchored month without year ("in June", "bulan Juni")
    m = _IN_MONTH_RE.search(query)
    if m:
        month_name = (m.group(1) or m.group(2)).casefold()
        month = MONTH_MAP[month_name]
        year = today.year if month <= today.month else today.year - 1
        s_d, e_d = _month_bounds(year, month)
        return _finish(s_d, e_d, m.span())

    return None, query


_BARE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _between_bound(raw: str, zone: tzinfo, *, is_end: bool) -> tuple[str, str]:
    """`(utc_bound, calendar_date)` of one `between` value.

    A bare date is the calendar date as is (its UTC bound is the start or end of that day in
    `zone`); a full timestamp is used exactly for `valid_from` and converted to its local date
    in `zone` for the `fact_dates` comparison."""
    if _BARE_DATE_RE.match(raw):
        try:
            day = date.fromisoformat(raw)
        except ValueError:
            raise ValidationError(
                f"`between` has an invalid date '{raw}'. Use a real date such as 2026-10-31."
            ) from None
        start_iso, end_iso = timeutil.local_day_bounds_utc(day, day, zone)
        return (end_iso if is_end else start_iso), day.isoformat()
    stamp = timeutil.normalize(raw)
    return stamp, timeutil.parse(stamp).astimezone(zone).date().isoformat()


def day_end(value: str, *, tz_name: str = "") -> str:
    """The last second of a bare date in the user's zone; a full timestamp as it is."""
    raw = value.strip()
    if not _BARE_DATE_RE.match(raw):
        return timeutil.normalize(raw)
    day = timeutil.parse(raw).date()
    return timeutil.local_day_bounds_utc(day, day, timeutil.resolve_timezone(tz_name))[1]


def as_of_moment(value: str, *, tz_name: str = "") -> str:
    """The moment that recall `as_of` looks at, as a stored stamp.

    A bare date means the whole local day: what was known when it ended, or now while it is
    still going on. Its first second would hide everything saved during that day.
    """
    end = day_end(value, tz_name=tz_name)
    if not _BARE_DATE_RE.match(value.strip()):
        return end
    day = timeutil.parse(value).date()
    start, _ = timeutil.local_day_bounds_utc(day, day, timeutil.resolve_timezone(tz_name))
    now = timeutil.iso(timeutil.now())
    return now if start <= now <= end else end


_ZONE_SECONDS = 60.0
_zones: dict[tuple[str, str | None], tuple[float, tzinfo]] = {}


def _zone(tz_name: str) -> tzinfo:
    """`timeutil.resolve_timezone`, looked up once a minute: it reads the machine's own zone
    from the file system, and a recall asks for every fact it shows."""
    key = (tz_name, os.environ.get("TZ"))
    known = _zones.get(key)
    now = time.monotonic()
    if known is None or now - known[0] > _ZONE_SECONDS:
        known = _zones[key] = (now, timeutil.resolve_timezone(tz_name))
    return known[1]


def shown_date(valid_from: str, stated: object, *, tz_name: str = "") -> str:
    """The date shown for a fact: the one its source states, else the local day it was saved.

    A fact gets the UTC day as its `source.date`, which is yesterday for one saved at 06:30 in
    Jakarta. Only the shown date is converted: the stored one also orders facts. A stamp at
    exactly midnight UTC came from a date without a time and is that date everywhere.
    """
    day = valid_from[:10]
    if isinstance(stated, str) and stated and stated != day:
        return stated
    if not valid_from or valid_from.endswith("T00:00:00Z"):
        return day
    try:
        saved = timeutil.parse(valid_from)
        return saved.astimezone(_zone(tz_name)).date().isoformat()
    except (ValidationError, OverflowError):
        return day


def parse_between(between: Sequence[str], *, tz_name: str = "") -> DateWindow:
    """Validate and normalize a `[from, to]` date filter into a `DateWindow`."""
    items = list(between)
    if len(items) != 2:
        raise ValidationError("`between` must contain exactly two dates: [from, to].")
    zone = timeutil.resolve_timezone(tz_name)
    start_iso, start_date = _between_bound(items[0].strip(), zone, is_end=False)
    end_iso, end_date = _between_bound(items[1].strip(), zone, is_end=True)
    if start_iso > end_iso:
        raise ValidationError("`between` start date must be on or before end date.")
    return DateWindow(start_iso, end_iso, "", start_date, end_date)


_WEEKDAY_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:monday|senin)\b", re.IGNORECASE), 0),
    (re.compile(r"\b(?:tuesday|selasa)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(?:wednesday|rabu)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(?:thursday|kamis)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(?:friday|jumat|jum'at)\b", re.IGNORECASE), 4),
    (re.compile(r"\b(?:saturday|sabtu)\b", re.IGNORECASE), 5),
    (
        re.compile(
            r"\bsunday\b|\bhari\s+minggu\b|\bminggu\s+(?:pagi|siang|sore|malam)\b"
            r"|\bMinggu\b(?!\s+(?:lalu|ini|depan|ke|yang)\b)",
        ),
        6,
    ),
)

_ORDERING_QUESTION_RE = re.compile(
    r"\b(?:which\s+(?:came|happened)\s+first|before\s+or\s+after|what\s+order|chronological|"
    r"urutan|mana\s+yang\s+(?:lebih\s+)?(?:dulu|duluan)|lebih\s+(?:dulu|duluan)\s+mana|"
    r"sebelum\s+atau\s+sesudah)\b",
    re.IGNORECASE,
)
_RECENT_CUE_RE = re.compile(
    r"\b(?:latest|most\s+recent|newest|current|currently|terbaru|paling\s+baru|"
    r"saat\s+ini|sekarang|terkini)\b",
    re.IGNORECASE,
)
_EARLIEST_CUE_RE = re.compile(
    r"\b(?:originally|initial|initially|earliest|at\s+first|started\s+with|"
    r"pertama\s+kali|awal\s+mula|awalnya|mula-mula|semula|paling\s+awal)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TemporalHints:
    """Soft temporal cues extracted from a query (weekdays, recency/earliness intent)."""

    target_weekdays: frozenset[int] = frozenset()
    prefer_recent: bool = False
    prefer_earliest: bool = False


def parse_temporal_hints(query: str) -> TemporalHints:
    """Extract weekday filters and chronological bias hints from a bilingual query."""
    text = (query or "").strip()
    if not text:
        return TemporalHints()
    weekdays = frozenset(day for pattern, day in _WEEKDAY_PATTERNS if pattern.search(text))
    if _ORDERING_QUESTION_RE.search(text):
        return TemporalHints(target_weekdays=weekdays)
    recent = bool(_RECENT_CUE_RE.search(text))
    earliest = bool(_EARLIEST_CUE_RE.search(text))
    if recent and earliest:
        recent = earliest = False
    return TemporalHints(
        target_weekdays=weekdays,
        prefer_recent=recent,
        prefer_earliest=earliest,
    )


def _date_gap_days(target: date, start: date, end: date) -> int:
    if start <= target <= end:
        return 0
    if target < start:
        return (start - target).days
    return (target - end).days


def temporal_alignment_score(
    valid_from: str,
    mentioned_dates: Sequence[tuple[str, str]],
    *,
    window: DateWindow | None,
    hints: TemporalHints,
    reference: datetime,
    tz: tzinfo,
) -> float:
    """Bounded `[0.0, 1.0]` alignment score from date proximity, weekday match, and order cue."""
    if (
        window is None
        and not hints.target_weekdays
        and not hints.prefer_recent
        and not hints.prefer_earliest
    ):
        return 0.0

    try:
        vf_date = timeutil.parse(valid_from).astimezone(tz).date()
    except Exception:
        vf_date = reference.astimezone(tz).date()

    parsed_mentions: list[tuple[date, date]] = []
    for d_start, d_end in mentioned_dates:
        try:
            parsed_mentions.append((date.fromisoformat(d_start), date.fromisoformat(d_end)))
        except ValueError:
            continue

    score = 0.0
    if window is not None:
        try:
            w_s = date.fromisoformat(window.start_date)
            w_e = date.fromisoformat(window.end_date)
        except ValueError:
            w_s = w_e = vf_date
        best_gap = _date_gap_days(vf_date, w_s, w_e)
        for ms, me in parsed_mentions:
            if ms <= w_e and me >= w_s:
                best_gap = 0
                break
            gap = min(_date_gap_days(ms, w_s, w_e), _date_gap_days(me, w_s, w_e))
            best_gap = min(best_gap, gap)
        if best_gap == 0:
            score += 0.45
        elif best_gap <= 180:
            score += 0.30 * math.exp(-float(best_gap) / 45.0)

    if hints.target_weekdays:
        single_days = [ms for ms, me in parsed_mentions if ms == me]
        if any(day.weekday() in hints.target_weekdays for day in single_days):
            score += 0.35
        elif vf_date.weekday() in hints.target_weekdays:
            score += 0.20

    if hints.prefer_recent or hints.prefer_earliest:
        ref_date = reference.astimezone(tz).date()
        cand_dates = [ms for ms, _ in parsed_mentions] + [vf_date]
        anchor = min(cand_dates) if hints.prefer_earliest else max(cand_dates)
        age = max(0, (ref_date - anchor).days)
        if hints.prefer_recent:
            score += 0.20 * math.exp(-float(age) / 30.0)
        else:
            score += 0.20 * (1.0 - math.exp(-float(age) / 30.0))

    return min(1.0, score)
