"""Pure-stdlib extraction of date mentions from fact text for `fact_dates` (F8).

Kept under `ingatan.db` so both `db.migrate` (backfill of pre-0011 rows) and `search.dates`
can share the exact same extraction rules without violating module layering.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone, tzinfo

from ingatan import timeutil

__all__ = ["MONTH_MAP", "extract_fact_dates"]

MONTH_MAP: dict[str, int] = {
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
_MONTH_ALT = "|".join(sorted(MONTH_MAP, key=len, reverse=True))

_ISO_DATE = re.compile(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:\s*[-–]\s*(\d{{1,2}}))?\s+({_MONTH_ALT})\b(?:\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(?:\s*[-–]\s*(\d{{1,2}}))?\b(?:,?\s+(20\d{{2}}))?",
    re.IGNORECASE,
)
_MONTH_YEAR = re.compile(rf"\b({_MONTH_ALT})\s+(20\d{{2}})\b", re.IGNORECASE)
_QUARTER = re.compile(r"\b(?:q|kuartal\s*)([1-4])\s*(20\d{2})\b", re.IGNORECASE)
# A week number needs a year: a bare `W32` (a jeans size) or `minggu ke-3` is not a date.
_ISO_WEEK = re.compile(
    r"\b(?:(?:w(\d{1,2})|minggu\s+(?:ke[- ]?)?(\d{1,2}))\s+(20\d{2})|(20\d{2})-?w(\d{1,2}))\b",
    re.IGNORECASE,
)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def _quarter_bounds(year: int, q: int) -> tuple[date, date]:
    start_m = (q - 1) * 3 + 1
    end_m = start_m + 2
    return date(year, start_m, 1), date(year, end_m, calendar.monthrange(year, end_m)[1])


def _iso_week_bounds(year: int, week: int) -> tuple[date, date] | None:
    if not 1 <= week <= 53:
        return None
    try:
        monday = date.fromisocalendar(year, week, 1)
    except ValueError:
        return None
    return monday, monday + timedelta(days=6)


def extract_fact_dates(
    text: str,
    reference: datetime | None = None,
    tz: tzinfo | None = None,
) -> list[tuple[str, str]]:
    """Return deduplicated calendar-date `(d_start, d_end)` spans (`YYYY-MM-DD`) in `text`.

    A date mentioned in a text is a calendar date with no zone. `tz` (defaulting to the
    machine local zone when omitted) and `reference` only decide the year of a mention
    that has none.
    """
    if not text:
        return []
    zone = tz if tz is not None else timeutil.resolve_timezone("")
    ref_utc = reference if reference is not None else timeutil.now()
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    ref_local = ref_utc.astimezone(zone)
    ref_year = ref_local.year

    spans: list[tuple[date, date]] = []
    used_ranges: list[tuple[int, int]] = []

    def _overlaps_used(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_ranges)

    # 1. ISO dates: YYYY-MM-DD or YYYY/MM/DD
    for m in _ISO_DATE.finditer(text):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            spans.append((d, d))
            used_ranges.append(m.span())

    # 2. Day Month [Year] (e.g. "12 Nov", "10-12 Nov 2026")
    for m in _DAY_MONTH.finditer(text):
        if _overlaps_used(*m.span()):
            continue
        d1 = int(m.group(1))
        d2 = int(m.group(2)) if m.group(2) else d1
        month = MONTH_MAP[m.group(3).casefold()]
        year = int(m.group(4)) if m.group(4) else ref_year
        start_d = _safe_date(year, month, d1)
        end_d = _safe_date(year, month, d2)
        if start_d is not None and end_d is not None and start_d <= end_d:
            spans.append((start_d, end_d))
            used_ranges.append(m.span())

    # 3. Month Day [Year] (e.g. "Nov 12, 2026")
    for m in _MONTH_DAY.finditer(text):
        if _overlaps_used(*m.span()):
            continue
        month = MONTH_MAP[m.group(1).casefold()]
        d1 = int(m.group(2))
        d2 = int(m.group(3)) if m.group(3) else d1
        year = int(m.group(4)) if m.group(4) else ref_year
        start_d = _safe_date(year, month, d1)
        end_d = _safe_date(year, month, d2)
        if start_d is not None and end_d is not None and start_d <= end_d:
            spans.append((start_d, end_d))
            used_ranges.append(m.span())

    # 4. Month Year (e.g. "November 2026") — only if not already consumed by day-month.
    for m in _MONTH_YEAR.finditer(text):
        if _overlaps_used(*m.span()):
            continue
        month = MONTH_MAP[m.group(1).casefold()]
        year = int(m.group(2))
        spans.append(_month_bounds(year, month))
        used_ranges.append(m.span())

    # 5. Quarter + Year (e.g. "Q3 2026", "kuartal 2 2026")
    for m in _QUARTER.finditer(text):
        if _overlaps_used(*m.span()):
            continue
        spans.append(_quarter_bounds(int(m.group(2)), int(m.group(1))))
        used_ranges.append(m.span())

    # 6. ISO week with a year (e.g. "W47 2026", "2026-W47", "minggu ke-47 2026")
    for m in _ISO_WEEK.finditer(text):
        if _overlaps_used(*m.span()):
            continue
        week = int(m.group(1) or m.group(2) or m.group(5))
        year = int(m.group(3) or m.group(4))
        bounds = _iso_week_bounds(year, week)
        if bounds is not None:
            spans.append(bounds)
            used_ranges.append(m.span())

    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for start_d, end_d in spans:
        pair = (start_d.isoformat(), end_d.isoformat())
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out
