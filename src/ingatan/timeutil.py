"""The only source of time. Tests and evals freeze it with `set_now`."""

from __future__ import annotations

import os
import re
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ingatan.errors import ValidationError

_OFFSET_RE = re.compile(r"^(?:UTC)?([+-])(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE)
# Fixed-offset fallback when the OS/Python build lacks the `tzdata` package (common on Windows).
_FIXED_ZONES: dict[str, int] = {
    "utc": 0,
    "gmt": 0,
    "z": 0,
    "etc/utc": 0,
    "etc/gmt": 0,
    "wib": 7 * 60,
    "wita": 8 * 60,
    "wit": 9 * 60,
    "asia/jakarta": 7 * 60,
    "asia/pontianak": 7 * 60,
    "asia/bangkok": 7 * 60,
    "asia/ho_chi_minh": 7 * 60,
    "asia/makassar": 8 * 60,
    "asia/singapore": 8 * 60,
    "asia/kuala_lumpur": 8 * 60,
    "asia/shanghai": 8 * 60,
    "asia/hong_kong": 8 * 60,
    "asia/manila": 8 * 60,
    "asia/jayapura": 9 * 60,
    "asia/tokyo": 9 * 60,
    "asia/seoul": 9 * 60,
}

_frozen: datetime | None = None


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def now() -> datetime:
    """Current time, timezone-aware, UTC."""
    if _frozen is not None:
        return _frozen
    return datetime.now(timezone.utc)


def set_now(dt: datetime | None) -> None:
    """Freeze the clock at `dt` (naive values are taken as UTC). `None` unfreezes."""
    global _frozen
    _frozen = None if dt is None else _as_utc(dt)


def iso(dt: datetime) -> str:
    """`YYYY-MM-DDTHH:MM:SSZ`. These strings sort correctly as text."""
    # Not `strftime`: its `%Y` writes the year 999 with three digits, which sorts after 2026.
    return _as_utc(dt).replace(tzinfo=None).isoformat(timespec="seconds") + "Z"


def parse(value: str) -> datetime:
    """Parse a date (`YYYY-MM-DD`) or an ISO timestamp. A bare date means 00:00:00 UTC."""
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return _as_utc(datetime.fromisoformat(text))
    except (ValueError, OverflowError):  # an offset can push year 1 or 9999 out of range
        raise ValidationError(
            f"'{value}' is not a date. Use YYYY-MM-DD or a full ISO timestamp."
        ) from None


def normalize(value: str) -> str:
    """Turn a date or ISO timestamp into the stored full form."""
    return iso(parse(value))


def _zone_name_from_path(path: str) -> str | None:
    marker = "zoneinfo/"
    idx = path.rfind(marker)
    if idx < 0:
        return None
    return path[idx + len(marker) :] or None


def _real_local_zone() -> tzinfo | None:
    """The machine's IANA zone (TZ, else the /etc/localtime link), so DST rules apply."""
    candidates: list[str] = []
    env = os.environ.get("TZ", "").strip().lstrip(":")
    if env:
        candidates.append(env)
    try:
        name = _zone_name_from_path(os.path.realpath("/etc/localtime"))
    except OSError:
        name = None
    if name:
        candidates.append(name)
    for candidate in candidates:
        try:
            return ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            continue
    return None


def resolve_timezone(name: str = "") -> tzinfo:
    """Resolve an IANA name, fixed offset (`+07:00`, `UTC+7`), or machine local zone."""
    cleaned = (name or "").strip()
    if not cleaned or cleaned.casefold() == "local":
        zone = _real_local_zone()
        if zone is not None:
            return zone
        local_tz = datetime.now().astimezone().tzinfo
        return local_tz if local_tz is not None else timezone.utc
    if cleaned.casefold() in ("utc", "z", "gmt"):
        return timezone.utc
    match = _OFFSET_RE.match(cleaned)
    if match:
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        minutes = int(match.group(3) or "0")
        if hours > 23 or minutes > 59:
            raise ValidationError(f"Invalid timezone offset '{name}'.")
        return timezone(timedelta(minutes=sign * (hours * 60 + minutes)))
    try:
        return ZoneInfo(cleaned)
    except ZoneInfoNotFoundError:
        offset_min = _FIXED_ZONES.get(cleaned.casefold())
        if offset_min is not None:
            return timezone(timedelta(minutes=offset_min))
        raise ValidationError(
            f"Unknown timezone '{name}'. Check the spelling, or zone data may be missing on "
            "this machine (Windows has no system zone database). Install the `tzdata` "
            "package, or use a fixed offset such as +07:00."
        ) from None
    except (ValueError, OSError):  # malformed keys: an absolute path, a directory such as "Asia"
        raise ValidationError(
            f"Unknown timezone '{name}'. Use an IANA name (e.g. Asia/Jakarta, UTC) "
            "or a fixed offset such as +07:00."
        ) from None


def local_day_bounds_utc(start_day: date, end_day: date, tz: tzinfo) -> tuple[str, str]:
    """Convert inclusive local calendar dates `[start_day, end_day]` into UTC ISO bounds.

    The first and the last day of the calendar can lie partly outside it in UTC: the bound is
    then the end of the calendar.
    """
    start_dt = datetime.combine(start_day, time(0, 0, 0), tzinfo=tz)
    # `fold=1` selects the later occurrence if `end_day` falls back across 23:00-23:59.
    end_dt = datetime.combine(end_day, time(23, 59, 59), tzinfo=tz).replace(fold=1)
    return _iso_in_calendar(start_dt), _iso_in_calendar(end_dt)


def _iso_in_calendar(dt: datetime) -> str:
    try:
        return iso(dt)
    except OverflowError:
        edge = datetime.min if dt.year == 1 else datetime.max
        return iso(edge.replace(tzinfo=timezone.utc))
