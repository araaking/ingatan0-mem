from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from ingatan import timeutil
from ingatan.errors import ValidationError


def test_now_is_aware_utc() -> None:
    now = timeutil.now()
    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)


def test_iso_format_and_roundtrip() -> None:
    dt = datetime(2026, 11, 11, 9, 5, 7, 123456, tzinfo=timezone.utc)
    assert timeutil.iso(dt) == "2026-11-11T09:05:07Z"
    assert timeutil.parse("2026-11-11T09:05:07Z") == dt.replace(microsecond=0)


def test_iso_converts_other_zones_to_utc() -> None:
    wib = timezone(timedelta(hours=7))
    assert timeutil.iso(datetime(2026, 11, 11, 16, 0, 0, tzinfo=wib)) == "2026-11-11T09:00:00Z"


def test_parse_accepts_bare_date_and_normalize_gives_full_form() -> None:
    assert timeutil.parse("2026-12-01") == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert timeutil.normalize("2026-12-01") == "2026-12-01T00:00:00Z"
    assert timeutil.normalize("2026-12-01T10:00:00Z") == "2026-12-01T10:00:00Z"


def test_parse_rejects_garbage() -> None:
    with pytest.raises(ValidationError):
        timeutil.parse("minggu depan")


def test_set_now_freezes_and_none_unfreezes() -> None:
    timeutil.set_now(datetime(2030, 1, 2, 3, 4, 5))  # naive means UTC
    try:
        assert timeutil.iso(timeutil.now()) == "2030-01-02T03:04:05Z"
        assert timeutil.now() == timeutil.now()
    finally:
        timeutil.set_now(None)
    assert timeutil.now().year >= 2026


def test_frozen_clock_fixture_is_frozen_then_reset(frozen_clock: object) -> None:
    assert timeutil.iso(timeutil.now()) == "2026-11-11T09:00:00Z"


def test_clock_is_unfrozen_after_the_fixture_test() -> None:
    # Pytest runs tests in file order, so this follows the fixture test above.
    assert timeutil.iso(timeutil.now()) != "2026-11-11T09:00:00Z"


@pytest.mark.parametrize("name", ["/etc/passwd", "Asia", "../Asia/Jakarta"])
def test_malformed_zone_keys_are_a_validation_error(name: str) -> None:
    with pytest.raises(ValidationError, match="Unknown timezone"):
        timeutil.resolve_timezone(name)


def test_missing_zone_data_message_names_the_two_ways_out() -> None:
    with pytest.raises(ValidationError) as info:
        timeutil.resolve_timezone("Asia/Jakrta")
    assert "tzdata" in info.value.message
    assert "+07:00" in info.value.message


def test_early_years_sort_before_later_ones() -> None:
    assert timeutil.normalize("0999-05-01") == "0999-05-01T00:00:00Z"
    assert timeutil.normalize("0999-05-01") < timeutil.normalize("2026-01-01")


@pytest.mark.parametrize(
    "value",
    ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-05:00", "9999-12-31T23:59:59-14:00"],
)
def test_a_time_outside_the_calendar_is_bad_input_and_not_a_crash(value: str) -> None:
    with pytest.raises(ValidationError, match="is not a date"):
        timeutil.parse(value)


@pytest.mark.parametrize("hours", [7, -7])
def test_the_ends_of_the_calendar_are_usable_as_a_window(hours: int) -> None:
    zone = timezone(timedelta(hours=hours))
    start, end = timeutil.local_day_bounds_utc(date(1, 1, 1), date(9999, 12, 31), zone)
    assert start == ("0001-01-01T00:00:00Z" if hours > 0 else "0001-01-01T07:00:00Z")
    assert end == ("9999-12-31T16:59:59Z" if hours > 0 else "9999-12-31T23:59:59Z")
