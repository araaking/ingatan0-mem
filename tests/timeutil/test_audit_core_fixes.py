"""Regression tests for timeutil DST fold handling."""

from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from ingatan.timeutil import local_day_bounds_utc


def test_local_day_bounds_utc_uses_fold_1_for_end_of_day() -> None:
    # America/Sao_Paulo fell back on 2018-02-18 00:00 (-02 -> -03),
    # repeating 2018-02-17 23:00-23:59.
    try:
        tz = ZoneInfo("America/Sao_Paulo")
    except ZoneInfoNotFoundError:
        pytest.skip("no zone data")
    day = date(2018, 2, 17)
    start_iso, end_iso = local_day_bounds_utc(day, day, tz)
    # Start of 2018-02-17 in -02:00 is 02:00:00Z.
    assert start_iso == "2018-02-17T02:00:00Z"
    # Second (later, fold=1) 23:59:59 is in -03:00 -> 2018-02-18T02:59:59Z (not 01:59:59Z).
    expected_end = datetime(2018, 2, 17, 23, 59, 59, tzinfo=tz, fold=1).astimezone(timezone.utc)
    assert end_iso == expected_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert end_iso == "2018-02-18T02:59:59Z"
