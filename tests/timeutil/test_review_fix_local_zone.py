"""The default zone follows real DST rules, not today's fixed offset."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ingatan import timeutil


def test_tz_env_gives_a_dst_aware_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        ZoneInfo("America/New_York")
    except Exception:
        pytest.skip("no zone data")
    monkeypatch.setenv("TZ", "America/New_York")
    tz = timeutil.resolve_timezone("")
    assert (
        datetime(2026, 1, 15, 12, tzinfo=tz).utcoffset()
        != datetime(2026, 7, 15, 12, tzinfo=tz).utcoffset()
    )


def test_localtime_symlink_name_is_parsed() -> None:
    assert timeutil._zone_name_from_path("/usr/share/zoneinfo/Europe/Berlin") == "Europe/Berlin"
    assert timeutil._zone_name_from_path("/var/db/timezone/zoneinfo/Asia/Tokyo") == "Asia/Tokyo"
    assert timeutil._zone_name_from_path("/etc/foo") is None


def test_invalid_tz_falls_back_to_a_tzinfo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Not/AZone")
    assert timeutil.resolve_timezone("") is not None
