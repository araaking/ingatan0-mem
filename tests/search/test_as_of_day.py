"""`recall(as_of=<date>)` means the whole local day, not its first second in UTC."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from ingatan import facts, search, timeutil
from ingatan.errors import ValidationError
from ingatan.mcp.formatters import _recall_text
from ingatan.search.dates import as_of_moment, shown_date


@pytest.fixture(autouse=True)
def _utc(ctx):
    """The machine's own zone must not decide what a day is here."""
    ctx.scope = replace(ctx.scope, timezone="UTC")


@pytest.fixture
def clock():
    def at(text: str) -> None:
        timeutil.set_now(datetime.fromisoformat(text).replace(tzinfo=timezone.utc))

    yield at
    timeutil.set_now(None)


def test_a_fact_saved_today_is_found_as_of_today(ctx, clock) -> None:
    clock("2026-12-25T03:00:00")
    saved = facts.remember(ctx, "Harga paket kopi susu Rp 18.000", tier="business").fact_id
    clock("2026-12-25T05:00:00")
    found = search.recall(ctx, "harga paket kopi", as_of="2026-12-25", touch=False)
    assert [h.id for h in found.facts] == [saved]
    assert not search.recall(ctx, "harga paket kopi", as_of="2026-12-24", touch=False).facts


def test_as_of_a_past_day_shows_what_held_when_it_ended(ctx, clock) -> None:
    clock("2026-12-20T03:00:00")
    old = facts.remember(ctx, "Harga paket kopi susu Rp 18.000", tier="business").fact_id
    assert old
    clock("2026-12-21T03:00:00")
    new = facts.remember(ctx, "Harga paket kopi susu Rp 20.000", tier="business").fact_id
    assert new
    facts.supersede(ctx, old, new)
    clock("2026-12-25T03:00:00")
    for day, wanted in (("2026-12-20", old), ("2026-12-21", new), ("2026-12-22", new)):
        found = search.recall(ctx, "harga paket kopi", as_of=day, touch=False)
        assert [h.id for h in found.facts] == [wanted], day


@pytest.mark.parametrize(
    ("value", "zone", "wanted"),
    [
        ("2026-12-20", "Asia/Jakarta", "2026-12-20T16:59:59Z"),
        ("2026-12-20", "UTC", "2026-12-20T23:59:59Z"),
        ("2026-12-20", "America/Los_Angeles", "2026-12-21T07:59:59Z"),
        ("2026-12-25", "UTC", "2026-12-25T05:00:00Z"),  # today: now
        ("2026-12-26", "UTC", "2026-12-26T23:59:59Z"),
        ("2026-12-20T08:30:00+07:00", "UTC", "2026-12-20T01:30:00Z"),  # a time is taken as it is
    ],
)
def test_as_of_moment(clock, value, zone, wanted) -> None:
    clock("2026-12-25T05:00:00")
    assert as_of_moment(value, tz_name=zone) == wanted


def test_as_of_refuses_a_date_that_does_not_exist() -> None:
    with pytest.raises(ValidationError):
        as_of_moment("2026-02-30", tz_name="UTC")


def test_nothing_found_in_the_past_is_not_reported_as_never_stored(ctx, clock) -> None:
    clock("2026-12-25T03:00:00")
    facts.remember(ctx, "Harga paket kopi susu Rp 18.000", tier="business")
    now = search.recall(ctx, "kulkas", gap_words=True, touch=False)
    past = search.recall(ctx, "kopi", as_of="2026-12-01", gap_words=True, touch=False)
    assert now.unmatched == ("kulkas",)
    assert past.facts == [] and past.unmatched == ()


@pytest.mark.parametrize(
    ("valid_from", "stated", "zone", "wanted"),
    [
        ("2026-12-24T23:30:00Z", "2026-12-24", "Asia/Jakarta", "2026-12-25"),
        ("2026-12-25T01:00:00Z", "2026-12-25", "America/Los_Angeles", "2026-12-24"),
        ("2026-12-24T23:30:00Z", None, "UTC", "2026-12-24"),
        ("2026-12-24T23:30:00Z", "2025-01-31", "Asia/Jakarta", "2025-01-31"),  # an import says so
        ("2026-12-25T00:00:00Z", "2026-12-25", "America/Los_Angeles", "2026-12-25"),  # a date
    ],
)
def test_shown_date(valid_from, stated, zone, wanted) -> None:
    assert shown_date(valid_from, stated, tz_name=zone) == wanted


def test_a_fact_saved_early_in_the_morning_shows_the_local_day(ctx, clock) -> None:
    ctx.scope = replace(ctx.scope, timezone="Asia/Jakarta")
    clock("2026-12-24T23:30:00")  # 06:30 in Jakarta on the 25th
    facts.remember(ctx, "Rapat vendor kemasan hari ini jam 10", tier="business")
    hit = search.recall(ctx, "rapat vendor", touch=False).facts[0]
    assert hit.date == "2026-12-25"
    assert "recorded" not in _recall_text("rapat vendor", search.recall(ctx, "rapat vendor"), False)
