"""Facts for the same day in different years are distinct snapshots."""

from __future__ import annotations

from ingatan.search.stopwords import distinct_dated_snapshots


def test_same_day_in_different_years_is_distinct() -> None:
    assert distinct_dated_snapshots(
        "Omzet harian 12 Nov 2025: Rp 1.000.000", "Omzet harian 12 Nov 2026: Rp 1.200.000"
    )
    assert distinct_dated_snapshots("Omzet harian 2025-11-12: 10", "Omzet harian 2026-11-12: 12")


def test_yearless_day_matches_the_same_day_with_a_year() -> None:
    assert not distinct_dated_snapshots("Omzet harian 12 Nov: 10", "Omzet harian 12 Nov 2026: 12")
