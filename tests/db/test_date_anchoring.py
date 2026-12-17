"""Tests for bilingual relative-date extraction, anchoring, and future-bounds normalization."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ingatan import timeutil
from ingatan.db._dates import (
    anchor_relative_dates,
    extract_fact_dates,
    normalize_future_temporal_bounds,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Kemarin Budi deploy sync_report.py.", [("2026-05-09", "2026-05-09")]),
        ("Yesterday Budi deployed sync_report.py.", [("2026-05-09", "2026-05-09")]),
        ("Kemarin lusa server staging direset.", [("2026-05-08", "2026-05-08")]),
        ("Day before yesterday the cache was cleared.", [("2026-05-08", "2026-05-08")]),
        ("Hari ini audit dimulai.", [("2026-05-10", "2026-05-10")]),
        ("Today the audit begins.", [("2026-05-10", "2026-05-10")]),
        ("Besok tarif baru berlaku.", [("2026-05-11", "2026-05-11")]),
        ("Tomorrow the new rate applies.", [("2026-05-11", "2026-05-11")]),
        ("Lusa pengiriman berangkat.", [("2026-05-12", "2026-05-12")]),
        ("Day after tomorrow we ship.", [("2026-05-12", "2026-05-12")]),
        ("Migrasi selesai 3 hari lalu.", [("2026-05-07", "2026-05-07")]),
        ("Migration finished 3 days ago.", [("2026-05-07", "2026-05-07")]),
        ("Server diupdate 2 weeks ago.", [("2026-04-26", "2026-04-26")]),
        ("Laporan dikirim 2 minggu yang lalu.", [("2026-04-26", "2026-04-26")]),
        # 2026-05-10 is Sunday -> previous ISO week is Mon 2026-04-27..Sun 2026-05-03
        ("Rapat diadakan minggu lalu.", [("2026-04-27", "2026-05-03")]),
        ("Meeting happened last week.", [("2026-04-27", "2026-05-03")]),
        # Next ISO week from Sunday 2026-05-10 is Mon 2026-05-11..Sun 2026-05-17
        ("Audit dijadwalkan minggu depan.", [("2026-05-11", "2026-05-17")]),
        ("Audit is scheduled next week.", [("2026-05-11", "2026-05-17")]),
        ("Promo berlangsung last month.", [("2026-04-01", "2026-04-30")]),
        ("Tarif berubah bulan lalu.", [("2026-04-01", "2026-04-30")]),
        ("Ekspansi dimulai bulan depan.", [("2026-06-01", "2026-06-30")]),
        ("Launch is next month.", [("2026-06-01", "2026-06-30")]),
    ],
)
def test_extract_fact_dates_resolves_bilingual_relative_dates(
    text: str, expected: list[tuple[str, str]]
) -> None:
    ref = datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc)
    assert extract_fact_dates(text, reference=ref, tz=timezone.utc) == expected


def test_extract_fact_dates_respects_duration_caps() -> None:
    ref = datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc)
    assert extract_fact_dates("Terjadi 4000 hari lalu.", reference=ref, tz=timezone.utc) == []
    assert extract_fact_dates("Terjadi 600 minggu lalu.", reference=ref, tz=timezone.utc) == []


def test_anchor_relative_dates_appends_skips_present_and_is_idempotent() -> None:
    ref = datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc)

    anchored = anchor_relative_dates(
        "Kemarin Budi deploy sync_report.py.", reference=ref, tz=timezone.utc
    )
    assert anchored == "Kemarin Budi deploy sync_report.py. [ref:2026-05-09]"
    # Idempotent on second pass.
    assert anchor_relative_dates(anchored, reference=ref, tz=timezone.utc) == anchored

    # Skips when ISO date already present in text.
    already = "Kemarin (2026-05-09) Budi deploy sync_report.py."
    assert anchor_relative_dates(already, reference=ref, tz=timezone.utc) == already

    # Multi-day span and cap at 2 anchors; remains idempotent even with >2 relative cues.
    multi = "Kemarin mulai, hari ini uji, besok rilis, lusa evaluasi."
    once = anchor_relative_dates(multi, reference=ref, tz=timezone.utc)
    assert once == f"{multi} [ref:2026-05-09, 2026-05-10]"
    assert anchor_relative_dates(once, reference=ref, tz=timezone.utc) == once


def test_normalize_future_temporal_bounds() -> None:
    ref = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)
    future = "2026-12-01T00:00:00Z"
    past = "2026-11-01T00:00:00Z"

    # Future valid_from + future-assertion cue clamps to reference.
    assert normalize_future_temporal_bounds(
        "Mulai bulan depan tarif ekspedisi naik menjadi Rp 20.000 per kg.",
        valid_from=future,
        reference=ref,
    ) == timeutil.iso(ref)
    assert normalize_future_temporal_bounds(
        "Team plans to migrate database next month.",
        valid_from=future,
        reference=ref,
    ) == timeutil.iso(ref)

    # Without future cue, future valid_from stays untouched.
    assert (
        normalize_future_temporal_bounds(
            "Tarif ekspedisi Rp 20.000 per kg.", valid_from=future, reference=ref
        )
        == future
    )

    # Already-past valid_from or None stays untouched even with future cue.
    assert (
        normalize_future_temporal_bounds(
            "Mulai bulan depan tarif naik.", valid_from=past, reference=ref
        )
        == past
    )
    assert (
        normalize_future_temporal_bounds(
            "Mulai bulan depan tarif naik.", valid_from=None, reference=ref
        )
        is None
    )
