"""A range of dates in a query is one window, not the first date it names."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from ingatan.search.dates import parse_query_date_window

REF = datetime(2024, 1, 8, 12, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("query", "start", "end", "rest"),
    [
        ("sales between August 11 and August 15 2023", "2023-08-11", "2023-08-15", "sales"),
        ("stok antara 11 Agustus dan 15 Agustus 2023", "2023-08-11", "2023-08-15", "stok"),
        ("notes from 3 to 7 May 2023", "2023-05-03", "2023-05-07", "notes"),
        ("rapat dari 3 Mei sampai 7 Mei 2023", "2023-05-03", "2023-05-07", "rapat"),
        ("rapat 3 Mei sampai dengan 7 Juni 2023", "2023-05-03", "2023-06-07", "rapat"),
        ("libur 28 Desember hingga 3 Januari", "2023-12-28", "2024-01-03", "libur"),
        ("libur 28 Des 2022 s/d 3 Jan 2023", "2022-12-28", "2023-01-03", "libur"),
        ("log from 2023-05-03 to 2023-05-07", "2023-05-03", "2023-05-07", "log"),
        ("omzet dari Mei sampai Juli 2023", "2023-05-01", "2023-07-31", "omzet"),
        ("omzet Nov 2022 sampai Feb 2023", "2022-11-01", "2023-02-28", "omzet"),
        ("rapat 3-7 Mei 2023", "2023-05-03", "2023-05-07", "rapat"),  # as before
    ],
)
def test_a_range(query: str, start: str, end: str, rest: str) -> None:
    window, remainder = parse_query_date_window(query, reference=REF, tz_name="UTC")
    assert window is not None
    assert (window.start_date, window.end_date, remainder) == (start, end, rest)


@pytest.mark.parametrize(
    ("query", "day"),
    [
        ("harga 3 Mei dan 7 Mei 2023", "2024-05-03"),  # two dates, not a range: the first one
        ("open 3 to 7 pm on 5 May 2023", "2023-05-05"),
        ("dari 7 Mei 2023 sampai 3 Mei 2023", "2023-05-07"),  # the wrong way round
    ],
)
def test_not_a_range(query: str, day: str) -> None:
    window, _ = parse_query_date_window(query, reference=REF, tz_name="UTC")
    assert window is not None and window.start_date == window.end_date == day


@pytest.mark.parametrize("query", ["from 3 to 7", "you may want to march on", "2 sampai 5 kg gula"])
def test_no_date_at_all(query: str) -> None:
    assert parse_query_date_window(query, reference=REF, tz_name="UTC") == (None, query)


def test_long_odd_queries_take_linear_time() -> None:
    started = time.perf_counter()
    for part in ("from 3 to ", "between 1 and ", "3 mei ", "1 ", "mei 2 , 2023 - "):
        parse_query_date_window((part * 1000)[:1000], reference=REF, tz_name="UTC")
    assert time.perf_counter() - started < 1
