"""Facet extraction stays fast on runs of whitespace or punctuation."""

from __future__ import annotations

import time

import pytest

from ingatan.search.facets import extract_query_facets


@pytest.mark.parametrize(
    "query",
    [
        "harga" + " " * 990 + "toko",
        "harga" + "?" * 2000 + "toko",
        "harga" + " ?" * 1000 + "x",
        "between" + " " * 1500 + "toko",
        "a vs " + " " * 1500 + "b",
    ],
)
def test_pathological_queries_are_fast(query: str) -> None:
    start = time.perf_counter()
    extract_query_facets(query)
    assert time.perf_counter() - start < 0.2


def test_trailing_boilerplate_is_still_stripped() -> None:
    assert extract_query_facets("Toko A vs Toko B came first?") == ["Toko A", "Toko B"]
