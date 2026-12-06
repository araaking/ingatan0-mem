from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest
from benchmarks.fetch import SOURCES, fetch, sha256_of


def test_sources_are_the_documented_files() -> None:
    assert SOURCES["longmemeval-s"].size == 277_383_467
    assert SOURCES["longmemeval-oracle"].size == 15_388_478
    assert SOURCES["locomo"].size == 2_805_274
    assert SOURCES["locomo"].url.startswith(
        "https://raw.githubusercontent.com/snap-research/locomo/"
    )
    assert all(s.url.startswith("https://") for s in SOURCES.values())


def test_fetch_from_a_local_url(tmp_path: Path) -> None:
    origin = tmp_path / "origin.json"
    origin.write_bytes(b'[{"synthetic": true}]')
    out = io.StringIO()
    target = fetch("locomo", tmp_path / "data", url=origin.as_uri(), out=out)
    assert target == tmp_path / "data" / "locomo10.json"
    assert target.read_bytes() == origin.read_bytes()
    printed = out.getvalue().splitlines()
    assert printed[0] == f"url      {origin.as_uri()}"
    assert printed[1] == "expected 2,805,274 bytes"
    digest = hashlib.sha256(origin.read_bytes()).hexdigest()
    assert printed[-1] == f"sha256   {digest}"
    assert "(expected 2,805,274)" in printed[-2]
    assert sha256_of(target) == digest
    assert not list((tmp_path / "data").glob("*.part"))


def test_fetch_with_an_injected_opener(tmp_path: Path) -> None:
    seen: list[str] = []

    def opener(url: str) -> io.BytesIO:
        seen.append(url)
        return io.BytesIO(b"abc")

    out = io.StringIO()
    target = fetch("longmemeval-oracle", tmp_path, opener=opener, out=out)
    assert seen == [SOURCES["longmemeval-oracle"].url]
    assert target.read_bytes() == b"abc"
    assert "15,388,478" in out.getvalue()


def test_fetch_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        fetch("nope", tmp_path)
