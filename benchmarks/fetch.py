"""Download a dataset file with the standard library. Nothing else in the harness does."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

__all__ = ["SOURCES", "Source", "fetch", "sha256_of"]


@dataclass(frozen=True)
class Source:
    url: str
    size: int  # expected bytes
    filename: str


SOURCES = {
    "longmemeval-s": Source(
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
        "longmemeval_s_cleaned.json",
        277_383_467,
        "longmemeval_s_cleaned.json",
    ),
    "longmemeval-oracle": Source(
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
        "longmemeval_oracle.json",
        15_388_478,
        "longmemeval_oracle.json",
    ),
    "locomo": Source(
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        2_805_274,
        "locomo10.json",
    ),
}

Opener = Callable[[str], IO[bytes]]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _open(url: str) -> IO[bytes]:
    return urllib.request.urlopen(url)  # a fixed https URL, or file:// in tests


def fetch(
    name: str,
    dest: Path,
    *,
    url: str | None = None,
    opener: Opener | None = None,
    out: Any = None,
) -> Path:
    """Print the URL and expected size, download, print the sha256. `url` and `opener`
    exist so a test can fetch from a local file instead of the network."""
    source = SOURCES[name]
    stream = out if out is not None else sys.stdout
    address = url or source.url
    print(f"url      {address}", file=stream)
    print(f"expected {source.size:,} bytes", file=stream)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / source.filename
    partial = target.with_name(target.name + ".part")
    with (opener or _open)(address) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)
    partial.replace(target)
    size = target.stat().st_size
    note = "" if size == source.size else f" (expected {source.size:,})"
    print(f"saved    {target} ({size:,} bytes{note})", file=stream)
    print(f"sha256   {sha256_of(target)}", file=stream)
    return target
