"""Download a dataset file with the standard library. Nothing else in the harness does."""

from __future__ import annotations

import contextlib
import hashlib
import shutil
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

__all__ = ["DEFAULT_TIMEOUT", "SOURCES", "Source", "fetch", "sha256_of"]

DEFAULT_TIMEOUT = 60.0


@dataclass(frozen=True)
class Source:
    url: str
    size: int  # expected bytes
    filename: str
    sha256: str | None = None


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


def _open(url: str, *, timeout: float = DEFAULT_TIMEOUT) -> IO[bytes]:
    return urllib.request.urlopen(url, timeout=timeout)  # a fixed https URL, or file:// in tests


def fetch(
    name: str,
    dest: Path,
    *,
    url: str | None = None,
    opener: Opener | None = None,
    out: Any = None,
    timeout: float = DEFAULT_TIMEOUT,
    expected_sha256: str | None = None,
    strict_size: bool = False,
) -> Path:
    """Print the URL and expected size, download, verify optional digest/size, print sha256.

    `url` and `opener` exist so a test can fetch from a local file instead of the network.
    """
    source = SOURCES[name]
    stream = out if out is not None else sys.stdout
    address = url or source.url
    print(f"url      {address}", file=stream)
    print(f"expected {source.size:,} bytes", file=stream)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / source.filename
    partial = target.with_name(target.name + ".part")
    wanted_sha = (
        expected_sha256.strip().lower()
        if expected_sha256 is not None
        else (source.sha256.strip().lower() if source.sha256 else None)
    )
    try:
        response_cm = opener(address) if opener is not None else _open(address, timeout=timeout)
        with response_cm as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, 1 << 20)
        size = partial.stat().st_size
        if strict_size and size != source.size:
            raise ValueError(
                f"{source.filename}: size mismatch ({size:,} bytes received, "
                f"{source.size:,} expected)"
            )
        digest = sha256_of(partial)
        if wanted_sha is not None and digest != wanted_sha:
            raise ValueError(
                f"{source.filename}: sha256 mismatch (got {digest}, expected {wanted_sha})"
            )
        partial.replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink()
        raise
    note = "" if size == source.size else f" (expected {source.size:,})"
    print(f"saved    {target} ({size:,} bytes{note})", file=stream)
    print(f"sha256   {digest}", file=stream)
    return target
