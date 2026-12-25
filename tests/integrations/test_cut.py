"""A secret that lies across the place where a long text is cut is redacted all the same."""

from __future__ import annotations

import base64
import random
import time

import pytest

from ingatan.integrations._cut import redacted_end, redacted_start

_RNG = random.Random(4)
_BODY = base64.b64encode(bytes(_RNG.randrange(256) for _ in range(2400))).decode()
_LINES = "\n".join(_BODY[i : i + 64] for i in range(0, len(_BODY), 64))
KEY = f"-----BEGIN RSA PRIVATE KEY-----\n{_LINES}\n-----END RSA PRIVATE KEY-----"
_SAFE = _BODY.replace("+", "-").replace("/", "_").replace("=", "")
TOKEN = f"eyJhbGciOiJSUzI1NiJ9.eyJzdWIi{_SAFE[:2500]}.{_SAFE[2500:3000]}"
SECRETS = {"key": KEY, "jwt": TOKEN, "api": f"API_KEY={_SAFE[:900]}"}


def _leaked(result: str, secret: str) -> list[str]:
    """Pieces of 12 characters of the secret that are still there."""
    pieces = (secret[i : i + 12] for i in range(0, len(secret) - 12))
    return [piece for piece in pieces if piece in result and "-----" not in piece]


@pytest.mark.parametrize(
    "secret", [KEY, TOKEN, f"API_KEY={_SAFE[:900]}"], ids=["key", "jwt", "api"]
)
@pytest.mark.parametrize("inside", [1, 40, 400, 1200, 1900])
def test_a_secret_across_the_cut_is_redacted(secret: str, inside: int) -> None:
    keep = 2000
    before = ("Baris biasa. " * 300)[: keep - inside - 1] + "\n"
    head = redacted_start(f"{before}{secret}\nselesai " + "z " * 3000, keep)
    assert head.startswith("Baris biasa.") and len(head) <= keep
    assert _leaked(head, secret) == []
    after = "\n" + (" baris biasa." * 300)[: keep - inside - 1]
    tail = redacted_end("a " * 3000 + f"\n{secret}{after}", keep)
    assert tail.endswith(after[-20:]) and len(tail) <= keep
    assert _leaked(tail, secret) == []


def test_text_without_a_secret_is_only_cut() -> None:
    text = "".join(f"baris {n}\n" for n in range(2000))
    assert redacted_start(text, 100) == text[:100]
    assert redacted_end(text, 100) == text[-100:]
    assert redacted_start("pendek", 100) == redacted_end("pendek", 100) == "pendek"
    assert redacted_end("", 100) == ""


@pytest.mark.parametrize(
    "text", ["a" * 5_000_000, "ab cd\n" * 900_000, "-----BEGIN " * 500_000, _BODY * 1500]
)
def test_a_text_of_megabytes_costs_little(text: str) -> None:
    started = time.perf_counter()
    redacted_start(text, 2000)
    redacted_end(text, 2000)
    assert time.perf_counter() - started < 1.0
