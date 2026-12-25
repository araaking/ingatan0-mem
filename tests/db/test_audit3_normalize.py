"""`normalize_fact_text` keeps its exact result (stored `text_key` values depend on it), apart
from composing letters first (see `tests/facts/test_unicode_forms.py`), and no longer
backtracks on a long run of punctuation."""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata

from ingatan.db import fact_text_key, normalize_fact_text

_OLD_WHITESPACE = re.compile(r"\s+")
_OLD_TRAILING = re.compile(r"[.!?,;:\s]+$")


def _old(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return _OLD_TRAILING.sub("", _OLD_WHITESPACE.sub(" ", text).strip()).casefold()


# Every kind of space `\s` matches, ASCII and Unicode, plus look-alikes it does not.
_SPACES = [
    " ", "\t", "\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x1f", "\x85",
    "\xa0", " ", " ", " ", " ", " ", " ", " ",
    " ", "　", "​", "﻿", "᠎",
]  # fmt: skip
_PIECES = [*_SPACES, ".", "!", "?", ",", ";", ":", "…", "。", "a", "Z", "5", "-", "<", "ß", "İ"]


def test_the_result_is_identical_to_the_regex_version_on_generated_strings() -> None:
    rng = random.Random(20260101)
    cases = ["", ".", " ", "...", " . ; ! ", " . ", "x.", "x .", ".x", "a .\n"]
    cases += _SPACES + [c * 5 for c in _SPACES]
    for _ in range(20000):
        cases.append("".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 14))))
    for text in cases:
        assert normalize_fact_text(text) == _old(text), repr(text)


def test_every_character_is_treated_like_the_regex_treated_it() -> None:
    for code in range(0x110000):
        if 0xD800 <= code <= 0xDFFF:
            continue
        char = chr(code)
        text = f"ab{char}"
        assert normalize_fact_text(text) == _old(text), hex(code)
        text = f"ab{char}{char}.{char}"
        assert normalize_fact_text(text) == _old(text), hex(code)


def test_a_long_run_of_punctuation_is_handled() -> None:
    assert normalize_fact_text("." * 7999 + "x") == "." * 7999 + "x"
    assert normalize_fact_text("x" + "." * 7999) == "x"
    assert normalize_fact_text("." * 8000) == ""
    assert normalize_fact_text(". " * 4000 + "x") == ". " * 4000 + "x"
    assert normalize_fact_text("x" + ". " * 4000) == "x"


def test_the_text_key_of_a_known_text_is_unchanged() -> None:
    assert fact_text_key("Harga kopi 50 ribu.") == fact_text_key("harga  KOPI 50 ribu")
    assert (
        fact_text_key("Harga kopi 50 ribu!!")
        == hashlib.sha256(b"harga kopi 50 ribu").hexdigest()[:32]
    )
