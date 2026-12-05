"""The JWT and PEM patterns give the same redactions as before and stay linear."""

from __future__ import annotations

import re

from ingatan.redact import MARKER, redact

_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"
_HEADER = "-----BEGIN PRIVATE KEY-----"
_END = "-----END PRIVATE KEY-----"
_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"


def test_a_jwt_is_redacted_after_a_hyphen_and_inside_a_run() -> None:
    assert redact(f"token-{_JWT} fin") == f"token-{MARKER} fin"
    # The match begins at the last `eyJ` that follows a `-`; the stub before it stays.
    assert redact(f"x eyJaaaaa-{_JWT} fin") == f"x eyJaaaaa-{MARKER} fin"


def test_a_jwt_with_a_very_long_header_is_redacted_whole() -> None:
    long_header = "eyJ" + "a" * 3000
    token = f"{long_header}.eyJzdWIiOiIxIn0.c2lnbmF0dXJl"
    assert redact(f"Authorization {token} end") == f"Authorization {MARKER} end"


def test_a_jwt_directly_after_a_hyphen_is_redacted() -> None:
    assert redact(f"session-{_JWT}") == f"session-{MARKER}"


def test_the_adversarial_jwt_shapes_are_handled() -> None:
    assert redact("eyJaaaaa-" * 20000) == "eyJaaaaa-" * 20000
    leading_dot = "eyJaaaaa.eyJ" + "bbbbb-eyJ" * 20000
    assert redact(leading_dot) == leading_dot
    assert redact(leading_dot + f" {_JWT}").endswith(f"{MARKER}")


def test_a_long_run_of_jwt_starts_does_not_hide_the_real_token() -> None:
    result = redact("eyJaaaaa-" * 20000 + _JWT + " end")
    assert result.endswith(f"{MARKER} end")
    assert "dBjftJeZ4CVPmB92K27uhbUJU1p1r" not in result


def test_repeated_headers_without_an_end_line_are_left_alone() -> None:
    text = (_HEADER + "\n") * 5000 + "tail"
    assert redact(text) == text


def test_a_cut_off_block_after_many_headers_is_still_redacted() -> None:
    text = "intro\n" + (_HEADER + "\n") * 3000 + _HEADER + "\n" + _BODY + "\nmore"
    assert redact(text) == "intro\n" + (_HEADER + "\n") * 3000 + MARKER


def test_a_block_with_its_end_line_keeps_the_text_around_it() -> None:
    text = f"a\n{_HEADER}\n{_BODY}\n{_END}\nb"
    assert redact(text) == f"a\n{MARKER}\nb"
    # Two blocks and the text between them.
    two = f"{_HEADER}\n{_BODY}\n{_END} mid {_HEADER}\n{_BODY}\n{_END}"
    assert redact(two) == f"{MARKER} mid {MARKER}"


def test_a_sentence_naming_the_header_does_not_lose_the_rest() -> None:
    text = f"Baris {_HEADER} adalah awal blok. Sisanya tetap ada."
    assert redact(text) == text
    assert re.search("Sisanya tetap ada", redact(text))
