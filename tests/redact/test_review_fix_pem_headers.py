"""Truncated key blocks with armor headers are still redacted."""

from __future__ import annotations

import time

from ingatan.redact import MARKER, redact

_B64 = "lQOYBF0abcdefghijklmnop1234567890"


def test_truncated_pgp_with_version_header_is_redacted() -> None:
    text = f"x\n-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG v2\n\n{_B64}\n"
    out = redact(text)
    assert _B64 not in out and MARKER in out


def test_truncated_rsa_with_proc_type_and_dek_info_is_redacted() -> None:
    text = (
        "-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n"
        f"DEK-Info: AES-128-CBC,0123456789ABCDEF\n\n{_B64}\nmore"
    )
    out = redact(text)
    assert _B64 not in out and MARKER in out


def test_truncated_plain_block_is_redacted() -> None:
    assert _B64 not in redact(f"-----BEGIN PRIVATE KEY-----\n{_B64}")


def test_a_sentence_naming_the_header_keeps_the_rest() -> None:
    text = "Kunci diawali -----BEGIN PRIVATE KEY----- lalu baris base64."
    assert redact(text) == text


def test_many_header_lines_are_linear() -> None:
    text = "-----BEGIN PRIVATE KEY-----\n" + "A-B: " + "x" * 10 + "\n" * 1 + "Ab: c\n" * 20000
    start = time.perf_counter()
    redact(text)
    assert time.perf_counter() - start < 1.0
