from __future__ import annotations

import time
from pathlib import Path

import pytest

from ingatan.redact import MARKER, redact

HERE = Path(__file__).parent


def _lines(name: str) -> list[str]:
    text = (HERE / name).read_text(encoding="utf-8")
    return [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


# "{}" in the corpus splits the fake keys so secret scanners do not flag the file.
SECRET_CASES = [ln.replace("{}", "").split("\t") for ln in _lines("corpus_secrets.txt")]
PLAIN_CASES = _lines("corpus_plain.txt")


def test_marker_is_documented_literal() -> None:
    assert MARKER == "[redacted]"


def test_corpora_are_not_empty() -> None:
    assert len(SECRET_CASES) >= 30
    assert len(PLAIN_CASES) >= 25
    assert all(len(case) == 2 and case[1] for case in SECRET_CASES)


@pytest.mark.parametrize(("text", "secret"), SECRET_CASES)
def test_every_secret_in_the_corpus_is_redacted(text: str, secret: str) -> None:
    # The corpus writes a newline as a literal backslash-n (see its header).
    text = text.replace("\\n", "\n")
    result = redact(text)
    assert result != text
    assert MARKER in result
    assert secret.replace("\\n", "\n") not in result


@pytest.mark.parametrize("text", PLAIN_CASES)
def test_ordinary_text_is_untouched(text: str) -> None:
    assert redact(text) == text


def test_assignment_keeps_the_key_name() -> None:
    assert redact("password=hunter2") == f"password={MARKER}"
    assert redact("kata sandi: rahasia") == f"kata sandi: {MARKER}"
    assert redact('{"api_key": "abc"}') == '{"api_key": ' + MARKER + "}"


def test_bearer_keeps_the_word() -> None:
    assert redact("Authorization: Bearer abcDEF1234567890xyz") == f"Authorization: Bearer {MARKER}"


def test_pem_block_is_replaced_whole() -> None:
    pem = "before\n-----BEGIN PRIVATE KEY-----\nAAAA\nBBBB\n-----END PRIVATE KEY-----\nafter"
    assert redact(pem) == f"before\n{MARKER}\nafter"


def test_redact_is_idempotent_and_handles_empty() -> None:
    once = redact("token=abc123 and sk-Ab12Cd34Ef56Gh78Ij90Kl12")
    assert redact(once) == once
    assert redact("") == ""


def test_password_assignment_does_not_swallow_the_next_line() -> None:
    assert redact("Password:\nLangkah berikutnya") == "Password:\nLangkah berikutnya"


def test_indonesian_unicode_survives_around_a_secret() -> None:
    result = redact("Bu Sári bilang ‘kata sandi: rahasia’ ✓")
    assert "Bu Sári bilang ‘kata sandi: " in result
    assert "rahasia" not in result


def test_space_separator_and_indonesian_keys() -> None:
    assert "hunter2" not in redact("password hunter2")
    assert "abcd12345" not in redact("kunci server saya: abcd12345")
    assert "123456" not in redact("pin ATM 123456")
    assert "884211" not in redact("kode akses 884211")
    assert "efgh" not in redact("api-key: abcd efgh")
    # Ordinary prose must survive.
    assert redact("Token listrik habis jam sembilan") == "Token listrik habis jam sembilan"
    assert redact("secret santa untuk acara toko") == "secret santa untuk acara toko"
    assert redact("Password manager yang dipakai tim") == "Password manager yang dipakai tim"
    assert redact("Kode gudang 77") == "Kode gudang 77"
    assert redact("Kata kunci pencarian: kopi, susu") == "Kata kunci pencarian: kopi, susu"


def test_url_password_keeps_scheme_user_and_host() -> None:
    assert (
        redact("DB: postgres://app:S3cret9@db.example.com:5432/toko")
        == f"DB: postgres://app:{MARKER}@db.example.com:5432/toko"
    )
    # A port followed by a path with an @ in it is not a password.
    assert redact("http://localhost:8080/admin@toko") == "http://localhost:8080/admin@toko"


def test_basic_auth_keeps_the_scheme_name() -> None:
    assert redact("Authorization: Basic YWRtaW46cGFzczEyMw==") == f"Authorization: Basic {MARKER}"


def test_a_comma_followed_by_a_space_still_ends_the_value() -> None:
    assert redact("password: abc1, user: budi") == f"password: {MARKER}, user: budi"
    assert redact('{"pin": 1234,"nama":"Budi"}') == '{"pin": ' + MARKER + ',"nama":"Budi"}'


def test_short_key_words_only_count_as_their_own_word() -> None:
    assert redact("db_pin=5521") == f"db_pin={MARKER}"
    assert redact("atmPin: 5521") == f"atmPin: {MARKER}"
    assert redact("Spin 2000 rpm") == "Spin 2000 rpm"
    assert redact("kode akses 884211") == f"kode akses {MARKER}"
    assert redact("Kode pos 40115") == "Kode pos 40115"
    assert redact("Day pass: Rp50.000") == "Day pass: Rp50.000"
    assert redact("pass: Kopi123") == f"pass: {MARKER}"


# Before the fix, the three key=value patterns let a lazy `[\w.-]*?` reach the key word
# from every word start of a long `a.b.c...` run, which made redaction quadratic: 8,000
# characters took about 8 seconds and froze an HTTP server holding the GIL.
ADVERSARIAL = [
    "a." * 6000,
    ".".join(["10"] * 4000),
    "x-" * 6000,
    "kunci a: " * 1500,
    "pin " * 3000,
    "password " * 1500,
    "a://b:" * 2000,
    "Bearer a" * 1500,
    "\npass:" * 2000,
    "sk-" * 20000,
    "xai-" * 20000,
    "a://b:" + "x@" * 20000,
    "Cookie: " * 5000,
    "SECRET_KEY_" * 5000,
    # A JWT start after every `-`, and a PEM header after every line with no END line.
    "eyJaaaaa-" * 20000,
    "-----BEGIN PRIVATE KEY-----\n" * 5000,
    "eyJaaaaa.eyJ" + "bbbbb-eyJ" * 20000,
]


def test_redaction_is_linear_on_adversarial_text() -> None:
    started = time.perf_counter()
    for text in ADVERSARIAL:
        redact(text)
    # Linear redaction costs about 2.5 microseconds per character (about 2 s for all the cases
    # above on a busy machine); the quadratic shapes took many seconds each.
    assert time.perf_counter() - started < 5.0
