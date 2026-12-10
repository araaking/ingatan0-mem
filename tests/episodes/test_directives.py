"""Chat directives: `episodes.directives.detect_directive` (pure, EN/ID)."""

from __future__ import annotations

import pytest

from ingatan.episodes import directives
from ingatan.episodes.directives import MAX_DIRECTIVE_CHARS, detect_directive

POSITIVE = [
    # (prompt, stored text, style)
    (
        "remember: toko-a ships with JNE on weekdays",
        "toko-a ships with JNE on weekdays",
        "remember",
    ),
    (
        "Remember that the courier for toko-b is SiCepat now",
        "the courier for toko-b is SiCepat now",
        "remember",
    ),
    (
        "please remember the warehouse closes at 17:00 on Fridays.",
        "the warehouse closes at 17:00 on Fridays",
        "remember",
    ),
    ("btw, remember: invoices go out on the 1st", "invoices go out on the 1st", "remember"),
    ("Ingat: ongkir toko-a Rp 15.000 per paket", "ongkir toko-a Rp 15.000 per paket", "remember"),
    ("ingat bahwa Budi pegang gudang toko-b", "Budi pegang gudang toko-b", "remember"),
    ("Ingat ya, harga kopi naik jadi Rp 18.000 ya", "harga kopi naik jadi Rp 18.000", "remember"),
    ("tolong ingat supplier kopi ganti ke toko-b", "supplier kopi ganti ke toko-b", "remember"),
    ("Catat: stok gula minimal 20 kg!", "stok gula minimal 20 kg", "remember"),
    ("catat bahwa laporan dikirim tiap Senin pagi", "laporan dikirim tiap Senin pagi", "remember"),
    ("tolong catat harga teh Rp 12.000, ok", "harga teh Rp 12.000", "remember"),
    ("eh tolong ingat nomor resi dicek dua kali", "nomor resi dicek dua kali", "remember"),
    ("catat: .env tidak boleh masuk git", ".env tidak boleh masuk git", "remember"),
    ("From now on reply to Budi in Indonesian.", "From now on reply to Budi in Indonesian", "rule"),
    ("always use sync_report.py for the weekly report", None, "rule"),
    ("Never ship to toko-b on Sundays!", "Never ship to toko-b on Sundays", "rule"),
    ("please always answer in English", "Always answer in English", "rule"),
    (
        "mulai sekarang semua harga pakai rupiah ya",
        "Mulai sekarang semua harga pakai rupiah",
        "rule",
    ),
    (
        "mulai hari ini laporan stok dikirim jam 9",
        "Mulai hari ini laporan stok dikirim jam 9",
        "rule",
    ),
    (
        "selalu cek stok sebelum konfirmasi pesanan",
        "Selalu cek stok sebelum konfirmasi pesanan",
        "rule",
    ),
    ("jangan pernah kirim paket tanpa resi", "Jangan pernah kirim paket tanpa resi", "rule"),
    (
        "  ALWAYS   double-check the invoice number  ",
        "ALWAYS double-check the invoice number",
        "rule",
    ),
]


@pytest.mark.parametrize(("prompt", "expected", "style"), POSITIVE)
def test_directive_is_recognised(prompt: str, expected: str | None, style: str) -> None:
    found = detect_directive(prompt)
    assert found is not None, prompt
    assert found.style == style
    if expected is None:  # the rule as written, first letter capitalised
        expected = prompt.strip()[0].upper() + prompt.strip()[1:]
    assert found.text == expected
    assert found.trigger in (directives.REMEMBER_TRIGGERS + directives.RULE_TRIGGERS)


NEGATIVE = [
    # questions
    "remember: what is the courier fee for toko-a?",
    "Should we always ship toko-b orders with JNE?",
    "ingat gak harga kopi berapa kemarin",
    "ingat nggak supplier gula yang lama",
    "ingat ga Budi bilang apa soal stok",
    "tolong ingat tidak boleh kirim hari Minggu",
    "masih ingat supplier yang dulu itu",
    "do you remember what Budi said about stock",
    "remember when we moved the warehouse to toko-b",
    # forget-style: never acted on
    "lupakan harga lama kopi Rp 15.000",
    "remember: forget the old price, it is Rp 20.000 now",
    "tolong hapus memori soal supplier lama",
    "never forget to attach the invoice for toko-a",
    # not triggers
    "never mind, let's continue with the refactor",
    "jangan lupa cek stok gula hari ini",
    "Catat harga kopi untuk toko-a di sheet",
    "ingat yang kemarin kita bahas soal toko-a",
    "ingat gaji karyawan dibayar tiap tanggal 25",
    "Always-on display is required for the kiosk",
    "Can you add a test for the always flag in the parser",
    "fix the bug, then remember: tests must pass",
    # complaints and remarks after a frequency word, questions without "?"
    "selalu error pas jalanin test di folder ini",
    "selalu gagal build-nya kenapa ya",
    "always getting a timeout when I run the evals",
    "never seen this error before, can you check",
    "jangan pernah kepikiran sih bakal secepat ini",
    "why does the build always fail on toko-a",
    "gimana caranya selalu pakai rupiah di laporan",
    # "catat" naming where to write is a task
    "tolong catat hasil meeting tadi ke notes.md",
    "catat: harga kopi toko-a di sheet",
    "tolong catat ringkasan rapat ke dokumen proyekku",
    "catat bahwa laporan mingguan ditulis di laporan.xlsx",
    "tolong catat ringkasannya di laporan.xlsx",
    # too few words after the trigger
    "remember: ok",
    "always reply",
    "catat: harga naik",
    "tolong ingat ya",
    # too long, or more than one line
    "always " + "check the stock of every product " * 10,
    "remember: the courier for toko-a is JNE\nand the one for toko-b is SiCepat",
    # empty
    "",
    "   ",
]


@pytest.mark.parametrize("prompt", NEGATIVE)
def test_non_directive_is_ignored(prompt: str) -> None:
    assert detect_directive(prompt) is None


def test_length_limit_is_on_the_stripped_prompt() -> None:
    base = "always check the stock before confirming an order"
    fits = base + " x" * ((MAX_DIRECTIVE_CHARS - len(base)) // 2)
    assert len(fits) <= MAX_DIRECTIVE_CHARS
    assert detect_directive("   " + fits + "   \n") is not None
    assert detect_directive(fits + " tambahan" * 5) is None


def test_blank_lines_around_a_single_line_are_fine() -> None:
    found = detect_directive("\n\n  remember: toko-a closes at 16:00 on Saturdays  \n\n")
    assert found is not None
    assert found.text == "toko-a closes at 16:00 on Saturdays"


@pytest.mark.parametrize(
    ("prompt", "tentative"),
    [
        ("always use sync_report.py for the weekly report", True),
        ("selalu cek stok sebelum konfirmasi pesanan", True),
        ("btw always use sync_report.py for the weekly report", True),
        ("eh selalu cek stok sebelum konfirmasi pesanan", True),
        ("jangan pernah kirim paket tanpa resi", True),
        ("always bring the delivery receipt to toko-a", True),
        ("never ping Budi after 21:00 on weekdays", True),
        ("Never ship to toko-b on Sundays!", True),
        ("please always answer in English", False),
        ("tolong selalu cek stok sebelum kirim", False),
        ("btw please always answer in English", False),
        ("From now on reply to Budi in Indonesian.", False),
        ("mulai sekarang semua harga pakai rupiah ya", False),
        ("mulai hari ini laporan stok dikirim jam 9", False),
        ("remember: toko-a ships with JNE on weekdays", False),
        ("tolong catat harga teh Rp 12.000, ok", False),
        ("Ingat ya, harga kopi naik jadi Rp 18.000 ya", False),
    ],
)
def test_tentative_marks_a_bare_frequency_rule(prompt: str, tentative: bool) -> None:
    found = detect_directive(prompt)
    assert found is not None, prompt
    assert found.tentative is tentative


def test_ingat_is_not_catat_family_so_a_destination_does_not_exclude_it() -> None:
    found = detect_directive("ingat bahwa laporan toko-a ada di sheet mingguan")
    assert found is not None
    assert found.text == "laporan toko-a ada di sheet mingguan"
    assert found.style == "remember"


def test_ing_base_verbs_are_rules_but_ing_states_are_not() -> None:
    for prompt in (
        "always bring the delivery receipt to toko-a",
        "never ping Budi after 21:00 on weekdays",
    ):
        found = detect_directive(prompt)
        assert found is not None and found.style == "rule"
    assert detect_directive("always getting a timeout when I run the evals") is None


def test_catat_with_a_domain_is_still_a_fact() -> None:
    found = detect_directive("catat: domain toko-a pindah ke toko-a.com")
    assert found is not None
    assert (found.style, found.text) == ("remember", "domain toko-a pindah ke toko-a.com")


def test_catat_without_a_destination_is_still_recognised() -> None:
    found = detect_directive("catat: harga kopi toko-a ke Bandung Rp 18.000")
    assert found is not None and found.text == "harga kopi toko-a ke Bandung Rp 18.000"


def test_question_state_and_tentative_lists_have_the_documented_entries() -> None:
    assert {"why", "how come", "can you", "could you", "would you", "will you"} <= set(
        directives.QUESTION_WORDS
    )
    assert {
        "kenapa",
        "mengapa",
        "gimana",
        "bagaimana",
        "apakah",
        "kok",
        "bisakah",
        "bisa gak",
        "bisa nggak",
        "bisa ga",
    } <= set(directives.QUESTION_WORDS)
    assert {"error", "gagal", "muncul", "crash", "kena", "lemot", "lambat", "kepikiran"} <= set(
        directives.STATE_WORDS
    )
    assert {"begini", "begitu", "gini", "gitu"} <= set(directives.STATE_WORDS)
    assert {"been", "seen", "had", "got", "gotten", "heard"} <= set(directives.STATE_WORDS)
    assert set(directives.TENTATIVE_TRIGGERS) == {"always ", "never ", "selalu ", "jangan pernah "}
    assert set(directives.TENTATIVE_TRIGGERS) <= set(directives.RULE_TRIGGERS)


def test_trigger_lists_have_the_documented_entries() -> None:
    assert "jangan lupa" not in directives.REMEMBER_TRIGGERS + directives.RULE_TRIGGERS
    assert set(directives.FORGET_PHRASES) == {"lupakan", "hapus memori", "forget"}
    assert {"tolong", "please", "btw", "eh"} == set(directives.FILLER_PREFIXES)
