"""The admission gate: trivial turns never reach the model, and are not lost either."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import episodes, extract
from ingatan.extract import admission, llm
from ingatan.scope import Context, LlmConfig

Invoke = Callable[..., Result]

TRIVIAL = [
    "",
    "   ",
    "ok",
    "Oke!",
    "okeee",
    "sip",
    "sipp mantap",
    "thx",
    "Thanks!",
    "thank you",
    "makasih",
    "Terima kasih",
    "lanjut",
    "gas",
    "mantap",
    "halo",
    "Hi!",
    "selamat pagi",
    "ya",
    "wkwk",
    "👍",
    "Apa itu sitemap?",
    "how does it work?",
    "kenapa begitu",
    "bisa dibantu",
    "Is the staging db the one we should migrate first",
    "boleh tanya?",
]
WORTH_KEEPING = [
    "Remember that the shop closes on Sundays",
    "always reply in Bahasa Indonesia",
    "never refund without a receipt",
    "From now on use the staging bucket",
    "I prefer short answers",
    "ingat, toko tutup hari Minggu",
    "selalu balas pakai bahasa Indonesia",
    "jangan kirim barang tanpa konfirmasi",
    "mulai sekarang pakai gudang b",
    "saya lebih suka laporan singkat",
    "keputusan kita: toko-a tetap buka",
    "kita pakai kurir lokal",
    "deadline laporan besok",
    "ongkir 15.000",
    "stok 20",
    "meeting 2026-03-05",
    "Tidak, maksud saya toko-b",
    "No, I meant the other supplier",
    "Toko-a mengantar gula pasir tiap Senin dan memakai kurir lokal.",
    "x" * (admission.LONG_CHARS + 1),
    "Do not use npm in this repo, use pnpm instead",
    "Di proyek ini deploy lewat Vercel, bukan Netlify",
    "bisa pakai JNE atau SiCepat untuk toko-a",
    "Don't deploy toko-a on Fridays",
    "Don’t deploy toko-a on Fridays",
    "kita wajib backup sebelum migrasi",
    (
        "Database toko-a sudah saya pindah ke Postgres minggu lalu, "
        "tolong cek konfigurasinya sudah benar?"
    ),
]


@pytest.mark.parametrize("text", TRIVIAL)
def test_trivial_user_turns_are_rejected(text: str) -> None:
    assert not admission.admit(text, "Baik, saya catat: ongkir Bandung Rp 15.000 per kg.")


@pytest.mark.parametrize("text", WORTH_KEEPING)
def test_turns_with_something_durable_are_admitted(text: str) -> None:
    assert admission.admit(text, "ok")


def test_a_long_reply_does_not_admit_a_trivial_user_turn() -> None:
    assert not admission.admit("ok", "x" * 5000)


def test_a_lone_digit_is_not_enough() -> None:
    assert not admission.admit("1", "")
    assert admission.admit("ok 1", "") is True


def test_a_durable_cue_wins_over_a_question() -> None:
    assert admission.admit("Should we always use the staging bucket?", "")


# ---- extract_pending ---------------------------------------------------------------------

FACT = "Ongkir ke Bandung Rp 15.000 per kg."


@pytest.fixture
def ctx(make_ctx: Any) -> Context:
    context: Context = make_ctx()
    object.__setattr__(
        context,
        "scope",
        dataclasses.replace(context.scope, llm=LlmConfig(provider="ollama", model="local-model")),
    )
    return context


def _model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []

    def chat(_cfg: Any, _system: str, user: str) -> str:
        asked.append(user)
        return json.dumps({"facts": []})

    monkeypatch.setattr(llm, "chat", chat)
    return asked


def _status(ctx: Context, episode: int) -> str:
    row = ctx.business.execute("SELECT status FROM episodes WHERE id = ?", (episode,)).fetchone()
    return str(row["status"])


def test_skipped_episodes_are_not_sent_are_marked_handled_and_are_counted(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch)
    hello = episodes.record(ctx, "halo", "Halo! Ada yang bisa dibantu?")
    thanks = episodes.record(ctx, "makasih", "Sama-sama.")
    useful = episodes.record(ctx, "Ongkir ke Bandung sekarang Rp 15.000 per kg.", "Dicatat.")
    report = extract.extract_pending(ctx)
    assert (report.episodes_read, report.episodes_skipped) == (1, 2)
    assert len(asked) == 1 and "15.000" in asked[0] and "halo" not in asked[0]
    assert [_status(ctx, e) for e in (hello, thanks, useful)] == ["processed"] * 3
    # Nothing was deleted: the turns can still be found.
    found = episodes.find(ctx, hello)
    assert found is not None and found.user_text == "halo"
    # And they are not offered again.
    assert extract.extract_pending(ctx).episodes_skipped == 0


def test_a_run_of_trivial_turns_does_not_use_up_the_limit(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch)
    for _ in range(3):
        episodes.record(ctx, "ok", "Baik.")
    episodes.record(ctx, "Ongkir ke Bandung sekarang Rp 15.000 per kg.", "Dicatat.")
    report = extract.extract_pending(ctx, limit=2)
    assert (report.episodes_read, report.episodes_skipped, len(asked)) == (1, 3, 1)


def test_admit_all_sends_every_pending_episode(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model(monkeypatch)
    episode = episodes.record(ctx, "halo", "Halo!")
    report = extract.extract_pending(ctx, admit_all=True)
    assert (report.episodes_read, report.episodes_skipped, len(asked)) == (1, 0, 1)
    assert _status(ctx, episode) == "processed"


def test_a_dry_run_counts_but_marks_nothing(ctx: Context, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _model(monkeypatch)
    episode = episodes.record(ctx, "thx", "Sama-sama.")
    report = extract.extract_pending(ctx, dry_run=True)
    assert (report.episodes_read, report.episodes_skipped, asked) == (0, 1, [])
    assert _status(ctx, episode) == "pending"


def test_the_extract_command_shows_the_count_and_all_sends_them(
    cli_ctx: Context, monkeypatch: pytest.MonkeyPatch, invoke: Invoke
) -> None:
    monkeypatch.setenv("INGATAN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("INGATAN_LLM_MODEL", "local-model")
    asked = _model(monkeypatch)
    episodes.record(cli_ctx, "halo", "Halo!")
    result = invoke("extract")
    assert result.exit_code == 0, result.output
    assert "1 trivial episode(s) skipped" in result.output and asked == []
    episodes.record(cli_ctx, "sip", "Baik.")
    result = invoke("extract", "--all")
    assert result.exit_code == 0, result.output
    assert "Read 1 episode(s)" in result.output and len(asked) == 1
