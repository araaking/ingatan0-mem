"""Tests for F9: user correction detection in captured episodes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ingatan import brief, db, episodes
from ingatan.episodes import CORRECTION_SIGNAL, detect_signal
from ingatan.extract import prompt
from ingatan.scope import Context


@pytest.mark.parametrize(
    "text",
    [
        "Bukan begitu, harganya Rp 15.000 bukan Rp 20.000.",
        "Itu salah, jadwal kirim sekarang hari Selasa.",
        "Keliru, nama gudangnya Gudang Timur.",
        "Maksud saya paket kopi arabika 250g.",
        "Yang benar batas retur 7 hari kerja.",
        "Tidak, bukan begitu cara hitungnya.",
        "Oke terima kasih. Eh, yang benar ongkir ke Bandung Rp 18.000.",
        "No, that's wrong, the price is 15.",
        "That is wrong — the deadline moved to Friday.",
        "No, I meant the Surabaya warehouse.",
        "Actually it's closed on Mondays.",
        "Correction: minimum order is 5 boxes.",
    ],
)
def test_correction_positives(text: str) -> None:
    assert detect_signal(text) == CORRECTION_SIGNAL


@pytest.mark.parametrize(
    "text",
    [
        "Salah satu pemasok terbaik kita adalah Koperasi Gayo.",
        "Tidak salah kalau kita stok lebih banyak minggu ini.",
        "Kalau tidak salah cabang Bandung buka jam 9.",
        "Bukan masalah, nanti kita kirim besok pagi.",
        "Tidak keliru memilih bahan arabika untuk menu ini.",
        "Halo, tolong cek stok kopi hari ini.",
        "We discussed the wrong turn on the delivery route yesterday.",
        "Actually, could you summarize the Q3 sales report?",
    ],
)
def test_correction_negatives_have_no_false_positives(text: str) -> None:
    assert detect_signal(text) is None


def test_correction_episodes_are_offered_first_and_brief_shows_hint(ctx: Context) -> None:
    ep_talk1 = episodes.record(ctx, "Halo, apa kabar?", "Baik, ada yang bisa dibantu?")
    ep_talk2 = episodes.record(ctx, "Tolong cek laporan kemarin.", "Baik, sedang dicek.")
    ep_corr = episodes.record(
        ctx,
        "Bukan begitu, harga kopi arabika sekarang Rp 120.000.",
        "Baik, dicatat Rp 120.000.",
    )

    pending = episodes.pending(ctx, limit=5)
    assert [e.id for e in pending] == [ep_corr, ep_talk1, ep_talk2]
    assert pending[0].signal == CORRECTION_SIGNAL
    assert pending[1].signal is None

    text = brief.build(ctx)
    assert "the user corrected something here" in text
    assert text.index(f"### Episode {ep_corr}") < text.index(f"### Episode {ep_talk1}")

    msg = prompt.user_message(
        pending[0].user_text, pending[0].assistant_text, signal=pending[0].signal
    )
    assert prompt.CORRECTION_HINT in msg
    plain_msg = prompt.user_message(
        pending[1].user_text, pending[1].assistant_text, signal=pending[1].signal
    )
    assert prompt.CORRECTION_HINT not in plain_msg


def test_pre_migration_episode_row_reads_as_no_signal(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    path = ingatan_home / "tokoku.db"
    migrations = [m for m in db.load_migrations() if m.version <= 11]
    raw = sqlite3.connect(str(path), isolation_level=None)
    raw.row_factory = sqlite3.Row
    try:
        db.migrate(raw, migrations)
        raw.execute(
            "INSERT INTO episodes (agent, session, user_text, assistant_text, created_at, status) "
            "VALUES ('claude-a', 's1', 'Halo', 'Hai', '2026-11-11T09:00:00Z', 'pending')"
        )
    finally:
        raw.close()

    upgraded = db.connect(path)
    try:
        row = upgraded.execute("SELECT * FROM episodes").fetchone()
        assert row["signal"] is None
    finally:
        upgraded.close()
