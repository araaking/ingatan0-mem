from __future__ import annotations

from ingatan import extract
from ingatan.scope import Context


def _insert(ctx: Context, text: str) -> None:
    ctx.business.execute(
        "INSERT INTO notes (path, heading, text, file_hash, created_at) VALUES "
        "('/docs/ongkir.md', 'Toko B > Ongkir', ?, 'h', '2026-11-11T09:00:00Z')",
        (text,),
    )
    ctx.business.commit()


def test_a_huge_section_is_cut_and_the_prompt_says_so(ctx: Context) -> None:
    _insert(ctx, "Tarif Rp 15.000. " + "x" * (extract.MAX_NOTE_CHARS * 20))
    [reading] = extract._note_readings(ctx, 10, None)  # pyright: ignore[reportPrivateUsage]
    assert "Tarif Rp 15.000." in reading.message
    assert len(reading.message) < extract.MAX_NOTE_CHARS + 600
    assert "was cut" in reading.message
    assert len(reading.stated_text) < extract.MAX_NOTE_CHARS + 100


def test_a_short_section_is_sent_whole(ctx: Context) -> None:
    _insert(ctx, "Tarif Rp 15.000 per kg.")
    [reading] = extract._note_readings(ctx, 10, None)  # pyright: ignore[reportPrivateUsage]
    assert "was cut" not in reading.message
    assert "Tarif Rp 15.000 per kg." in reading.message


def test_a_secret_at_the_cut_is_not_sent_half_removed(ctx: Context) -> None:
    key = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34"
    pad = "a" * (extract.MAX_NOTE_CHARS - 10)
    _insert(ctx, pad + " " + key + " tail")
    [reading] = extract._note_readings(ctx, 10, None)  # pyright: ignore[reportPrivateUsage]
    assert "sk-Ab12" not in reading.message
