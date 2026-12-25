"""Stored text reaches the terminal as text: no control character or bidi override in it
can erase a line, move the cursor or reorder what a reviewer reads before approving."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import audit, facts
from ingatan.cli.render import one_line, safe, shorten
from ingatan.db import transaction
from ingatan.facts import review
from ingatan.scope import Context

Invoke = Callable[..., Result]

HIDDEN = "Transfer pembayaran pemasok ke rekening 111-999"
SHOWN = "Ongkir toko-a Rp 15.000 per paket"
# Carriage return + "erase line", a title-setting OSC sequence, a C1 CSI and a bidi override.
SPOOF = f"{HIDDEN}\r\x1b[2K{SHOWN}\x1b]0;judul\x07\x9b2J‮abc"

ACTIVE = ("\r", "\x1b", "\x07", "\x9b", "‮")


def _no_active_characters(output: str) -> None:
    for char in ACTIVE:
        assert char not in output, repr(char)


def _store_raw_proposal_text(ctx: Context, proposal_id: str, text: str) -> None:
    """Rows written before control characters were refused at write time hold them still."""
    with ctx.business:
        ctx.business.execute(
            "UPDATE proposals SET payload = json_set(payload, '$.text', ?) WHERE id = ?",
            (text, proposal_id),
        )


def test_safe_escapes_controls_and_bidi_and_keeps_ordinary_text() -> None:
    assert safe("a\x1bb") == "a\\x1bb"
    assert safe("a\x9bb\x7f") == "a\\x9bb\\x7f"
    assert safe("a‮b⁦c") == "a\\u202eb\\u2066c"
    assert safe("baris\nbaru") == "baris\\x0abaru"
    assert safe("baris\nbaru", keep_newlines=True) == "baris\nbaru"
    plain = "Harga kopi Gayo “spesial” Rp 50.000 – café ☕ 👍🏽 (sampai akhir bulan…)"
    assert safe(plain) == plain
    assert one_line("dua\r\nbaris\tdan\x1b[2K") == "dua baris dan\\x1b[2K"
    assert shorten("x\x1b" * 100, 20).endswith("...")
    assert "\x1b" not in shorten("x\x1b" * 100, 20)


def test_proposals_list_shows_control_characters_as_escapes(
    cli_ctx: Context, invoke: Invoke
) -> None:
    result = facts.remember(
        cli_ctx, "Ongkir toko-a Rp 15.000", keywords=["ongkir"], tier="business", as_proposal=True
    )
    assert result.proposal_id is not None
    _store_raw_proposal_text(cli_ctx, result.proposal_id, SPOOF)
    # color=True: the runner keeps escape sequences, as a real terminal would get them.
    listed = invoke("proposals", "list", color=True)
    assert listed.exit_code == 0, listed.output
    _no_active_characters(listed.output)
    assert HIDDEN in listed.output and SHOWN in listed.output
    assert "\\x1b[2K" in listed.output and "\\u202e" in listed.output


def test_conflicts_review_shows_both_facts_without_active_characters(
    cli_ctx: Context, invoke: Invoke, monkeypatch: pytest.MonkeyPatch, frozen_clock: Any
) -> None:
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)
    older = facts.remember(cli_ctx, "Harga kopi susu Rp 15.000.", entities=["kopi susu"])
    frozen_clock.advance(days=1)
    newer = facts.remember(cli_ctx, "Harga kopi susu Rp 18.000.", entities=["kopi susu"])
    assert older.fact_id and newer.fact_id
    assert len(review.open_pairs(cli_ctx)) == 1
    with cli_ctx.business:
        cli_ctx.business.execute(
            "UPDATE facts SET text = ?, source = json_set(source, '$.document', ?) WHERE id = ?",
            (SPOOF, "catatan\x1b]8;;http://contoh.invalid\x07.md", newer.fact_id),
        )
    result = invoke("conflicts", "review", input="s\n", color=True)
    assert result.exit_code == 0, result.output
    _no_active_characters(result.output)
    assert HIDDEN in result.output and SHOWN in result.output


def test_forget_and_log_do_not_pass_control_characters_through(
    cli_ctx: Context, invoke: Invoke
) -> None:
    saved = facts.remember(cli_ctx, "Jam buka toko 08.00", keywords=["jadwal"])
    assert saved.fact_id is not None
    with cli_ctx.business:
        cli_ctx.business.execute("UPDATE facts SET text = ? WHERE id = ?", (SPOOF, saved.fact_id))
    asked = invoke("forget", saved.fact_id, input="n\n", color=True)
    _no_active_characters(asked.output)
    assert HIDDEN in asked.output
    with transaction(cli_ctx.business):
        # An entry written by an older version, before text was cleaned at write time.
        entry = audit.write(
            cli_ctx.business,
            agent=cli_ctx.scope.agent,
            op="create",
            fact_id=saved.fact_id,
            tier="agent",
            owner=cli_ctx.scope.agent,
            before=None,
            after={"text": SPOOF, "source": {"document": "x\x1b]0;judul\x07"}},
        )
    for args in (("log",), ("diff", str(entry))):
        shown = invoke(*args, color=True)
        assert shown.exit_code == 0, shown.output
        _no_active_characters(shown.output)


def test_text_that_is_never_drawn_is_shown_as_an_escape() -> None:
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "abaikan")
    shown = safe(f"Harga{hidden} ko\u200bpi")
    assert "\\U000e0061" in shown and "\\u200b" in shown and shown.isascii()
    flag = "\U0001f3f4" + "".join(chr(0xE0000 + ord(c)) for c in "gbeng") + "\U000e007f"
    # A real flag stays, and its characters do not excuse the same ones elsewhere.
    assert safe(flag) == flag
    assert "\\U000e0067" in safe(flag + " x" + chr(0xE0067))
    assert safe("keluarga 👨‍👩‍👧 dan می‌خواهم") == "keluarga 👨‍👩‍👧 dan می‌خواهم"
