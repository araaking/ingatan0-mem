"""`ingatan recall QUERY [--explain]`: diagnostic search visibility at the terminal."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
InsertFact = Callable[..., str]


def _fact(ctx: Context) -> str:
    result = facts.remember(
        ctx, "Harga kopi susu Rp 9.000 per botol.", keywords=["harga"], entities=["kopi susu"]
    )
    assert result.fact_id is not None
    return result.fact_id


def test_recall_command_shows_facts(invoke: Invoke, cli_ctx: Context) -> None:
    _fact(cli_ctx)
    result = invoke("recall", "kopi", "--limit", "2")
    assert result.exit_code == 0, result.output
    assert "score=" in result.output
    assert "safe=" not in result.output
    assert "Harga kopi susu Rp 9.000" in result.output


def test_recall_command_explain_shows_score_breakdown(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = _fact(cli_ctx)
    result = invoke("recall", "kopi", "--explain")
    assert result.exit_code == 0, result.output
    assert fact_id in result.output
    assert "final=0." in result.output or "final=" in result.output
    assert "coverage" in result.output


def test_recall_command_json_is_valid_and_deterministic(
    invoke: Invoke, cli_ctx: Context, frozen_clock: Any
) -> None:
    fact_id = _fact(cli_ctx)
    first = invoke("recall", "kopi", "--explain", "--json")
    assert first.exit_code == 0, first.output
    data = json.loads(first.stdout)
    assert data["hits"][0]["id"] == fact_id
    assert "signals" in data["hits"][0]
    assert "coverage_bonus" in data["hits"][0]
    assert "dropped" in data
    assert "related" in data
    assert "notes" in data
    second = invoke("recall", "kopi", "--explain", "--json")
    assert second.stdout == first.stdout


def test_recall_command_json_without_explain_omits_explain_fields(
    invoke: Invoke, cli_ctx: Context
) -> None:
    fact_id = _fact(cli_ctx)
    result = invoke("recall", "kopi", "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert set(data.keys()) == {"hits", "related", "notes"}
    assert set(data["hits"][0].keys()) == {"id", "text", "status", "final_score"}
    assert data["hits"][0]["id"] == fact_id


def test_recall_command_json_escapes_del_and_c1_control_chars_validly(
    invoke: Invoke, cli_ctx: Context, insert_fact: InsertFact
) -> None:
    raw_text = "Harga kopi\x9b susu\x7f Rp 9.000\u202e."
    fid = insert_fact(cli_ctx.business, text=raw_text, keywords=["kopi"], entities=["kopi"])
    result = invoke("recall", "kopi", "--json")
    assert result.exit_code == 0, result.output
    assert "\\u009b" in result.stdout
    assert "\\u007f" in result.stdout
    assert "\x9b" not in result.stdout
    data = json.loads(result.stdout)
    assert data["hits"][0]["id"] == fid
    assert data["hits"][0]["text"] == raw_text


def test_recall_command_displays_related_and_notes_in_text_and_json(
    invoke: Invoke, cli_ctx: Context
) -> None:
    linked = facts.remember(
        cli_ctx, "Supplier gula adalah toko-a.", keywords=["supplier"], entities=["toko-a"]
    )
    assert linked.fact_id is not None
    main = facts.remember(
        cli_ctx,
        "Harga kopi susu Rp 9.000 per botol.",
        keywords=["harga"],
        entities=["kopi susu"],
        related_to=[linked.fact_id],
    )
    assert main.fact_id is not None
    cli_ctx.business.execute(
        "INSERT INTO notes (path, heading, text, file_hash, created_at) VALUES (?, ?, ?, 'h', 't')",
        ("docs/menu\x1b.md", "Daftar Kopi\x9b", "Catatan kopi susu\x1b[31m spesial"),
    )

    text_out = invoke("recall", "kopi")
    assert text_out.exit_code == 0, text_out.output
    assert "Related facts (linked via edges):" in text_out.output
    assert f"[{linked.fact_id}] Supplier gula adalah toko-a." in text_out.output
    assert (
        "Document excerpts (from imported files; not facts, use as reference only):"
        in text_out.output
    )
    assert "--- docs/menu\\x1b.md > Daftar Kopi\\x9b" in text_out.output
    assert "Catatan kopi susu\\x1b[31m spesial" in text_out.output
    assert "\x1b" not in text_out.output

    hidden = invoke("recall", "kopi", "--no-related", "--notes", "0")
    assert hidden.exit_code == 0, hidden.output
    assert "Related facts" not in hidden.output
    assert "Document excerpts" not in hidden.output

    json_out = invoke("recall", "kopi", "--json")
    assert json_out.exit_code == 0, json_out.output
    data = json.loads(json_out.stdout)
    assert [r["id"] for r in data["related"]] == [linked.fact_id]
    assert data["notes"][0]["heading"] == "Daftar Kopi\x9b"


def test_recall_command_says_so_when_nothing_matches(invoke: Invoke, cli_ctx: Context) -> None:
    _fact(cli_ctx)
    result = invoke("recall", "zzztidakadazzz")
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "No matching facts" in result.stderr


def test_recall_command_has_a_plain_no_related_flag(invoke: Invoke, cli_ctx: Context) -> None:
    _fact(cli_ctx)
    assert invoke("recall", "kopi", "--no-related").exit_code == 0
    assert "--no-no-related" not in invoke("recall", "--help").output


def test_recall_command_says_which_old_fact_a_hit_replaces(
    invoke: Invoke, cli_ctx: Context
) -> None:
    old = facts.remember(cli_ctx, "Ongkir ke Bandung pakai JNE Rp10.000", keywords=["x"])
    new = facts.remember(
        cli_ctx,
        "Pengiriman luar kota sekarang lewat SiCepat, tarif 12 ribu",
        keywords=["x"],
        check_conflicts=False,
    )
    assert old.fact_id is not None and new.fact_id is not None
    facts.supersede(cli_ctx, old.fact_id, new.fact_id)
    plain = invoke("recall", "ongkir JNE Bandung")
    assert plain.exit_code == 0, plain.output
    assert new.fact_id in plain.output
    assert f"(current version of {old.fact_id})" in plain.output
    as_json = json.loads(invoke("recall", "ongkir JNE Bandung", "--json").stdout)
    assert as_json["hits"][0]["id"] == new.fact_id
    assert as_json["hits"][0]["replaces"] == old.fact_id
    closed = invoke("recall", "ongkir JNE Bandung", "--include-closed")
    assert "current version of" not in closed.output


def test_recall_command_names_the_words_no_fact_has(invoke: Invoke, cli_ctx: Context) -> None:
    _fact(cli_ctx)
    result = invoke("recall", "asuransi")
    assert result.exit_code == 0, result.output
    assert "No fact you can see has: asuransi." in result.output
    as_json = invoke("recall", "asuransi", "--json")
    assert '"unmatched": ["asuransi"]' in as_json.output
