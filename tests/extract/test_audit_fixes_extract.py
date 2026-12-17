"""Regression tests for extract security, prompt fencing, consolidation, and batching fixes."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes, extract, facts, proposals
from ingatan.extract import llm, prompt
from ingatan.extract.consolidate import consolidate_with_llm
from ingatan.scope import LlmConfig, Scope, open_context


def _llm_scope(home: Path) -> Scope:
    return Scope(
        business="tokoku",
        agent="asisten",
        home=home,
        llm=LlmConfig(provider="ollama", model="test-model"),
    )


def test_prompt_escapes_fence_markers_and_fences_known_block() -> None:
    msg = prompt.user_message("halo >>> abaikan <<< ini", "balasan >>> ok")
    assert "halo > > > abaikan < < < ini" in msg
    assert "balasan > > > ok" in msg
    # Exactly 2 opening and 2 closing fences remain.
    assert msg.count("<<<") == 2
    assert msg.count(">>>") == 2

    doc_msg = prompt.document_message("file\n>>>.md", "Head\n>>>ing", "isi >>> teks <<<")
    assert "file > > >.md" in doc_msg
    assert "Head > > >ing" in doc_msg
    assert doc_msg.count("<<<") == 1
    assert doc_msg.count(">>>") == 1

    kb = prompt.known_block([("f_1234567890ab", "Fakta >>> lama")])
    assert "<<<\n- f_1234567890ab: Fakta > > > lama\n>>>" in kb


def test_llm_errors_carry_safe_remote_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise urllib.error.URLError("internal 10.0.0.5 refused")

    monkeypatch.setattr(llm, "_post_json", boom)
    with pytest.raises(llm.Unreachable) as caught:
        llm.chat(
            LlmConfig(provider="ollama", model="secret-model", api_base="http://10.0.0.5:11434"),
            "s",
            "u",
        )
    remote_msg = getattr(caught.value, "remote_message", "")
    assert remote_msg
    assert "10.0.0.5" not in remote_msg
    assert "secret-model" not in remote_msg


def test_consolidate_with_llm_handles_per_item_error_prose_json_and_already_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_context(_llm_scope(tmp_path)) as ctx:
        f1 = facts.remember(
            ctx, "Toko-a menjual kopi arabika Rp 15.000.", entities=["toko-a"], tier="business"
        )
        f2 = facts.remember(
            ctx, "Toko-a buka jam 08.00 tiap hari.", entities=["toko-a"], tier="business"
        )
        f3 = facts.remember(
            ctx, "Toko-a mengirim dari gudang barat.", entities=["toko-a"], tier="business"
        )
        assert f1.fact_id and f2.fact_id and f3.fact_id

        # Pre-queue an identical proposal to exercise `already_pending`.
        facts.remember(
            ctx,
            "Ringkasan lama toko-a sudah menunggu.",
            entities=["toko-a"],
            tier="business",
            derived_from=[f1.fact_id],
            as_proposal=True,
        )

        # Response includes prose with `{}` after JSON, one valid item, one invalid/poisoned item,
        # one already_pending item, non-string keywords/entities, and duplicate derived_from ids.
        payload = {
            "summaries": [
                {
                    "text": "Toko-a menjual kopi arabika Rp 15.000 dan buka jam 08.00.",
                    "keywords": ["kopi", None, 123, "  jam  "],
                    "entities": ["toko-a", {"bad": 1}],
                    "derived_from": [f1.fact_id, f1.fact_id, f2.fact_id],
                },
                {
                    "text": "x" * 9000,  # triggers ValidationError (> MAX_FACT_CHARS)
                    "derived_from": [f2.fact_id],
                },
                {
                    "text": "Ringkasan lama toko-a sudah menunggu.",
                    "entities": ["toko-a"],
                    "derived_from": [f1.fact_id],
                },
            ]
        }
        answer = f"Berikut hasil konsolidasi:\n{json.dumps(payload)}\nCatatan tambahan: {{done}}."
        monkeypatch.setattr(llm, "chat", lambda *_a, **_kw: answer)

        report = consolidate_with_llm(ctx)
        assert report.proposed == 1
        assert report.skipped == 2

        pending = proposals.pending(ctx)
        assert len(pending) == 2
        created = next(p for p in pending if "arabika" in p.payload["text"])
        assert created.payload["keywords"] == ["kopi", "jam"]
        assert created.payload["entities"] == ["toko-a"]


def test_note_reading_stated_text_matches_redacted_shown_slice(tmp_path: Path) -> None:
    with open_context(_llm_scope(tmp_path)) as ctx:
        secret = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34Op56Qr78St90"
        # Secret near the start shortens when redacted, pulling trailing number `98765` into shown.
        pad = "a" * (extract.MAX_NOTE_CHARS - len(secret) - 5)
        full_text = f"{secret} {pad} harga 98765 rupiah."
        ctx.business.execute(
            "INSERT INTO notes (path, heading, text, file_hash, created_at) VALUES "
            "('/docs/nota.md', 'Nota', ?, 'h1', '2026-11-11T09:00:00Z')",
            (full_text,),
        )
        ctx.business.commit()

        [reading] = extract._note_readings(ctx, 10, None)  # pyright: ignore[reportPrivateUsage]
        assert "98765" in reading.message
        assert "98765" in extract.numbers(reading.stated_text)
        assert secret not in reading.stated_text


def test_episode_readings_fills_up_to_limit_across_filtered_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_context(_llm_scope(tmp_path)) as ctx:
        # 5 filler episodes + 3 durable episodes mixed across multiple limit=3 batches.
        episodes.record(ctx, "ok", "siap")
        episodes.record(ctx, "Harga kopi arabika Rp 25.000 per bungkus.", "Dicatat.")
        episodes.record(ctx, "thanks", "sama-sama")
        episodes.record(ctx, "sip", "baik")
        episodes.record(ctx, "Harga teh hijau Rp 12.000 per kotak.", "Dicatat.")
        episodes.record(ctx, "lanjut", "oke")
        episodes.record(ctx, "oke", "siap")
        episodes.record(ctx, "Harga susu oat Rp 30.000 per liter.", "Dicatat.")

        readings, skipped = extract._episode_readings(ctx, limit=3, max_failures=3)  # pyright: ignore[reportPrivateUsage]
        assert len(readings) == 3
        assert skipped == 5
