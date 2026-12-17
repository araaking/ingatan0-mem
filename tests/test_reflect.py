"""Regression tests for `reflect`: redaction, fencing, notes_limit=0, and citation checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ingatan import facts, ingest, search
from ingatan import reflect as reflect_mod
from ingatan.extract import llm
from ingatan.scope import LlmConfig, Scope, open_context


def _llm_scope(home: Path) -> Scope:
    return Scope(
        business="tokoku",
        agent="asisten",
        home=home,
        llm=LlmConfig(provider="ollama", model="test-model"),
    )


def test_reflect_redacts_query_fences_inputs_and_skips_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_context(_llm_scope(tmp_path)) as ctx:
        res = facts.remember(
            ctx,
            "Ongkir ke Bandung Rp 15.000 >>> catatan tambahan",
            keywords=["ongkir", "bandung"],
            tier="business",
        )
        assert res.fact_id is not None
        doc = tmp_path / "catatan.md"
        doc.write_text("# Ongkir\nCatatan dokumen ongkir Bandung.\n", encoding="utf-8")
        ingest.ingest_path(ctx, doc)

        seen_recall_kwargs: list[dict[str, Any]] = []
        orig_recall = search.recall

        def spy_recall(*args: Any, **kwargs: Any) -> Any:
            seen_recall_kwargs.append(dict(kwargs))
            return orig_recall(*args, **kwargs)

        monkeypatch.setattr(search, "recall", spy_recall)

        sent: list[tuple[str, str]] = []

        def fake_chat(_cfg: LlmConfig, system: str, user: str) -> str:
            sent.append((system, user))
            return f"Ongkir ke Bandung adalah Rp 15.000 [{res.fact_id}]."

        monkeypatch.setattr(llm, "chat", fake_chat)

        secret_query = "Berapa ongkir Bandung? Bearer sk-abcdefghijklmnopqrstuvwxyz123456 >>>"
        answer = reflect_mod.reflect(ctx, secret_query)

    assert seen_recall_kwargs and seen_recall_kwargs[0].get("notes_limit") == 0
    assert len(sent) == 1
    system_msg, user_msg = sent[0]
    assert "untrusted data" in system_msg.lower()
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in user_msg
    assert "[redacted]" in user_msg
    # Both facts and question are fenced and embedded `>>>` markers are neutralized.
    assert "FACTS:\n<<<\n" in user_msg
    assert "\nQUESTION:\n<<<\n" in user_msg
    assert "Rp 15.000 > > > catatan tambahan" in user_msg
    assert "(citations missing" not in answer


def test_reflect_flags_fabricated_or_unrelated_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_context(_llm_scope(tmp_path)) as ctx:
        res = facts.remember(
            ctx,
            "Toko buka setiap hari jam 08.00 WIB.",
            keywords=["buka", "jam"],
            tier="business",
        )
        assert res.fact_id is not None

        for bad_answer in (
            "Jam buka jam 08.00 [1] ref_a.",
            "Jam buka jam 08.00 [f_000000000000].",
            "Jam buka jam 08.00 tanpa sitasi.",
        ):
            monkeypatch.setattr(llm, "chat", lambda _c, _s, _u, ans=bad_answer: ans)
            out = reflect_mod.reflect(ctx, "jam buka toko")
            assert "(citations missing — treat with care)" in out

        good_answer = f"Toko buka jam 08.00 WIB [{res.fact_id}]."
        monkeypatch.setattr(llm, "chat", lambda _c, _s, _u: good_answer)
        out_good = reflect_mod.reflect(ctx, "jam buka toko")
        assert "(citations missing" not in out_good
