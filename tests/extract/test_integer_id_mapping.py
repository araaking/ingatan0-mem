"""Tests for sequential integer-ID mapping in `extract.prompt` and `extract`."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest

from ingatan import episodes, extract, facts, proposals
from ingatan.extract import llm, prompt
from ingatan.scope import Context, LlmConfig

MakeContext = Callable[..., Context]


@pytest.fixture
def llm_ctx(make_ctx: MakeContext) -> Context:
    context = make_ctx()
    llm_cfg = LlmConfig(provider="ollama", model="local-model")
    scope = dataclasses.replace(context.scope, llm=llm_cfg)
    object.__setattr__(context, "scope", scope)
    return context


def test_known_block_indexed_formats_and_escapes_fences() -> None:
    assert prompt.known_block_indexed([]) == ("", {})

    known = [
        ("f_111111111111", "Supplier gula pasir adalah toko-a."),
        ("f_222222222222", "Gudang <<< utama >>> di blok B."),
    ]
    block, mapping = prompt.known_block_indexed(known)
    assert mapping == {"0": "f_111111111111", "1": "f_222222222222"}
    assert block.startswith('\n\nFACTS ALREADY KNOWN (relate to them by index number, e.g. "0"')
    assert "- [0]: Supplier gula pasir adalah toko-a." in block
    assert "- [1]: Gudang < < < utama > > > di blok B." in block
    assert block.count("<<<") == 1
    assert block.count(">>>") == 1
    assert "f_111111111111" not in block
    assert "f_222222222222" not in block


def test_integer_and_string_indices_resolve_to_real_fact_ids_and_create_edges(
    llm_ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = facts.remember(
        llm_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"], tier="business"
    )
    second = facts.remember(
        llm_ctx, "Gudang gula pasir di blok B.", entities=["gudang"], tier="business"
    )
    assert first.fact_id is not None and second.fact_id is not None

    episodes.record(
        llm_ctx,
        "Toko-a mengirim gula pasir ke gudang setiap Senin pagi jam 07:00.",
        "Baik, dicatat.",
    )

    seen_prompts: list[str] = []

    def fake_chat(_cfg: LlmConfig, _system: str, user_msg: str) -> str:
        seen_prompts.append(user_msg)
        # Verify the order shown in the prompt so indices 0 and 1 match deterministically.
        return json.dumps(
            {
                "facts": [
                    {
                        "text": "Jadwal pengiriman toko-a setiap Senin pagi jam 07:00.",
                        "entities": ["jadwal antar"],
                    }
                ],
                "relations": [
                    {"fact": 0, "to": "1", "relation": "related_to"},
                    {"fact": 0, "to": 0, "relation": "part_of"},
                ],
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(llm, "chat", fake_chat)
    report = extract.extract_pending(llm_ctx)
    assert (report.proposed, report.relations) == (1, 2)
    assert len(seen_prompts) == 1
    prompt_text = seen_prompts[0]
    assert first.fact_id not in prompt_text
    assert second.fact_id not in prompt_text
    assert "- [0]: " in prompt_text and "- [1]: " in prompt_text

    # Determine which fact appeared at [0] vs [1] in the prompt.
    line_0 = next(line for line in prompt_text.splitlines() if line.startswith("- [0]: "))
    id_0 = first.fact_id if "Supplier gula pasir" in line_0 else second.fact_id
    id_1 = second.fact_id if id_0 == first.fact_id else first.fact_id

    (pending,) = proposals.pending(llm_ctx)
    assert pending.payload["links"] == [
        {"to": id_1, "relation": "related_to"},
        {"to": id_0, "relation": "part_of"},
    ]

    new_fact_id = proposals.approve(llm_ctx, pending.id)
    edges = llm_ctx.business.execute(
        "SELECT src_id, dst_id, relation FROM edges ORDER BY id ASC"
    ).fetchall()
    assert [tuple(row) for row in edges] == [
        (new_fact_id, id_1, "related_to"),
        (new_fact_id, id_0, "part_of"),
    ]


@pytest.mark.parametrize(
    "bad_target",
    ["99", 99, "-1", -1, True, False, "f_deadbeef0000"],
)
def test_out_of_range_boolean_and_hallucinated_ids_are_dropped(
    llm_ctx: Context, monkeypatch: pytest.MonkeyPatch, bad_target: Any
) -> None:
    saved = facts.remember(
        llm_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"], tier="business"
    )
    assert saved.fact_id is not None
    episodes.record(llm_ctx, "Toko-a mengantar gula pasir tiap Senin.", "Baik, dicatat.")

    reply = json.dumps(
        {
            "facts": [{"text": "Toko-a mengantar gula pasir tiap Senin.", "entities": ["toko-a"]}],
            "relations": [{"fact": 0, "to": bad_target, "relation": "related_to"}],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(llm, "chat", lambda *_a, **_kw: reply)

    report = extract.extract_pending(llm_ctx)
    assert (report.proposed, report.relations) == (1, 0)
    (pending,) = proposals.pending(llm_ctx)
    assert "links" not in pending.payload


def test_duplicate_string_and_int_index_relations_deduplicate(
    llm_ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = facts.remember(
        llm_ctx, "Supplier gula pasir adalah toko-a.", entities=["toko-a"], tier="business"
    )
    assert saved.fact_id is not None
    episodes.record(llm_ctx, "Toko-a mengantar gula pasir tiap Senin.", "Baik, dicatat.")

    reply = json.dumps(
        {
            "facts": [{"text": "Toko-a mengantar gula pasir tiap Senin.", "entities": ["toko-a"]}],
            "relations": [
                {"fact": 0, "to": "0", "relation": "related_to"},
                {"fact": 0, "to": 0, "relation": "part_of"},
            ],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(llm, "chat", lambda *_a, **_kw: reply)

    report = extract.extract_pending(llm_ctx)
    assert (report.proposed, report.relations) == (1, 1)
    (pending,) = proposals.pending(llm_ctx)
    assert pending.payload["links"] == [{"to": saved.fact_id, "relation": "related_to"}]
