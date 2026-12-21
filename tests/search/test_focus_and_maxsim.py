from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from ingatan.search.focus import (
    DEFAULT_MIN_DIALOGUE_CHARS,
    ContextFocusConfig,
    compute_pool_idf,
    focus_dialogue,
    focus_dialogues,
    format_turn,
    idf_weighted_coverage,
    parse_dialogue_turns,
    split_leading_iso_header,
)
from ingatan.search.maxsim import PooledHit, maxsim_pool_by_parent


def _filler(tag: str, repeats: int = 8) -> str:
    return " ".join(f"{tag} catatan biasa tanpa topik khusus." for _ in range(repeats))


def test_split_leading_iso_header() -> None:
    hdr, body = split_leading_iso_header("[2026-11-11]\nUser: halo\nAssistant: hai")
    assert hdr == "[2026-11-11]"
    assert body == "User: halo\nAssistant: hai"

    hdr_ts, body_ts = split_leading_iso_header("[2026-11-11T09:00:00Z]\nUser: hi\nAssistant: ok")
    assert hdr_ts == "[2026-11-11T09:00:00Z]"
    assert body_ts.startswith("User: hi")

    none_hdr, unchanged = split_leading_iso_header("[not-a-date]\nUser: hi\nAssistant: ok")
    assert none_hdr is None
    assert unchanged.startswith("[not-a-date]")

    single_hdr, single_body = split_leading_iso_header("[2026-11-11]")
    assert single_hdr is None
    assert single_body == "[2026-11-11]"


def test_parse_dialogue_turns_bilingual_and_named() -> None:
    text = (
        "Pengguna: Tolong cek sync_report.py untuk toko-a.\n"
        "Baris lanjutan.\n"
        "Asisten: Baik, saya periksa dulu.\n"
        "Budi: Pastikan jadwal mingguan ikut dicek."
    )
    turns = parse_dialogue_turns(text)
    assert [t.role for t in turns] == ["user", "assistant", "other"]
    assert [t.label for t in turns] == ["Pengguna", "Asisten", "Budi"]
    assert "Baris lanjutan." in turns[0].body
    assert format_turn(turns[1]) == "Asisten: Baik, saya periksa dulu."

    named_only = parse_dialogue_turns("Budi: Halo Siti.\nSiti: Halo Budi, siap rapat.")
    assert [t.label for t in named_only] == ["Budi", "Siti"]
    assert all(t.role == "other" for t in named_only)

    prose = "Summary: weekly update.\nResult: 10 orders.\nURL: https://example.com"
    assert parse_dialogue_turns(prose) == []


def test_focus_dialogue_verbatim_fallback_short_and_non_dialogue() -> None:
    short = "[2026-11-11]\nUser: hi\nAssistant: hello"
    assert len(short) < DEFAULT_MIN_DIALOGUE_CHARS
    assert focus_dialogue("hello", short) == short

    prose = " ".join(["catatan operasional harian tokoku"] * 80)
    assert len(prose) >= DEFAULT_MIN_DIALOGUE_CHARS
    assert focus_dialogue("operasional", prose) == prose

    disabled = focus_dialogue(
        "target",
        "[2026-11-11]\n"
        + "\n".join(f"User: u{i}\nAssistant: {_filler(f'a{i}', 6)}" for i in range(6)),
        config=ContextFocusConfig(enabled=False, min_dialogue_chars=50, max_assistant_turns=1),
    )
    assert disabled.count("Assistant:") == 6


def test_focus_dialogue_keeps_all_user_turns_and_chronological_order() -> None:
    lines = ["[2026-11-11]"]
    for i in range(10):
        if i == 2:
            lines.append("Pengguna: Bagaimana status deploy sync_report.py?")
            lines.append("Asisten: Deploy sync_report.py ke cluster staging berhasil tanpa galat.")
        elif i == 7:
            lines.append("Pengguna: Apakah konfigurasi staging Budi sudah diuji?")
            lines.append("Asisten: Budi memvalidasi staging dengan smoke test hijau hari ini.")
        else:
            lines.append(f"Pengguna: Pesan pengguna ke-{i} {_filler(f'usr{i}', 2)}")
            lines.append(f"Asisten: Balasan umum ke-{i} {_filler(f'ast{i}', 4)}")
    transcript = "\n".join(lines)
    assert len(transcript) >= DEFAULT_MIN_DIALOGUE_CHARS

    focused = focus_dialogue(
        "sync_report.py staging Budi",
        transcript,
        config=ContextFocusConfig(max_assistant_turns=2),
    )
    assert focused.startswith("[2026-11-11]\n")
    # All 10 user turns stay verbatim.
    assert focused.count("\nPengguna:") == 10
    # Only the 2 highest-scoring assistant turns remain.
    assert focused.count("\nAsisten:") == 2
    idx_sync = focused.index("Deploy sync_report.py ke cluster staging")
    idx_budi = focused.index("Budi memvalidasi staging")
    assert idx_sync < idx_budi


def test_focus_dialogue_prev_user_and_proper_noun_scoring_and_idf() -> None:
    # Assistant turn 1 answers a user turn mentioning the target entity directly (prev_user_cov).
    # Assistant turn 2 is generic filler.
    # Assistant turn 0 matches only proper noun + direct term.
    transcript = "\n".join(
        [
            "[2026-11-10]",
            "User: Obrolan awal.",
            f"Assistant: Penjelasan panjang {_filler('awal', 8)}",
            "User: Cek migrasi database PostgreSQL untuk toko-b.",
            "Assistant: Ya, sudah dicek dan tidak ada hambatan tambahan pada proses ini.",
            "User: Lainnya.",
            f"Assistant: Diskusi acak {_filler('acak', 8)}",
        ]
    )
    focused = focus_dialogue(
        "migrasi database PostgreSQL",
        transcript,
        config=ContextFocusConfig(max_assistant_turns=1, min_dialogue_chars=100),
    )
    assert focused.count("Assistant:") == 1
    assert "tidak ada hambatan tambahan" in focused

    idf = compute_pool_idf(["postgresql", "umum"], [{"postgresql", "umum"}, {"umum"}])
    assert idf["postgresql"] > idf["umum"]
    assert idf_weighted_coverage(
        ["postgresql"], {"postgresql"}, idf, {"postgresql"}
    ) == pytest.approx(1.0)


def test_focus_dialogue_respects_max_chars_and_unlimited_turns_when_zero() -> None:
    lines = ["[2026-11-11]"]
    for i in range(6):
        lines.append(f"User: Tanya {i}")
        lines.append(f"Assistant: Jawaban target-{i} " + ("x" * 120))
    transcript = "\n".join(lines)
    base_len = len("[2026-11-11]\n" + "\n".join(f"User: Tanya {i}" for i in range(6)))

    focused = focus_dialogue(
        "target",
        transcript,
        config=ContextFocusConfig(
            max_assistant_turns=0,
            max_chars=base_len + 320,
            min_dialogue_chars=100,
        ),
    )
    assert 1 <= focused.count("Assistant:") <= 2
    assert len(focused) <= base_len + 320


def test_focus_dialogues_pool_rank_prior_and_validation() -> None:
    doc_high = "\n".join(
        [
            "User: Halo",
            f"Assistant: Jawaban umum {_filler('h', 6)}",
            "User: Tutup",
            f"Assistant: Ringkasan {_filler('h2', 6)}",
        ]
    )
    doc_low = doc_high
    out = focus_dialogues(
        "tidakada",
        [doc_low, doc_high],
        scores=[0.1, 0.9],
        config=ContextFocusConfig(max_assistant_turns=1, min_dialogue_chars=50),
    )
    # Higher-scored document (index 1) wins the single assistant slot via session_rank_prior.
    assert out[0].count("Assistant:") == 0
    assert out[1].count("Assistant:") == 1

    with pytest.raises(ValueError, match="Expected 2 scores"):
        focus_dialogues("q", [doc_low, doc_high], scores=[0.5])


def test_focus_dialogue_handles_bilingual_stemming() -> None:
    transcript = "\n".join(
        [
            "Pengguna: Bagaimana statusnya?",
            f"Asisten: Pengiriman paket ekspres sedang diproses {_filler('kirim', 6)}",
            "Pengguna: Hal lain?",
            f"Asisten: Tidak ada kabar terbaru {_filler('lain', 6)}",
        ]
    )
    focused = focus_dialogue(
        "dikirim",
        transcript,
        config=ContextFocusConfig(max_assistant_turns=1, min_dialogue_chars=50),
    )
    assert focused.count("Asisten:") == 1
    assert "Pengiriman paket ekspres" in focused


@dataclass(frozen=True)
class _Hit:
    id: str
    session: str | None
    score: float


def test_maxsim_pool_by_parent_pools_best_and_counts() -> None:
    hits = [
        _Hit("c1", "ses-b", 0.40),
        _Hit("c2", "ses-a", 0.91),
        _Hit("c3", "ses-b", 0.85),
        _Hit("c4", "ses-b", 0.85),  # tie keeps earlier c3
        _Hit("c5", "ses-c", -0.50),  # negative scores still handled cleanly
        _Hit("c6", None, 0.99),  # missing parent ignored
        _Hit("c7", "   ", 0.98),  # blank parent ignored
    ]
    pooled = maxsim_pool_by_parent(hits, parent_fn=lambda h: h.session, top_k=2)
    assert [p.parent_id for p in pooled] == ["ses-a", "ses-b"]
    assert pooled[0] == PooledHit(parent_id="ses-a", score=0.91, best_hit=hits[1], hit_count=1)
    assert pooled[1] == PooledHit(parent_id="ses-b", score=0.85, best_hit=hits[2], hit_count=3)

    all_pooled = maxsim_pool_by_parent(hits, parent_fn=lambda h: h.session)
    assert [p.parent_id for p in all_pooled] == ["ses-a", "ses-b", "ses-c"]
    assert all_pooled[2].score == pytest.approx(-0.50)


def test_maxsim_deterministic_tie_break_across_permutations() -> None:
    hits_a = [_Hit("h1", "ses-b", 0.7), _Hit("h2", "ses-a", 0.7)]
    hits_b = [_Hit("h2", "ses-a", 0.7), _Hit("h1", "ses-b", 0.7)]
    res_a = maxsim_pool_by_parent(hits_a, parent_fn=lambda h: h.session)
    res_b = maxsim_pool_by_parent(hits_b, parent_fn=lambda h: h.session)
    assert [p.parent_id for p in res_a] == ["ses-a", "ses-b"]
    assert [p.parent_id for p in res_b] == ["ses-a", "ses-b"]


def test_maxsim_fallback_nan_and_dict_inputs() -> None:
    orphan_hits = [
        {"id": "c1", "parent": None, "score": 0.8},
        {"id": "c2", "parent": "", "score": 0.9},
    ]
    assert maxsim_pool_by_parent(orphan_hits, parent_fn=lambda h: h["parent"]) == []

    fallback_eps = [
        {"id": "ep-2", "score": 0.65},
        {"id": "ep-1", "score": 0.80},
        {"id": "ep-3", "score": 0.40},
    ]
    res = maxsim_pool_by_parent(
        orphan_hits,
        parent_fn=lambda h: h.get("parent"),
        fallback=fallback_eps,
        fallback_limit=2,
    )
    assert [p.parent_id for p in res] == ["ep-1", "ep-2"]

    nan_hits = [_Hit("n1", "ses-nan", math.nan), _Hit("n2", "ses-real", -2.0)]
    nan_res = maxsim_pool_by_parent(nan_hits, parent_fn=lambda h: h.session)
    assert [p.parent_id for p in nan_res] == ["ses-real", "ses-nan"]

    assert maxsim_pool_by_parent(nan_hits, parent_fn=lambda h: h.session, top_k=0) == []
    with pytest.raises(TypeError, match="Cannot read score"):
        maxsim_pool_by_parent([("no-score", "ses-1")], parent_fn=lambda x: x[1])
