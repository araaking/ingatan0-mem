"""Tests for Phase 2 retrieval upgrades (facets, bigrams, IDF proper nouns, temporal, PRF)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pytest

from ingatan import facts, search
from ingatan.scope import Context, EmbeddingConfig
from ingatan.search import embed
from ingatan.search.dates import parse_temporal_hints, temporal_alignment_score
from ingatan.search.facets import extract_query_facets


def test_extract_query_facets_bilingual_and_guardrails() -> None:
    assert extract_query_facets("between Toko Mawar and Toko Melati") == [
        "Toko Mawar",
        "Toko Melati",
    ]
    assert extract_query_facets("bandingkan ongkir JNE dibanding ongkir SiCepat") == [
        "ongkir JNE",
        "ongkir SiCepat",
    ]
    assert extract_query_facets(
        "mana yang lebih duluan antara pembayaran BCA atau pengiriman Makassar?"
    ) == ["pembayaran BCA", "pengiriman Makassar"]

    # Simple single-intent or noise queries must NOT split into weak fragments.
    assert extract_query_facets("harga and ongkir") == []
    assert extract_query_facets("resep rendang padang") == []


def test_multi_facet_comparison_recall_surfaces_both_entities(ctx: Context) -> None:
    facts.remember(
        ctx,
        "Ekspedisi JNE mematok tarif reguler Rp 18.000 per kg untuk paket Surabaya.",
        entities=["JNE", "Surabaya"],
        tier="business",
        kind="stable",
    )
    facts.remember(
        ctx,
        "Ekspedisi SiCepat mematok tarif reguler Rp 16.500 per kg untuk paket Surabaya.",
        entities=["SiCepat", "Surabaya"],
        tier="business",
        kind="stable",
    )
    for i in range(6):
        facts.remember(
            ctx,
            f"Catatan tarif ongkir tambahan wilayah barat ke-{i} memakai kurir internal.",
            entities=[f"kurir-{i}"],
            tier="business",
            kind="stable",
        )

    res = search.recall(
        ctx, "bandingkan tarif JNE dan tarif SiCepat", limit=5, touch=False, explain=True
    )
    texts = [h.text for h in res.facts]
    assert any("JNE" in t for t in texts)
    assert any("SiCepat" in t for t in texts)
    assert any("facet" in exp.signals for exp in res.explanations.values())


def test_bigram_and_proper_noun_idf_prioritize_rare_named_match(ctx: Context) -> None:
    for i in range(6):
        facts.remember(
            ctx,
            f"Laporan status cabang harian nomor {i} berjalan normal.",
            entities=[f"cabang-{i}"],
            tier="business",
            kind="stable",
        )
    budi = facts.remember(
        ctx,
        "Status laporan Makassar dari Budi selesai diverifikasi sore ini.",
        entities=["Budi", "Makassar"],
        tier="business",
        kind="stable",
    ).fact_id
    generic = facts.remember(
        ctx,
        "Status cabang laporan verifikasi diverifikasi secara berkala.",
        entities=["umum"],
        tier="business",
        kind="stable",
    ).fact_id
    assert budi and generic

    hits = search.recall(
        ctx, "status laporan cabang Makassar Budi", limit=10, touch=False, explain=True
    )
    assert hits.facts[0].id == budi
    assert hits.explanations[budi].coverage_bonus > hits.explanations[generic].coverage_bonus


def test_bigram_rewards_adjacent_phrase_order(ctx: Context) -> None:
    exact = facts.remember(
        ctx,
        "Panduan tarif ongkir ekspedisi terbaru wilayah timur.",
        tier="business",
        kind="stable",
    ).fact_id
    scrambled = facts.remember(
        ctx,
        "Panduan wilayah timur tentang ongkir dan daftar tarif lainnya.",
        tier="business",
        kind="stable",
    ).fact_id
    assert exact and scrambled

    res = search.recall(ctx, "panduan tarif ongkir wilayah", limit=5, touch=False, explain=True)
    assert res.facts[0].id == exact
    assert "bigram" in res.explanations[exact].signals


def test_temporal_hints_and_alignment_bilingual() -> None:
    assert parse_temporal_hints("rapat minggu lalu") == parse_temporal_hints("rapat minggu lalu")
    assert 6 not in parse_temporal_hints("rapat minggu lalu").target_weekdays
    assert 0 in parse_temporal_hints("rapat hari Senin tentang stok").target_weekdays
    assert 0 in parse_temporal_hints("meeting on Monday morning").target_weekdays
    assert parse_temporal_hints("kapan pertama kali Budi join?").prefer_earliest is True
    assert parse_temporal_hints("apa tarif terbaru sekarang?").prefer_recent is True
    # Ordering comparisons remain neutral.
    neutral = parse_temporal_hints("mana yang lebih duluan antara X atau Y?")
    assert neutral.prefer_earliest is False and neutral.prefer_recent is False

    ref = datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc)
    mon_score = temporal_alignment_score(
        "2026-10-01T00:00:00Z",
        [("2026-10-05", "2026-10-05")],  # Monday
        window=None,
        hints=parse_temporal_hints("kejadian hari Senin"),
        reference=ref,
        tz=timezone.utc,
    )
    tue_score = temporal_alignment_score(
        "2026-10-01T00:00:00Z",
        [("2026-10-06", "2026-10-06")],  # Tuesday
        window=None,
        hints=parse_temporal_hints("kejadian hari Senin"),
        reference=ref,
        tz=timezone.utc,
    )
    assert mon_score > tue_score


def test_explain_math_holds_with_all_phase2_signals(ctx: Context, frozen_clock: Any) -> None:
    frozen_clock.set(datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc))
    fid = facts.remember(
        ctx,
        "Perubahan jadwal pengiriman Surabaya dilakukan hari Senin pada 2026-10-05.",
        entities=["Surabaya"],
        kind="volatile",
        tier="business",
        pinned=True,
    ).fact_id
    assert fid
    res = search.recall(
        ctx,
        "antara jadwal pengiriman Surabaya atau pengiriman Senin",
        limit=3,
        touch=False,
        explain=True,
    )
    detail = res.explanations[fid]
    base = (
        sum(s.rrf_delta for s in detail.signals.values())
        + detail.coverage_bonus
        + detail.role_boost
    )
    expected = (
        base
        * detail.freshness_factor
        * detail.overdue_factor
        * detail.usage_factor
        * detail.feedback_factor
    )
    assert detail.final_score == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_semantic_prf_surfaces_bridge_fact_and_respects_similarity_profile(
    make_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EmbeddingConfig(provider="local", model="intfloat/multilingual-e5-small")
    ctx = make_ctx(embeddings=cfg)
    anchor_id = facts.remember(
        ctx,
        "Klien utama membeli paket server tahunan.",
        tier="business",
        kind="stable",
    ).fact_id
    bridge_id = facts.remember(
        ctx,
        "Faktur nomor 998 memakai metode transfer bank mandiri.",
        tier="business",
        kind="stable",
    ).fact_id
    assert anchor_id and bridge_id

    def _unit(v: list[float]) -> list[float]:
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    q_vec = _unit([1.0, 0.0, 0.0])
    # cos(q, anchor) ~= 0.92 >= E5 conflict (0.90); cos(q, bridge) ~= 0.81 < E5 recall_floor (0.83),
    # while cos(prf_blend, bridge) ~= 0.854 >= 0.83.
    a_vec = _unit([0.92, math.sqrt(1.0 - 0.92**2), 0.0])
    b_vec = _unit([0.81, math.sqrt(1.0 - 0.81**2), 0.0])

    assert embed.store_fact_embedding(ctx.business, anchor_id, "", cfg, vector=a_vec)
    assert embed.store_fact_embedding(ctx.business, bridge_id, "", cfg, vector=b_vec)

    monkeypatch.setattr(embed, "is_enabled", lambda _c: True)
    monkeypatch.setattr(embed, "effective_model", lambda _c: cfg.model)
    monkeypatch.setattr(embed, "embed_text", lambda _c, _q, **_kw: q_vec)

    # 2-token query passes noise gate while relying strictly on PRF to surface `bridge_id`.
    res = search.recall(ctx, "paket server", limit=5, touch=False, explain=True)
    hit_ids = [h.id for h in res.facts]
    assert anchor_id in hit_ids
    assert bridge_id in hit_ids
    assert "semantic_prf" in res.explanations[bridge_id].signals
