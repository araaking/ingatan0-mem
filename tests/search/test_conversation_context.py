"""Conversation context: a turn is ranked by its own words and by what its conversation is about."""

from __future__ import annotations

import pytest

from ingatan import facts, search
from ingatan.scope import Context, Scope, open_context
from ingatan.search import _ranking
from ingatan.search.lexical import CONVERSATION_WEIGHT, RRF_K


def _save(ctx: Context, text: str, session: str | None = None, *, tier: str = "business") -> str:
    fact_id = facts.remember(
        ctx,
        text,
        tier=tier,
        kind="stable",
        check_conflicts=False,
        dedup=False,
        source={"session": session} if session else None,
    ).fact_id
    assert fact_id is not None
    return fact_id


def _ranked(ctx: Context, query: str, limit: int = 10) -> list[str]:
    return [h.id for h in search.recall(ctx, query, limit=limit, touch=False).facts]


def test_the_answering_turn_scores_through_the_subject_its_conversation_names(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The answer never says "gudang"; the turns before it do. The stray turn from another
    # conversation is shorter, so on its own words it wins.
    stray = _save(ctx, "Jadwal rapat besok.", "sesi-lain")
    _save(ctx, "Kabar kucing tetangga baik.", "sesi-lain")
    _save(ctx, "Bagaimana kondisi gudang baru di pelabuhan?", "sesi-gudang")
    _save(ctx, "Gudang di pelabuhan masih dicat, atapnya sudah selesai.", "sesi-gudang")
    answer = _save(
        ctx,
        "Jadwal pindahnya hari Senin, truk sudah dipesan dan rak dibongkar lebih dulu.",
        "sesi-gudang",
    )

    def lead() -> float:
        found = search.recall(ctx, "jadwal gudang pelabuhan", touch=False, explain=True)
        return found.explanations[answer].final_score - found.explanations[stray].final_score

    assert lead() > 0
    monkeypatch.setattr(_ranking, "CONVERSATION_WEIGHT", 0.0)
    assert lead() < 0


def test_a_stand_alone_full_match_is_never_beaten_by_talk_around_the_subject(ctx: Context) -> None:
    curated = _save(ctx, "Ongkir toko-a ke Bandung Rp 10.000 per kilogram, berlaku semua kurir.")
    for i in range(12):
        _save(ctx, f"Soal ongkir dibahas lagi nanti, catatan {i}.", "sesi-panjang")
        _save(ctx, f"Kiriman ke Bandung ramai, catatan {i}.", "sesi-panjang")
    assert _ranked(ctx, "ongkir toko-a Bandung")[0] == curated


def test_a_long_conversation_cannot_win_on_size_alone(ctx: Context) -> None:
    # Saturation: whatever the number of turns, the credit stays under the weight.
    for i in range(30):
        _save(ctx, f"Rapat vendor nomor {i} membahas kontrak.", "sesi-panjang")
    result = search.recall(ctx, "kontrak vendor", limit=5, touch=False, explain=True)
    for detail in result.explanations.values():
        signal = detail.signals["conversation"]
        assert signal.weight == CONVERSATION_WEIGHT
        assert 0.0 < signal.raw_score < 1.0
        assert signal.rrf_delta < CONVERSATION_WEIGHT / (RRF_K + 1)


def test_facts_without_a_shared_conversation_rank_exactly_as_before(ctx: Context) -> None:
    # One candidate per conversation, constant labels and server tags: no evidence to weigh.
    _save(ctx, "Vendor cetak brosur menaikkan harga.")
    _save(ctx, "Vendor cetak spanduk tutup hari Minggu.", "sesi-1")
    for session in ("cli", "mcp-0123456789"):
        _save(ctx, f"Vendor cetak stiker {session} mengirim contoh.", session)
        _save(ctx, f"Vendor cetak kartu {session} mengirim faktur.", session)
    result = search.recall(ctx, "vendor cetak", limit=10, touch=False, explain=True)
    assert len(result.facts) == 6
    assert all("conversation" not in e.signals for e in result.explanations.values())


def test_the_signal_is_explained_and_adds_up(ctx: Context) -> None:
    _save(ctx, "Kontrak sewa kantor diperpanjang.", "sesi-1")
    _save(ctx, "Sewa kantor naik lima persen.", "sesi-1")
    alone = _save(ctx, "Sewa kantor cabang dibayar tiap Januari.")
    result = search.recall(ctx, "sewa kantor", limit=5, touch=False, explain=True)
    assert alone in result.explanations
    for detail in result.explanations.values():
        assert "conversation" in detail.signals
        total = sum(s.rrf_delta for s in detail.signals.values()) + detail.coverage_bonus
        assert detail.final_score == pytest.approx(total * detail.freshness_factor, abs=1e-12)


def test_private_turns_of_another_agent_lend_no_context(ctx: Context) -> None:
    mine = _save(ctx, "Jadwal pindahnya hari Senin.", "sesi-1", tier="agent")
    other = Scope(ctx.scope.business, "agen-lain", ctx.scope.home)
    before = search.recall(ctx, "jadwal gudang pelabuhan", touch=False, explain=True)
    with open_context(other) as theirs:
        _save(theirs, "Gudang pelabuhan disewa dua tahun.", "sesi-1", tier="agent")
        _save(theirs, "Jadwal gudang pelabuhan rahasia.", "sesi-1", tier="agent")
    after = search.recall(ctx, "jadwal gudang pelabuhan", touch=False, explain=True)
    assert [h.id for h in after.facts] == [h.id for h in before.facts] == [mine]
    assert "conversation" not in after.explanations[mine].signals
