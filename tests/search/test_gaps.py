"""Gap-aware recall and the keywords offered after a weak search."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from ingatan import facts, search
from ingatan.scope import Context, Scope, open_context
from ingatan.search import MissMemory, core


def _open(home: Path, agent: str) -> Context:
    return open_context(Scope(business="tokoku", agent=agent, home=home))


@pytest.fixture
def ctx(tmp_path: Path) -> Iterator[Context]:
    context = _open(tmp_path, "asisten")
    yield context
    context.close()


def _save(ctx: Context, text: str, tier: str = "business", **extra: object) -> str:
    result = facts.remember(ctx, text, tier=tier, **extra)  # type: ignore[arg-type]
    assert result.fact_id is not None
    return result.fact_id


def _unmatched(ctx: Context, query: str) -> tuple[str, ...]:
    return search.recall(ctx, query, gap_words=True).unmatched


def test_names_the_words_no_fact_has_and_not_stopwords_or_numbers(ctx: Context) -> None:
    _save(ctx, "Ongkos kirim toko-a ditanggung pembeli.")
    assert _unmatched(ctx, "apakah biaya asuransi untuk 25 itu") == ("biaya", "asuransi")


def test_silent_when_a_hit_covers_more_than_is_missing(ctx: Context) -> None:
    _save(ctx, "Ongkos kirim toko-a ditanggung pembeli.")
    assert _unmatched(ctx, "ongkos kirim toko-a asuransi") == ()


def test_not_computed_unless_asked(ctx: Context) -> None:
    assert search.recall(ctx, "asuransi").unmatched == ()


@pytest.mark.parametrize("word", ["pengiriman", "membayar", "kirimannya", "ongk"])
def test_roots_affixes_and_parts_of_words_count_as_matched(ctx: Context, word: str) -> None:
    _save(ctx, "Ongkos kirim dibayar pembeli.")
    assert _unmatched(ctx, f"{word} asuransi polis") == ("asuransi", "polis")


def test_a_project_alias_counts_as_matched(ctx: Context) -> None:
    _save(ctx, "Ongkos kirim ditanggung pembeli.")
    search.add_alias(ctx, "ongkir", "ongkos kirim")
    assert _unmatched(ctx, "ongkir asuransi polis") == ("asuransi", "polis")


def test_a_word_of_another_agents_private_fact_reads_as_absent(
    ctx: Context, tmp_path: Path
) -> None:
    other = _open(tmp_path, "kasir")
    _save(other, "Sandi brankas disimpan Budi.", tier="agent")
    other.close()
    assert _unmatched(ctx, "brankas") == ("brankas",)
    assert _unmatched(ctx, "lemari") == ("lemari",)


def test_the_words_of_a_date_phrase_are_not_reported(ctx: Context) -> None:
    assert _unmatched(ctx, "asuransi last week") == ("asuransi",)


def test_offers_the_missing_words_for_a_fact_sharing_a_word() -> None:
    memory = MissMemory()
    memory.note("biaya pengiriman toko-a", ["biaya"])
    assert memory.offer("Stok kopi habis.", []) == []
    assert memory.offer("Ongkos kirim ditanggung toko-a.", []) == ["biaya"]
    # The same fact is not asked twice, a second fact is, and then the search is done with.
    assert memory.offer("Ongkos kirim ditanggung toko-a.", []) == []
    assert memory.offer("Toko-a buka pagi.", []) == ["biaya"]
    assert memory.offer("Toko-a tutup sore.", []) == []


def test_a_later_search_must_share_a_word_with_the_weak_one() -> None:
    memory = MissMemory()
    memory.note("salary date proyekku", ["salary", "date"])
    text = "Payroll for proyekku runs on the 25th."
    assert memory.offer(text, [], query="payroll schedule") == []
    assert memory.offer(text, [], query="payroll proyekku") == ["salary", "date"]


def test_offers_expire_and_full_facts_get_none() -> None:
    now = [0.0]
    memory = MissMemory(clock=lambda: now[0])
    memory.note("biaya toko-a", ["biaya"])
    assert memory.offer("toko-a", [f"k{i}" for i in range(20)]) == []
    now[0] = 601.0
    assert memory.offer("toko-a", []) == []


def test_redacted_words_are_not_kept() -> None:
    memory = MissMemory()
    secret = "sk-" + "a1B2c3D4" * 6
    memory.note(f"kunci {secret} toko", [secret, "kunci"])
    assert memory.offer("toko", []) == ["kunci"]


def test_a_result_found_by_meaning_is_not_called_weak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With semantic search on, a hit may answer the query without sharing a word with it."""
    with open_context(Scope(business="tokoku", agent="asisten", home=tmp_path)) as ctx:
        facts.remember(ctx, "Ongkos kirim toko-a ditanggung pembeli.", kind="stable")
        query = "ongkos asuransi garansi"
        assert search.recall(ctx, query, gap_words=True).unmatched == ("asuransi", "garansi")
        monkeypatch.setattr(core.embed, "is_enabled", lambda _cfg: True)
        monkeypatch.setattr(core.embed, "embed_text", lambda *_a, **_k: None)
        found = search.recall(ctx, query, gap_words=True)
        assert found.facts and found.unmatched == ()
        nothing = search.recall(ctx, "asuransi garansi", gap_words=True)
        assert not nothing.facts and nothing.unmatched == ("asuransi", "garansi")
