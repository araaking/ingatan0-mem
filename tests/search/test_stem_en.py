"""Tests for English inflectional query expansion, stopwords/qualifiers, and date phrases."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingatan import facts, search
from ingatan.scope import Context, Scope, open_context
from ingatan.search import core, stem_en
from ingatan.search.dates import parse_query_date_window


def test_stem_en_inflections_and_plural_chaining() -> None:
    assert "paint" in stem_en.candidates("painting")
    assert "paint" in stem_en.candidates("paintings")
    assert "painted" in stem_en.candidates("paint")
    assert "dance" in stem_en.candidates("dancers")
    assert "hike" in stem_en.candidates("hiking")
    assert "hiking" in stem_en.candidates("hikes")
    assert "activity" in stem_en.candidates("activities")
    assert "activities" in stem_en.candidates("activity")
    assert "draw" in stem_en.candidates("drawings")
    assert "drew" in stem_en.candidates("drawings")
    assert "pay" in stem_en.candidates("paid")
    assert "kids" in stem_en.candidates("kid")


def test_stem_en_guards_short_words_and_light_verbs() -> None:
    # 3-letter words get plural only (no `car` -> `caring`/`cared`).
    assert stem_en.candidates("car") == ("cars",)
    # Ultra-common light verbs are skipped to prevent noisy expansion.
    for word in ("get", "got", "say", "said", "take", "took", "many", "much"):
        assert stem_en.candidates(word) == ()
    # Short 4-letter stems stay out of trigram expansion.
    assert "camp" not in stem_en.tri_candidates("camping")


def test_english_possessives_and_pronoun_i_not_qualifiers() -> None:
    qualifiers = core._qualifier_phrases  # pyright: ignore[reportPrivateUsage]
    bigrams = core._bigram_phrases  # pyright: ignore[reportPrivateUsage]
    assert qualifiers("toko b toko c b toko b") == ["toko b", "toko c"]
    assert qualifiers("ongkir toko a") == ["toko a"]
    assert qualifiers("What do Melanie's kids like?") == []
    assert qualifiers("How much is the painting of a sunset I paid for?") == []
    assert bigrams("What is Caroline's relationship status?") == ["relationship status"]


def test_extended_bilingual_date_phrases() -> None:
    ref = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc)  # Thursday
    cases = [
        ("charity event a month ago", "2026-10-01T00:00:00Z", "2026-10-31T23:59:59Z"),
        ("rapat sebulan lalu", "2026-10-01T00:00:00Z", "2026-10-31T23:59:59Z"),
        ("artist last Friday", "2026-11-06T00:00:00Z", "2026-11-06T23:59:59Z"),
        ("rapat Jumat lalu", "2026-11-06T00:00:00Z", "2026-11-06T23:59:59Z"),
        ("camping in June", "2026-06-01T00:00:00Z", "2026-06-30T23:59:59Z"),
        ("liburan di bulan Desember", "2025-12-01T00:00:00Z", "2025-12-31T23:59:59Z"),
    ]
    for query, start, end in cases:
        win, _ = parse_query_date_window(query, reference=ref, tz_name="UTC")
        assert win is not None, query
        assert (win.start, win.end) == (start, end), query

    # Non-temporal uses stay untouched.
    for query in ("she may go", "lalu lintas kota", "paket ini murah"):
        win, rest = parse_query_date_window(query, reference=ref, tz_name="UTC")
        assert win is None and rest == query


def test_near_date_soft_boost_does_not_leak_into_strict_between(
    ingatan_home: Path, frozen_clock: Any
) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        r_near = facts.remember(
            ctx,
            "Budi watched a documentary yesterday evening.",
            tier="business",
            kind="stable",
            valid_from="2026-05-02T10:00:00Z",
        )
        r_far = facts.remember(
            ctx,
            "Budi watched a documentary at home.",
            tier="business",
            kind="stable",
            valid_from="2026-10-20T10:00:00Z",
        )
        assert r_near.fact_id and r_far.fact_id
        frozen_clock.set(datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc))

        # Soft query date phrase ("1 May 2026") lifts the May 2 (+/-2d) session above October.
        res = search.recall(ctx, "What documentary did Budi watch on 1 May 2026?", explain=True)
        assert res.facts[0].id == r_near.fact_id
        assert "near_date" in res.explanations[r_near.fact_id].signals

        # Strict `between` still excludes May 2 when asking strictly for May 1.
        strict = search.recall(
            ctx,
            "Budi watched documentary",
            between=("2026-05-01", "2026-05-01"),
        )
        assert strict.facts == []


def test_english_morphology_recall_end_to_end(ctx: Context) -> None:
    r = facts.remember(
        ctx,
        "Budi painted a sunset canvas after hiking two trails.",
        tier="business",
        kind="stable",
    )
    assert r.fact_id
    res = search.recall(ctx, "What did Budi paint on his hikes?")
    assert [h.id for h in res.facts[:1]] == [r.fact_id]
