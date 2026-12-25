"""Which words of a question count as its topic."""

from __future__ import annotations

import pytest

from ingatan import facts, search
from ingatan.scope import Context
from ingatan.search.stopwords import STOPWORDS


def _save(ctx: Context, *texts: str) -> list[str]:
    saved = [
        facts.remember(ctx, t, tier="business", kind="stable", check_conflicts=False).fact_id
        for t in texts
    ]
    assert all(saved)
    return [str(fact_id) for fact_id in saved]


@pytest.mark.parametrize(
    ("indonesian", "english"),
    [
        ("kenapa", ("why",)),
        ("banyak", ("many", "much")),
        ("beberapa", ("few", "several")),
        ("selama", ("during",)),
        ("karena", ("because",)),
        ("sejak", ("since",)),
        ("setiap", ("every", "each")),
        ("pernah", ("ever",)),
        ("masih", ("still",)),
        ("lagi", ("again",)),
        ("selalu", ("always",)),
        ("sering", ("often",)),
        ("sendiri", ("own",)),
        ("siapa", ("who", "whose", "whom")),
    ],
)
def test_a_function_word_is_one_in_both_languages(
    indonesian: str, english: tuple[str, ...]
) -> None:
    assert indonesian in STOPWORDS
    assert set(english) <= STOPWORDS


def test_question_words_do_not_outrank_the_topic(ctx: Context) -> None:
    # The question is about refunds. "why" and "many" used to be two matches against one.
    answer, *_ = _save(
        ctx,
        "Refunds rose in March after a courier strike, and support answered each one by phone.",
        "Many shops ask why prices rose.",
        "Stock is counted on Friday.",
    )
    hits = search.recall(ctx, "why were there so many refunds", touch=False)
    assert hits.facts[0].id == answer
