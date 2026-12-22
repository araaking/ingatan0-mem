"""Which words of a recall query match no fact the caller may see.

Only facts that pass the caller's visibility rule are looked at, so a word that exists only
in another agent's private fact is reported exactly like a word that exists nowhere. The
word index document frequencies (`facts_fts_vocab`) count every row of the file, hidden ones
included, so they are not used here.
"""

from __future__ import annotations

import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from ingatan.redact import MARKER, redact
from ingatan.scope import Context
from ingatan.search import stem_en, stem_id
from ingatan.search.aliases import expand_query_with_aliases
from ingatan.search.lexical import MIN_TRIGRAM_LENGTH, _fold, _match, _term_coverage, _tokens
from ingatan.search.stopwords import CONFLICT_NOISE_WORDS, STOPWORDS

__all__ = [
    "MissMemory",
    "content_words",
    "covered_words",
    "gap_words",
    "unmatched_words",
]

MAX_GAP_WORDS = 5
# Weak searches one connection keeps in memory, and for how long.
MAX_MISSES = 5
MISS_TTL_SECONDS = 600.0
# Facts one weak search is offered to, so that one unrelated fact does not use it up.
MAX_OFFERS_PER_MISS = 2
# A fact with this many keywords is not offered more.
MAX_HINTED_KEYWORDS = 20

# A shorter root is too common as a substring to show that a word matched.
_MIN_ROOT_SUBSTRING = 4


def content_words(query: str) -> list[str]:
    """The words of `query` that carry a topic: no stopwords, filler words or bare numbers."""
    words: list[str] = []
    for token in _tokens(query or "", limit=None):
        low = token.casefold()
        if len(low) < 2 or low.isdigit() or low in STOPWORDS or low in CONFLICT_NOISE_WORDS:
            continue
        words.append(token)
    return words


def _variants(word: str) -> list[str]:
    low = _fold(word)
    return list(dict.fromkeys([low, *stem_id.candidates(low), *stem_en.candidates(low)]))


def covered_words(words: Sequence[str], text: str) -> set[str]:
    """The words of `words` that `text` answers, by the word itself or a root of it."""
    _exact, _root, matched = _term_coverage(_fold(text), words, ())
    return {word for index, word in enumerate(words) if index in matched}


def gap_words(
    ctx: Context,
    query: str,
    hit_texts: Sequence[str],
    *,
    validity_sql: str,
    time_param: str,
    superseded_sql: str | None = None,
) -> list[str]:
    """The query words to tell the caller about, or [] when the results are good.

    Results are weak when the words found in no visible fact are at least as many as the
    words the best single hit covers; an empty result is always weak. The words a hit covers
    need no lookup, and the lookups are skipped when they could not make the results weak.
    """
    words = content_words(query)
    covered = [covered_words(words, text) for text in hit_texts]
    best = max((len(found) for found in covered), default=0)
    open_words = [word for word in words if not any(word in found for found in covered)]
    if not open_words or len(open_words) < best:
        return []
    missing = unmatched_words(
        ctx,
        open_words,
        validity_sql=validity_sql,
        time_param=time_param,
        superseded_sql=superseded_sql,
    )
    return missing[:MAX_GAP_WORDS] if len(missing) >= best else []


def unmatched_words(
    ctx: Context,
    words: Sequence[str],
    *,
    validity_sql: str,
    time_param: str,
    superseded_sql: str | None = None,
) -> list[str]:
    """The words of `words` found in no visible fact: not as a word, a root, a part of a
    longer word or a project alias. `superseded_sql` also counts replaced facts, whose old
    wording still leads a recall to the fact that replaced them.
    """
    where = validity_sql if superseded_sql is None else f"(({validity_sql}) OR ({superseded_sql}))"
    missing: list[str] = []
    for word in words:
        variants = _variants(word)
        aliases = expand_query_with_aliases(ctx, unicodedata.normalize("NFC", word))
        tables = (
            ("facts_fts", [word, *variants, *aliases]),
            (
                "facts_tri",
                [
                    term
                    for index, term in enumerate([_fold(word), *variants[1:], *aliases])
                    if len(term) >= (MIN_TRIGRAM_LENGTH if index == 0 else _MIN_ROOT_SUBSTRING)
                ],
            ),
        )
        if not any(
            conn.execute(
                f"SELECT 1 FROM {table} JOIN facts f ON f.seq = {table}.rowid "
                f"WHERE {table} MATCH :q AND {where} AND {ctx.visible_sql(conn, alias='f')} "
                "LIMIT 1",
                {"q": _match(terms), "now": time_param, **ctx.params},
            ).fetchone()
            is not None
            for table, terms in tables
            if terms
            for conn in ctx.connections()
        ):
            missing.append(word)
    return missing


@dataclass(frozen=True)
class _Miss:
    words: tuple[str, ...]
    missing: tuple[str, ...]
    at: float
    # Hashes of the fact texts its words were already offered for; no fact text is kept.
    offered: tuple[int, ...] = ()


class MissMemory:
    """The weak searches of one connection, kept in memory only and never written to disk.

    It is owned by one caller, so it cannot show one agent the queries of another. When a
    fact saved or found soon afterwards holds a word of a weak search, the words that search
    named and the fact lacks are offered back as keywords: once per fact, for two facts at
    most. Nothing is changed here:
    the caller decides whether the fact answers the search.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._misses: list[_Miss] = []

    def note(self, query: str, missing: Sequence[str]) -> None:
        """Remember a weak search. Redacted words are dropped, not kept."""
        clean = redact(query or "").replace(MARKER, " ")
        words = tuple(content_words(clean))
        kept = tuple(word for word in missing if word in words)
        if not kept:
            return
        with self._lock:
            self._misses = [m for m in self._misses if m.words != words]
            self._misses.append(_Miss(words, kept, self._clock()))
            del self._misses[:-MAX_MISSES]

    def after_search(
        self, query: str, missing: Sequence[str], found: tuple[str, Sequence[str]] | None
    ) -> list[str]:
        """Note a weak search, or offer words for the fact a good one put first.

        `found` is the text and keywords of that fact, None when there is nothing to offer
        them to. Returns the offered words.
        """
        if missing:
            self.note(query, missing)
            return []
        return [] if found is None else self.offer(*found, query=query)

    def offer(self, text: str, keywords: Sequence[str], *, query: str | None = None) -> list[str]:
        """The words to add to the fact saying `text`, or [].

        `query` is the later search that found the fact, when it was found and not saved.
        That search has to share a word with the weak one, so an unrelated lookup made soon
        afterwards is not taken for a second try.
        """
        if len(keywords) >= MAX_HINTED_KEYWORDS:
            return []
        now = self._clock()
        blob = " ".join([text, *keywords])
        retry = None if query is None else " ".join(content_words(query))
        with self._lock:
            self._misses = [m for m in self._misses if now - m.at <= MISS_TTL_SECONDS]
            for index in reversed(range(len(self._misses))):
                miss = self._misses[index]
                if hash(text) in miss.offered:
                    continue
                covered = covered_words(miss.words, blob)
                missing = [word for word in miss.missing if word not in covered]
                if not covered or not missing:
                    continue
                if retry is not None and not covered_words(miss.words, retry):
                    continue
                offered = (*miss.offered, hash(text))
                if len(offered) >= MAX_OFFERS_PER_MISS:
                    del self._misses[index]
                else:
                    self._misses[index] = replace(miss, offered=offered)
                return missing
        return []
