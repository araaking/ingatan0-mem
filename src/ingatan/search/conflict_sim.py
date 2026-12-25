"""Similarity lookup and conflict-candidate detection (`similar_facts`, delta check)."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ingatan.scope import Context
from ingatan.search import embed
from ingatan.search._cache import (
    _generic_entities,
    _json_list,
    _now,
    _valid_fact_count,
    _write_order,
    is_valid_sql,
)
from ingatan.search.lexical import (
    _FACT_WEIGHTS,
    _WORD,
    MAX_QUERY_TOKENS,
    RRF_K,
    _Candidate,
    _competition_ranks,
    _quoted,
)
from ingatan.search.stopwords import (
    STOPWORDS,
    distinct_dated_snapshots,
    extract_content_tokens,
    extract_figures,
    extract_resource_ids,
)
from ingatan.search.vocab import (
    PreparedRareCandidates,
    _fact_term_dfs_checked,
    prepare_rare_candidates,
    rare_symmetric_diff_veto_prepared,
)

if TYPE_CHECKING:
    from ingatan.search.core import FactHit

MIN_CONFLICT_OVERLAP_RATIO = 0.35
GENERIC_ONLY_OVERLAP_RATIO = 0.50
# similar_facts guards: two facts naming different external resources are a conflict only
# when nearly alike (RESOURCE_ID_OVERRIDE_RATIO); a specific shared entity needs at least
# MIN_CONFLICT_SHARED_TOKENS topic tokens (SHORT_FACT_MAX_TOKENS for tiny facts), while a
# generic-only shared entity needs MIN_GENERIC_SHARED_TOKENS.
RESOURCE_ID_OVERRIDE_RATIO = 0.75
MIN_CONFLICT_SHARED_TOKENS = 2
SHORT_FACT_MAX_TOKENS = 4
MIN_GENERIC_SHARED_TOKENS = 3
# How many lexically closest facts per file `similar_facts` examines in detail. A store with
# fewer facts sharing the entity than this is examined in full.
SIMILAR_CANDIDATE_LIMIT = 200
# The lexical fallback of `similar_facts`, for a new fact that names no entity.
LEXICAL_MIN_SHARED_WORDS = 3
LEXICAL_MIN_OVERLAP_RATIO = 0.85

_VARIANT_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"([A-Za-z]{2,20})"
    r"(?:(?:[-_][A-Za-z0-9]+)*[-_][A-Za-z0-9]*\d[A-Za-z0-9]*|\d+[A-Za-z0-9]*)"
    r"(?![A-Za-z0-9_-]|(?:\.[A-Za-z0-9]))"
)
_VARIANT_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_IGNORED_VARIANT_STEMS = STOPWORDS | frozenset(
    {
        "rp",
        "idr",
        "usd",
        "sgd",
        "myr",
        "eur",
        "gbp",
        "jpy",
        "rm",
        "aud",
        "cad",
        "chf",
        "cny",
        "hkd",
        "krw",
        "thb",
        "vnd",
        "php",
        "jan",
        "januari",
        "january",
        "feb",
        "februari",
        "february",
        "mar",
        "maret",
        "march",
        "apr",
        "april",
        "mei",
        "may",
        "jun",
        "juni",
        "june",
        "jul",
        "juli",
        "july",
        "agu",
        "agust",
        "agustus",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "okt",
        "oktober",
        "oct",
        "october",
        "nov",
        "november",
        "des",
        "desember",
        "dec",
        "december",
    }
)


# FTS5 walks every position of every word of a phrase. A hundred entity names of hundreds of
# words made one `remember` take 20 seconds. The start of a long name finds the same rows and a
# few more, and the caller compares whole names afterwards.
_MAX_PHRASE_WORDS = 8


def _phrase_start(name: str) -> str:
    """`name` up to the end of its `_MAX_PHRASE_WORDS`th word, never inside a word."""
    for count, match in enumerate(_WORD.finditer(name), start=1):
        if count == _MAX_PHRASE_WORDS:
            end = match.end()
            while end < len(name) and (name[end].isalnum() or unicodedata.combining(name[end])):
                end += 1
            return name[:end]
    return name


def _shared_entity_rows(
    ctx: Context, wanted: set[str], topic_tokens: set[str], now: str
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """Valid visible facts whose `entities` column mentions one of `wanted`.

    The word index answers this, so no fact row is read only to be skipped.
    """
    named = sorted(name for name in wanted if _WORD.search(name))[:MAX_QUERY_TOKENS]
    # A name with no letter or digit (an emoji, "++") has no token in the word index.
    symbolic = sorted(wanted - set(named))[:MAX_QUERY_TOKENS]
    found: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    if named:
        phrases = sorted({_quoted(_phrase_start(name)) for name in named})
        ranking = [
            *phrases,
            *(_quoted(token) for token in sorted(topic_tokens)[:MAX_QUERY_TOKENS]),
        ]
        match = f"(entities : ({' OR '.join(phrases)})) AND ({' OR '.join(ranking)})"
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.* FROM facts_fts JOIN facts f ON f.seq = facts_fts.rowid "
                f"WHERE facts_fts MATCH :q AND {is_valid_sql('f')} "
                f"AND {ctx.visible_sql(conn, alias='f')} "
                f"ORDER BY bm25(facts_fts, {_FACT_WEIGHTS}) LIMIT :lim",
                {"q": match, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
            ).fetchall()
            found.extend((conn, row) for row in rows)
    for name in symbolic:
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.* FROM facts f WHERE EXISTS "
                "(SELECT 1 FROM json_each(f.entities) j WHERE trim(j.value) = :name) "
                f"AND {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} LIMIT :lim",
                {"name": name, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
            ).fetchall()
            found.extend((conn, row) for row in rows)
    return found


def _linked_neighbors(ctx: Context, fact_id: str | None) -> set[str]:
    if not fact_id:
        return set()
    rows = ctx.business.execute(
        "SELECT CASE WHEN src_id = :id THEN dst_id ELSE src_id END AS other "
        "FROM edges WHERE src_id = :id OR dst_id = :id",
        {"id": fact_id},
    ).fetchall()
    return {str(r["other"]) for r in rows}


def _lexical_rows(
    ctx: Context, tokens: set[str], now: str
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """The valid visible facts closest by word index to `tokens`, at most
    `SIMILAR_CANDIDATE_LIMIT` per file."""
    named = sorted(tokens)[:MAX_QUERY_TOKENS]
    if not named:
        return []
    match = " OR ".join(_quoted(token) for token in named)
    found: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT f.* FROM facts_fts JOIN facts f ON f.seq = facts_fts.rowid "
            f"WHERE facts_fts MATCH :q AND {is_valid_sql('f')} "
            f"AND {ctx.visible_sql(conn, alias='f')} "
            f"ORDER BY bm25(facts_fts, {_FACT_WEIGHTS}) LIMIT :lim",
            {"q": match, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
        ).fetchall()
        found.extend((conn, row) for row in rows)
    return found


def _extract_variant_codes(text: str) -> dict[str, set[str]]:
    """Map normalized alpha stem -> full alphanumeric code tokens (e.g. `SKU-B101` -> `sku`).

    Ignores currency amounts (`rp18000`), units (`15kg`, `30d`, `24h`, `100ml`, `10rb`, `50k`),
    ISO dates (`2026-01`), single-letter versions (`v1`/`v2`), month markers, and URLs.
    """
    cleaned = _VARIANT_URL_RE.sub(" ", text or "")
    codes: dict[str, set[str]] = {}
    for match in _VARIANT_CODE_RE.finditer(cleaned):
        raw = match.group(0)
        if len(raw) > 32:
            continue
        stem = match.group(1).casefold()
        if stem in _IGNORED_VARIANT_STEMS:
            continue
        codes.setdefault(stem, set()).add(raw.casefold())
    return codes


def _variant_codes_disjoint(
    codes_a: Mapping[str, set[str]], codes_b: Mapping[str, set[str]]
) -> bool:
    """True when two texts share a variant stem with disjoint code sets (distinct SKUs/items)."""
    for stem, values_a in codes_a.items():
        values_b = codes_b.get(stem)
        if values_b and values_a.isdisjoint(values_b):
            return True
    return False


def _words_and_figures(
    text: str, resource_ids: set[str], exclude: frozenset[str]
) -> tuple[set[str], set[str]]:
    """The words of `text` (any length: the `A` of "paket A" is the subject) and its numbers.

    Resource ids are cut out first: the digits inside a sheet id are not figures.
    """
    for rid in resource_ids:
        text = re.sub(re.escape(rid), " ", text, flags=re.IGNORECASE)
    return extract_content_tokens(text, exclude=exclude, min_length=1), extract_figures(text)


def _same_statement_new_figure(
    new: tuple[set[str], set[str]], other: tuple[set[str], set[str]]
) -> bool:
    new_words, new_figures = new
    other_words, other_figures = other
    if not (new_figures - other_figures) or not (other_figures - new_figures):
        return False
    shared = len(new_words & other_words)
    if shared < LEXICAL_MIN_SHARED_WORDS:
        return False
    return shared / max(1, min(len(new_words), len(other_words))) >= LEXICAL_MIN_OVERLAP_RATIO


def similar_facts(
    ctx: Context,
    text: str,
    entities: Sequence[str],
    keywords: Sequence[str],
    *,
    exclude_id: str | None = None,
    linked_ids: Sequence[str] = (),
    query_vec: Sequence[float] | None = None,
    kind: str = "volatile",
    slot: str | None = None,
    limit: int = 3,
) -> list[FactHit]:
    """Valid visible facts that share an entity (or strong semantic meaning) and overlap in topic.

    Filters out generic scope/high-frequency entities, boilerplate words, facts already linked
    as complementary via `edges`, and distinct external resource IDs. Never touches `use_count`.
    """
    wanted = {e.casefold().strip() for e in entities if e.strip()}
    cfg = ctx.scope.embeddings
    profile = embed.similarity_profile(cfg)
    sem_enabled = embed.is_enabled(cfg)
    if limit <= 0:
        return []

    now = _now()
    total = _valid_fact_count(ctx)
    if total == 0:
        return []

    skip_linked = set(linked_ids) | _linked_neighbors(ctx, exclude_id)
    generic = _generic_entities(ctx, total, now)
    generic_words = frozenset(w.casefold() for g in generic for w in _WORD.findall(g))
    new_tokens = extract_content_tokens(text, " ".join(keywords), exclude=generic_words)
    new_res_ids = extract_resource_ids(text)

    vec: list[float] = []
    if sem_enabled:
        vec = (
            list(query_vec)
            if query_vec is not None
            else embed.embed_text(cfg, text, is_query=False) or []
        )

    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    if wanted:
        for conn, row in _shared_entity_rows(ctx, wanted, new_tokens, now):
            candidates.setdefault(str(row["id"]), (conn, row))
    else:
        for conn, row in _lexical_rows(ctx, new_tokens, now):
            candidates.setdefault(str(row["id"]), (conn, row))
    if vec and profile.conflict_strict is not None:
        _, close_rows = embed.semantic_fact_scores(
            ctx,
            text,
            validity_sql=is_valid_sql("f"),
            time_param=now,
            min_similarity=profile.conflict_strict,
            query_vec=vec,
        )
        for fid, pair in close_rows.items():
            candidates.setdefault(fid, pair)
    sem_map = (
        embed.fact_similarities(ctx, ((conn, fid) for fid, (conn, _row) in candidates.items()), vec)
        if vec and candidates
        else {}
    )
    return _score_similar_candidates(
        ctx,
        text=text,
        wanted=wanted,
        generic=generic,
        generic_words=generic_words,
        new_tokens=new_tokens,
        new_res_ids=new_res_ids,
        candidates=candidates,
        sem_map=sem_map,
        profile=profile,
        skip_linked=skip_linked,
        exclude_id=exclude_id,
        kind=kind,
        slot=slot,
        limit=limit,
        lexical_fallback=not wanted,
        total_valid=total,
    )


def similar_facts_after_seq(
    ctx: Context,
    text: str,
    entities: Sequence[str],
    keywords: Sequence[str],
    *,
    min_seq_by_conn: Mapping[sqlite3.Connection, int],
    exclude_id: str | None = None,
    linked_ids: Sequence[str] = (),
    query_vec: Sequence[float] | None = None,
    kind: str = "volatile",
    slot: str | None = None,
    limit: int = 3,
) -> list[FactHit]:
    """Like `similar_facts`, but restricted to facts written since a snapshot watermark."""
    wanted = {e.casefold().strip() for e in entities if e.strip()}
    cfg = ctx.scope.embeddings
    profile = embed.similarity_profile(cfg)
    if limit <= 0:
        return []
    now = _now()
    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    for conn in ctx.connections():
        if conn not in min_seq_by_conn:
            raise ValueError("similar_facts_after_seq needs a watermark for every file")
        min_seq = min_seq_by_conn[conn]
        for row in conn.execute(
            f"SELECT f.* FROM facts f WHERE f.seq > :min_seq AND {is_valid_sql('f')} "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            {"min_seq": min_seq, "now": now, **ctx.params},
        ):
            candidates.setdefault(str(row["id"]), (conn, row))
    if not candidates:
        return []

    vec = list(query_vec) if query_vec else []
    total = _valid_fact_count(ctx)
    if total == 0:
        return []
    skip_linked = set(linked_ids) | _linked_neighbors(ctx, exclude_id)
    generic = _generic_entities(ctx, total, now)
    generic_words = frozenset(w.casefold() for g in generic for w in _WORD.findall(g))
    new_tokens = extract_content_tokens(text, " ".join(keywords), exclude=generic_words)
    new_res_ids = extract_resource_ids(text)
    sem_map = (
        embed.fact_similarities(ctx, ((conn, fid) for fid, (conn, _row) in candidates.items()), vec)
        if vec
        else {}
    )
    return _score_similar_candidates(
        ctx,
        text=text,
        wanted=wanted,
        generic=generic,
        generic_words=generic_words,
        new_tokens=new_tokens,
        new_res_ids=new_res_ids,
        candidates=candidates,
        sem_map=sem_map,
        profile=profile,
        skip_linked=skip_linked,
        exclude_id=exclude_id,
        kind=kind,
        slot=slot,
        limit=limit,
        lexical_fallback=not wanted,
        total_valid=total,
    )


def _score_similar_candidates(
    ctx: Context,
    *,
    text: str,
    wanted: set[str],
    generic: set[str],
    generic_words: frozenset[str],
    new_tokens: set[str],
    new_res_ids: set[str],
    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]],
    sem_map: dict[str, float],
    profile: embed.SimilarityProfile,
    skip_linked: set[str],
    exclude_id: str | None,
    kind: str,
    slot: str | None = None,
    limit: int,
    lexical_fallback: bool = False,
    total_valid: int = 0,
) -> list[FactHit]:
    """The filtering/scoring predicate shared by `similar_facts` and the delta check."""
    from ingatan.search.core import _hit

    new_profile = _words_and_figures(text, new_res_ids, generic_words) if lexical_fallback else None
    new_codes = _extract_variant_codes(text)
    new_rare_prep = prepare_rare_candidates(text) if total_valid >= 3 else None
    scored: list[tuple[float, float, int, int, str, sqlite3.Connection, sqlite3.Row]] = []
    deferred_veto: list[
        tuple[
            tuple[float, float, int, int, str, sqlite3.Connection, sqlite3.Row],
            PreparedRareCandidates,
            set[str],
            set[str],
        ]
    ] = []
    vocab_lookup_terms: set[str] = set()
    for fid, (conn, row) in candidates.items():
        if fid == exclude_id or fid in skip_linked:
            continue
        same_slot = bool(slot and "slot" in set(row.keys()) and row["slot"] == slot)
        cand_text = str(row["text"])
        if not same_slot and new_codes:
            cand_codes = _extract_variant_codes(cand_text)
            if _variant_codes_disjoint(new_codes, cand_codes):
                continue
        row_entities = {e.casefold().strip() for e in _json_list(row["entities"]) if e.strip()}
        shared_ents = wanted & row_entities
        sem_sim = sem_map.get(fid, 0.0)

        close_alone = profile.conflict_strict is not None and sem_sim >= profile.conflict_strict
        if not shared_ents and not close_alone and not lexical_fallback:
            continue

        specific_shared = shared_ents - generic
        shared_ent_words = frozenset(w.casefold() for e in shared_ents for w in _WORD.findall(e))
        cand_tokens = extract_content_tokens(
            cand_text,
            " ".join(_json_list(row["keywords"])),
            exclude=generic_words,
        )
        overlap_all = new_tokens & cand_tokens
        overlap_non_ent = overlap_all - shared_ent_words
        min_len = max(1, min(len(new_tokens), len(cand_tokens)))
        ratio_all = len(overlap_all) / min_len

        cand_res_ids: set[str] | None = None
        if new_res_ids and ratio_all < RESOURCE_ID_OVERRIDE_RATIO:
            cand_res_ids = extract_resource_ids(cand_text)
            if cand_res_ids and new_res_ids.isdisjoint(cand_res_ids):
                continue

        if (
            kind == "volatile"
            and row["kind"] == "volatile"
            and distinct_dated_snapshots(text, cand_text)
        ):
            continue

        new_non_ent = new_tokens - shared_ent_words
        cand_non_ent = cand_tokens - shared_ent_words

        accepted = False
        if close_alone or (specific_shared and sem_sim >= profile.conflict):
            accepted = True
        elif not shared_ents:
            if cand_res_ids is None:
                cand_res_ids = extract_resource_ids(cand_text)
            if new_res_ids and cand_res_ids and new_res_ids.isdisjoint(cand_res_ids):
                continue
            assert new_profile is not None
            accepted = _same_statement_new_figure(
                new_profile, _words_and_figures(cand_text, cand_res_ids, generic_words)
            )
        elif specific_shared:
            if (
                (
                    len(overlap_non_ent) >= MIN_CONFLICT_SHARED_TOKENS
                    and ratio_all >= MIN_CONFLICT_OVERLAP_RATIO
                )
                or (len(overlap_non_ent) >= 1 and min_len <= SHORT_FACT_MAX_TOKENS)
                or (len(new_non_ent) <= 1 and len(cand_non_ent) <= 1 and len(overlap_all) >= 1)
            ):
                accepted = True
        elif (
            shared_ents
            and len(overlap_non_ent) >= MIN_GENERIC_SHARED_TOKENS
            and ratio_all >= GENERIC_ONLY_OVERLAP_RATIO
        ):
            accepted = True

        if not accepted:
            continue

        score_entry = (
            ratio_all,
            sem_sim,
            len(overlap_non_ent),
            len(specific_shared),
            fid,
            conn,
            row,
        )
        if not same_slot and new_rare_prep is not None:
            only_a = new_tokens - cand_tokens - shared_ent_words
            only_b = cand_tokens - new_tokens - shared_ent_words
            if (
                only_a
                and only_b
                and only_a.isdisjoint(new_rare_prep.assignment_tokens)
                and not only_a.isdisjoint(new_rare_prep.candidate_tokens)
            ):
                cand_rare_prep = prepare_rare_candidates(cand_text)
                if only_b.isdisjoint(cand_rare_prep.assignment_tokens) and not only_b.isdisjoint(
                    cand_rare_prep.candidate_tokens
                ):
                    for tok, _ in new_rare_prep.candidates:
                        if tok in only_a:
                            vocab_lookup_terms.add(tok)
                    for tok, _ in cand_rare_prep.candidates:
                        if tok in only_b:
                            vocab_lookup_terms.add(tok)
                    deferred_veto.append((score_entry, cand_rare_prep, only_a, only_b))
                    continue

        scored.append(score_entry)

    if deferred_veto and new_rare_prep is not None:
        dfs, has_vocab = _fact_term_dfs_checked(ctx, sorted(vocab_lookup_terms))
        if not has_vocab:
            scored.extend(item[0] for item in deferred_veto)
        else:
            new_figures = extract_figures(text)
            for score_entry, cand_rare_prep, only_a, only_b in deferred_veto:
                if not rare_symmetric_diff_veto_prepared(
                    ctx,
                    new_rare_prep,
                    cand_rare_prep,
                    only_a,
                    only_b,
                    total_valid=total_valid,
                    dfs=dfs,
                    has_vocab=has_vocab,
                    figures_a=new_figures,
                ):
                    scored.append(score_entry)

    lexical_ranks = _competition_ranks({item[4]: item[0] for item in scored})
    semantic_ranks = _competition_ranks({item[4]: item[1] for item in scored}) if sem_map else {}
    fused = {
        fid: 1.0 / (RRF_K + rank)
        + (1.0 / (RRF_K + semantic_ranks[fid]) if fid in semantic_ranks else 0.0)
        for fid, rank in lexical_ranks.items()
    }
    scored.sort(
        key=lambda item: (-fused[item[4]], -item[2], -item[3], *_write_order(item[6]), item[4])
    )
    return [_hit(ctx, _Candidate(row, conn)) for *_, conn, row in scored[:limit]]
