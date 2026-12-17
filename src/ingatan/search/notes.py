"""Document-note hybrid search (BM25 + trigram + optional semantic + 1-hop companion)."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from ingatan.scope import Context
from ingatan.search import embed
from ingatan.search.lexical import (
    ALIAS_WEIGHT,
    BIGRAM_PHRASE_WEIGHT,
    CANDIDATES_PER_SIGNAL,
    EXPANDED_WEIGHT,
    MIN_NOISE_GATE_QUERY_TOKENS,
    QUALIFIER_WEIGHT,
    RRF_K,
    SEMANTIC_WEIGHT,
    USER_CHUNK_BOOST,
    _bigram_phrases,
    _competition_ranks,
    _fold,
    _is_first_person_user_query,
    _match,
    _term_coverage,
)

# Default maximum number of document excerpts returned alongside hits.
DEFAULT_NOTES_LIMIT = 2
NOTE_TAIL_RATIO = 0.35
MIN_NOTES_FOR_TAIL_GATE = 4

_NOTE_WEIGHTS = "4.0, 1.0"
_NOTE_FTS_WEIGHTS = "4.0, 1.0, 0.5"
_NOTE_TRI_WEIGHTS = "4.0, 1.0"
_PART_SUFFIX_RE = re.compile(r"\s*\(part \d+/\d+\)$")


def _base_heading(heading: str) -> str:
    return _PART_SUFFIX_RE.sub("", heading).strip()


@dataclass(frozen=True)
class NoteHit:
    id: int
    path: str
    heading: str
    text: str


def _notes(
    ctx: Context,
    query: str,
    tokens: list[str],
    non_noise: list[str],
    trigram_tokens: list[str],
    extra: list[str],
    alias_terms: list[str],
    alias_tri: list[str],
    qualifiers: list[str],
    limit: int,
    query_vec: list[float] | None,
) -> list[NoteHit]:
    conn = ctx.business
    rows: dict[int, sqlite3.Row] = {}
    scores: dict[int, float] = {}
    # Each lexical-signal hit's BM25 as a share of the best hit of the same index.
    strength: dict[int, float] = {}
    alias_note_ids: set[int] = set()  # notes that hold an alias phrase
    bigrams = _bigram_phrases(query)
    signals = (
        ("notes_fts", tokens, 1.0, True, False),
        ("notes_tri", trigram_tokens, 1.0, True, False),
        ("notes_fts", bigrams, BIGRAM_PHRASE_WEIGHT, False, False),
        ("notes_fts", alias_terms, ALIAS_WEIGHT, False, True),
        ("notes_tri", alias_tri, ALIAS_WEIGHT, False, True),
        ("notes_fts", qualifiers, QUALIFIER_WEIGHT, False, False),
        ("notes_fts", extra, EXPANDED_WEIGHT, True, False),
        ("notes_tri", extra, EXPANDED_WEIGHT, True, False),
    )
    weights_by_table = {
        "notes_fts": _NOTE_FTS_WEIGHTS,
        "notes_tri": _NOTE_TRI_WEIGHTS,
    }
    for table, toks, weight, tracks_strength, is_alias in signals:
        if not toks:
            continue
        col_weights = weights_by_table[table]
        found = conn.execute(
            f"SELECT n.*, bm25({table}, {col_weights}) AS bm FROM {table} "
            f"JOIN notes n ON n.id = {table}.rowid WHERE {table} MATCH :q "
            "ORDER BY bm LIMIT :lim",
            {"q": _match(toks), "lim": CANDIDATES_PER_SIGNAL},
        ).fetchall()
        top = max((abs(float(row["bm"])) for row in found), default=0.0)
        shares: dict[str, float] = {}
        for row in found:
            nid = int(row["id"])
            rows.setdefault(nid, row)
            share = abs(float(row["bm"])) / top if top > 0.0 else 1.0
            shares[str(nid)] = share
            if is_alias:
                alias_note_ids.add(nid)
            if tracks_strength:
                strength[nid] = max(strength.get(nid, 0.0), share)
        for nid_str, rank in _competition_ranks(shares).items():
            nid = int(nid_str)
            scores[nid] = scores.get(nid, 0.0) + weight / (RRF_K + rank)

    sem_note_ids: set[int] = set()
    if query_vec:
        sem_scores, sem_rows = embed.semantic_note_scores(ctx, query, query_vec=query_vec)
        for nid, row in sem_rows.items():
            rows.setdefault(nid, row)
            sem_note_ids.add(nid)
        for nid_str, rank in _competition_ranks({str(k): v for k, v in sem_scores.items()}).items():
            nid = int(nid_str)
            scores[nid] = scores.get(nid, 0.0) + SEMANTIC_WEIGHT / (RRF_K + rank)

    if not rows:
        return []

    # Drop noise-only notes on multi-term queries and weak tail notes on non-trivial note stores.
    kept_ids = list(rows)
    note_total = int(conn.execute("SELECT count(*) FROM notes").fetchone()[0])
    if len(tokens) >= MIN_NOISE_GATE_QUERY_TOKENS and non_noise:
        note_matched: dict[int, set[int]] = {}
        filtered: list[int] = []
        for nid in kept_ids:
            row = rows[nid]
            date_toks = row["fts_date_tokens"] if "fts_date_tokens" in set(row.keys()) else ""
            exact_n, root_n, idx_n = _term_coverage(
                _fold(f"{row['heading']} {row['text']} {date_toks}"), non_noise, extra
            )
            note_matched[nid] = idx_n
            if nid in sem_note_ids or nid in alias_note_ids or (exact_n + root_n) >= 1:
                filtered.append(nid)
        kept_ids = filtered
        if (
            kept_ids
            and len(non_noise) >= MIN_NOISE_GATE_QUERY_TOKENS
            and note_total >= MIN_NOTES_FOR_TAIL_GATE
            and alias_note_ids.isdisjoint(kept_ids)
            and not any(nid in sem_note_ids for nid in kept_ids)
        ):
            covered: set[int] = set()
            for nid in kept_ids:
                covered.update(note_matched.get(nid, ()))
            if len(covered) <= 1:
                kept_ids = []
    if len(kept_ids) > 1 and note_total >= MIN_NOTES_FOR_TAIL_GATE and strength:
        kept_ids = [
            nid
            for nid in kept_ids
            if nid in sem_note_ids
            or nid in alias_note_ids
            or strength.get(nid, 0.0) >= NOTE_TAIL_RATIO
        ]

    if kept_ids and _is_first_person_user_query(query):
        for nid in kept_ids:
            row = rows[nid]
            if "is_user_chunk" in set(row.keys()) and int(row["is_user_chunk"]):
                scores[nid] *= USER_CHUNK_BOOST

    best = sorted(kept_ids, key=lambda i: (-scores[i], i))[:limit]
    out = [
        NoteHit(id=i, path=rows[i]["path"], heading=rows[i]["heading"], text=rows[i]["text"])
        for i in best
    ]
    companion_added = False
    if best and (len(best) < limit or (limit >= 2 and scores[best[-1]] < 0.55 * scores[best[0]])):
        top_id = best[0]
        best_set = set(best)
        try:
            link_rows = conn.execute(
                "SELECT CASE WHEN note_id = ? THEN target_id ELSE note_id END AS neighbor_id "
                "FROM note_links "
                "WHERE (note_id = ? AND target_id IS NOT NULL) OR target_id = ? "
                "ORDER BY CASE WHEN note_id = ? THEN 0 ELSE 1 END, neighbor_id ASC",
                (top_id, top_id, top_id, top_id),
            ).fetchall()
        except sqlite3.OperationalError:
            link_rows = []
        for lrow in link_rows:
            nid = int(lrow["neighbor_id"])
            if nid in best_set:
                continue
            nrow = rows.get(nid)
            if nrow is None:
                nrow = conn.execute(
                    "SELECT id, path, heading, text FROM notes WHERE id = ?", (nid,)
                ).fetchone()
            if nrow is None:
                continue
            companion = NoteHit(
                id=int(nrow["id"]),
                path=nrow["path"],
                heading=nrow["heading"],
                text=nrow["text"],
            )
            if len(out) >= limit:
                out = out[: limit - 1]
            out.append(companion)
            companion_added = True
            break
    if (
        best
        and not companion_added
        and (len(out) < limit or (limit >= 2 and len(out[0].text) < 500))
    ):
        top_row = rows[best[0]]
        if "chunk_ord" in set(top_row.keys()) and top_row["chunk_ord"] is not None:
            top_ord = int(top_row["chunk_ord"])
            top_path = str(top_row["path"])
            top_base = _base_heading(str(top_row["heading"]))
            out_ids = {n.id for n in out}
            try:
                sib_rows = conn.execute(
                    "SELECT id, path, heading, text, chunk_ord FROM notes "
                    "WHERE path = ? AND chunk_ord IN (?, ?) "
                    "ORDER BY CASE WHEN chunk_ord > ? THEN 0 ELSE 1 END, id ASC",
                    (top_path, top_ord + 1, top_ord - 1, top_ord),
                ).fetchall()
            except sqlite3.OperationalError:
                sib_rows = []
            for srow in sib_rows:
                nid = int(srow["id"])
                if nid in out_ids or _base_heading(str(srow["heading"])) != top_base:
                    continue
                sibling = NoteHit(
                    id=nid,
                    path=srow["path"],
                    heading=srow["heading"],
                    text=srow["text"],
                )
                if len(out) >= limit:
                    out = out[: limit - 1]
                out.append(sibling)
                break
    return out
