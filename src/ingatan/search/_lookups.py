"""Batched SQLite lookups for search: edges, neighbors, date windows, and supersede chains."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ingatan.db import conversation_session
from ingatan.scope import Context
from ingatan.search.dates import DateWindow
from ingatan.search.feedback import feedback_for_facts
from ingatan.search.lexical import (
    _IN_WINDOW_SQL,
    _MENTION_OVERLAP_SQL,
    CANDIDATES_PER_SIGNAL,
    _Candidate,
)

if TYPE_CHECKING:
    from ingatan.search.core import FactHit, SignalDetail

# How many `superseded_by` links recall follows from a superseded fact to its live successor.
MAX_SUPERSEDE_CHAIN = 8
# Superseded candidates fetched per signal, apart from the CANDIDATES_PER_SIGNAL live ones.
SUPERSEDED_CANDIDATES_PER_SIGNAL = 10
MAX_RELATED = 3
MAX_HOPS = 2
_RELATED_LOOKUP_CHUNK = 64


def _derived_source_ids_batch(ctx: Context, fact_ids: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Batch-load visible `derived_from` source ids for all `fact_ids` in 1+N_db queries."""
    ids = list(dict.fromkeys(fact_ids))
    if not ids:
        return {}
    rows = ctx.business.execute(
        "SELECT src_id, dst_id FROM edges "
        "WHERE src_id IN (SELECT value FROM json_each(:ids)) AND relation = 'derived_from' "
        "ORDER BY id ASC",
        {"ids": json.dumps(ids)},
    ).fetchall()
    if not rows:
        return {}
    all_dsts = list(dict.fromkeys(str(r["dst_id"]) for r in rows))
    visible: set[str] = set()
    dst_payload = json.dumps(all_dsts)
    for conn in ctx.connections():
        visible.update(
            str(r["id"])
            for r in conn.execute(
                "SELECT id FROM facts WHERE id IN (SELECT value FROM json_each(:ids)) "
                f"AND {ctx.visible_sql(conn)}",
                {"ids": dst_payload, **ctx.params},
            )
        )
    grouped: dict[str, list[str]] = {}
    for edge in rows:
        dst_id = str(edge["dst_id"])
        if dst_id in visible:
            grouped.setdefault(str(edge["src_id"]), []).append(dst_id)
    return {fid: tuple(dsts) for fid, dsts in grouped.items()}


def _derived_source_ids(ctx: Context, fact_id: str) -> tuple[str, ...]:
    """Visible `derived_from` source ids for `fact_id`."""
    return _derived_source_ids_batch(ctx, [fact_id]).get(fact_id, ())


def _exec_touch_sql(conn: sqlite3.Connection, ids: Sequence[str], now: str) -> None:
    """Bump `use_count`, `last_used`, and `last_accessed_at` (failing open on pre-0020 DBs)."""
    try:
        conn.executemany(
            "UPDATE facts SET use_count = use_count + 1, last_used = ?, last_accessed_at = ? "
            "WHERE id = ?",
            [(now, now, fid) for fid in ids],
        )
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "last_accessed_at" not in msg and "no such column" not in msg:
            raise
        conn.executemany(
            "UPDATE facts SET use_count = use_count + 1, last_used = ? WHERE id = ?",
            [(now, fid) for fid in ids],
        )


def _fact_dates_for_pool(pool: Mapping[str, _Candidate]) -> dict[str, list[tuple[str, str]]]:
    """Batch-load extracted calendar dates (`fact_dates`) for facts currently in `pool`."""
    if not pool:
        return {}
    by_conn: dict[int, tuple[sqlite3.Connection, list[tuple[str, int]]]] = {}
    for fid, cand in pool.items():
        seq = cand.row["seq"] if "seq" in set(cand.row.keys()) else None
        if seq is not None:
            by_conn.setdefault(id(cand.conn), (cand.conn, []))[1].append((fid, int(seq)))
    out: dict[str, list[tuple[str, str]]] = {}
    for conn, items in by_conn.values():
        seq_to_fid = {seq: fid for fid, seq in items}
        seqs = list(seq_to_fid)
        for start in range(0, len(seqs), 250):
            chunk = seqs[start : start + 250]
            marks = ",".join("?" for _ in chunk)
            with contextlib.suppress(sqlite3.OperationalError):
                rows = conn.execute(
                    f"SELECT fact_seq, d_start, d_end FROM fact_dates WHERE fact_seq IN ({marks})",
                    chunk,
                ).fetchall()
                for row in rows:
                    fid = seq_to_fid.get(int(row["fact_seq"]))
                    if fid is not None:
                        out.setdefault(fid, []).append((str(row["d_start"]), str(row["d_end"])))
    return out


def _event_dates_batch(
    ordered: Sequence[str], pool: Mapping[str, _Candidate]
) -> dict[str, tuple[str, ...]]:
    """Batch-load formatted `fact_dates` spans for the final top-`limit` fact ids."""
    if not ordered:
        return {}
    by_conn: dict[int, tuple[sqlite3.Connection, list[tuple[str, int]]]] = {}
    for fid in ordered:
        cand = pool.get(fid)
        if cand is None:
            continue
        seq = cand.row["seq"] if "seq" in set(cand.row.keys()) else None
        if seq is not None:
            by_conn.setdefault(id(cand.conn), (cand.conn, []))[1].append((fid, int(seq)))
    out: dict[str, tuple[str, ...]] = {}
    for conn, items in by_conn.values():
        seq_to_fid = {seq: fid for fid, seq in items}
        seqs = list(seq_to_fid)
        marks = ",".join("?" for _ in seqs)
        with contextlib.suppress(sqlite3.OperationalError):
            rows = conn.execute(
                f"SELECT fact_seq, d_start, d_end FROM fact_dates "
                f"WHERE fact_seq IN ({marks}) ORDER BY d_start ASC, d_end ASC",
                seqs,
            ).fetchall()
            grouped: dict[str, list[str]] = {}
            for row in rows:
                fid = seq_to_fid.get(int(row["fact_seq"]))
                if fid is None:
                    continue
                d_start, d_end = str(row["d_start"]), str(row["d_end"])
                span = d_start if d_start == d_end else f"{d_start}..{d_end}"
                bucket = grouped.setdefault(fid, [])
                if span not in bucket:
                    bucket.append(span)
            for fid, spans in grouped.items():
                out[fid] = tuple(spans)
    return out


def _neighbor_map(ctx: Context, fact_ids: Sequence[str]) -> dict[str, list[str]]:
    """The facts linked to each of `fact_ids` in either direction, in the order linked."""
    found: dict[str, list[str]] = {fact_id: [] for fact_id in fact_ids}
    if not found:
        return found
    rows = ctx.business.execute(
        "SELECT src_id, dst_id FROM edges "
        "WHERE src_id IN (SELECT value FROM json_each(:ids)) "
        "OR dst_id IN (SELECT value FROM json_each(:ids)) ORDER BY id ASC",
        {"ids": json.dumps(list(found))},
    ).fetchall()
    for row in rows:
        src, dst = str(row["src_id"]), str(row["dst_id"])
        if src in found:
            found[src].append(dst)
        if dst in found and dst != src:
            found[dst].append(src)
    return found


def _rows_by_id(
    ctx: Context, fact_ids: Sequence[str], validity_sql: str, time_param: str
) -> dict[str, tuple[sqlite3.Connection, sqlite3.Row]]:
    """The valid visible rows among `fact_ids`, from either file (the business file first)."""
    found: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    ids = json.dumps(list(fact_ids))
    for conn in ctx.connections():
        for row in conn.execute(
            "SELECT f.* FROM facts f WHERE f.id IN (SELECT value FROM json_each(:ids)) "
            f"AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')}",
            {"ids": ids, "now": time_param, **ctx.params},
        ):
            found.setdefault(str(row["id"]), (conn, row))
    return found


def _window_membership(pool: Mapping[str, _Candidate], window: DateWindow) -> dict[str, float]:
    """Exact window membership of every fact in `pool`: `{fact_id: date score}`."""
    by_conn: dict[int, tuple[sqlite3.Connection, list[str]]] = {}
    for fid, cand in pool.items():
        by_conn.setdefault(id(cand.conn), (cand.conn, []))[1].append(fid)
    matched: list[tuple[int, str, str]] = []
    for conn, ids in by_conn.values():
        rows = conn.execute(
            f"SELECT f.id, f.valid_from, {_MENTION_OVERLAP_SQL} AS mention_hit "
            "FROM facts f WHERE f.id IN (SELECT value FROM json_each(:ids)) "
            f"AND {_IN_WINDOW_SQL}",
            {
                "ids": json.dumps(ids),
                "w_start": window.start,
                "w_end": window.end,
                "d_start": window.start_date,
                "d_end": window.end_date,
            },
        ).fetchall()
        for row in rows:
            matched.append((int(row["mention_hit"]), str(row["valid_from"]), str(row["id"])))
    matched.sort(key=lambda item: item[2])
    matched.sort(key=lambda item: item[1], reverse=True)
    matched.sort(key=lambda item: item[0], reverse=True)
    return {
        fid: 1_000_000.0 + (100_000.0 if mention_hit else 0.0) - float(idx)
        for idx, (mention_hit, _vf, fid) in enumerate(matched)
    }


def _date_window_matches(
    ctx: Context,
    window: DateWindow,
    validity_sql: str,
    time_param: str,
    category: str | None,
    *,
    limit: int = CANDIDATES_PER_SIGNAL,
) -> dict[str, tuple[sqlite3.Connection, sqlite3.Row, float]]:
    """Up to `limit` visible facts in `window`, newest first across all files."""
    cat_sql = " AND f.category = :category" if category is not None else ""
    combined: list[tuple[int, str, str, sqlite3.Connection, sqlite3.Row]] = []
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, alias="f")
        params: dict[str, Any] = {
            **ctx.params,
            "now": time_param,
            "w_start": window.start,
            "w_end": window.end,
            "d_start": window.start_date,
            "d_end": window.end_date,
            "lim": limit,
        }
        if category is not None:
            params["category"] = category
        rows = conn.execute(
            f"SELECT f.*, {_MENTION_OVERLAP_SQL} AS mention_hit "
            f"FROM facts f WHERE {where} AND {validity_sql}{cat_sql} "
            f"AND {_IN_WINDOW_SQL} "
            "ORDER BY mention_hit DESC, f.valid_from DESC, f.id ASC LIMIT :lim",
            params,
        ).fetchall()
        for row in rows:
            combined.append(
                (int(row["mention_hit"]), str(row["valid_from"]), str(row["id"]), conn, row)
            )
    combined.sort(key=lambda item: item[2])
    combined.sort(key=lambda item: item[1], reverse=True)
    combined.sort(key=lambda item: item[0], reverse=True)
    found: dict[str, tuple[sqlite3.Connection, sqlite3.Row, float]] = {}
    for idx, (mention_hit, _vf, fid, conn, row) in enumerate(combined[:limit]):
        found[fid] = (
            conn,
            row,
            1_000_000.0 + (100_000.0 if mention_hit else 0.0) - float(idx),
        )
    return found


def _live_successors(
    ctx: Context,
    firsts: Mapping[str, str],
    now: str,
    *,
    max_chain: int = MAX_SUPERSEDE_CHAIN,
) -> dict[str, tuple[sqlite3.Row, sqlite3.Connection]]:
    """For each superseded fact id, the live end of its `superseded_by` chain, if it has one."""
    rows: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    absent: set[str] = set()
    frontier = dict(firsts)
    seen: dict[str, set[str]] = {old: {old} for old in firsts}
    found: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    for _ in range(max_chain):
        need = sorted({cur for cur in frontier.values() if cur not in rows and cur not in absent})
        for start in range(0, len(need), 500):
            chunk = need[start : start + 500]
            marks = ",".join(f":i{n}" for n in range(len(chunk)))
            params: dict[str, Any] = {f"i{n}": fid for n, fid in enumerate(chunk)}
            for conn in ctx.connections():
                for row in conn.execute(
                    f"SELECT * FROM facts WHERE id IN ({marks}) AND {ctx.visible_sql(conn)}",
                    {**params, **ctx.params},
                ):
                    rows.setdefault(str(row["id"]), (row, conn))
        absent.update(cur for cur in need if cur not in rows)
        onward: dict[str, str] = {}
        for old, cur in frontier.items():
            entry = rows.get(cur)
            if entry is None or cur in seen[old]:
                continue
            seen[old].add(cur)
            row = entry[0]
            if row["retracted_at"] is not None:
                continue
            if row["superseded_by"] is not None:
                onward[old] = str(row["superseded_by"])
            elif row["valid_from"] <= now and (row["valid_to"] is None or row["valid_to"] > now):
                found[old] = entry
        if not onward:
            break
        frontier = onward
    return found


def _admit_superseded(
    ctx: Context,
    pool: Mapping[str, _Candidate],
    sup_rows: Mapping[str, tuple[sqlite3.Row, sqlite3.Connection]],
    sup_signals: Mapping[str, Mapping[str, float]],
    *,
    now: str,
    category: str | None,
    max_chain: int = MAX_SUPERSEDE_CHAIN,
) -> tuple[list[str], dict[str, tuple[sqlite3.Row, sqlite3.Connection]]]:
    """Which superseded candidates may join the pool, and the live end of each one's chain."""
    ends = _live_successors(
        ctx,
        {fid: str(row["superseded_by"]) for fid, (row, _) in sup_rows.items()},
        now,
        max_chain=max_chain,
    )
    best: dict[str, tuple[float, str]] = {}
    for old, (end_row, _) in ends.items():
        succ = str(end_row["id"])
        if succ in pool:
            continue
        if category is not None and (
            "category" not in set(end_row.keys()) or end_row["category"] != category
        ):
            continue
        key = (-max(sup_signals[old].values()), old)
        if succ not in best or key < best[succ]:
            best[succ] = key
    admitted = sorted(key[1] for key in best.values())
    return admitted, {old: ends[old] for old in admitted}


def _neighbor_turn_rows(
    ctx: Context,
    hits: Sequence[FactHit],
    pool: Mapping[str, _Candidate],
    *,
    seen: set[str],
    validity_sql: str,
    time_param: str,
    limit: int,
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """Fetch up to `limit` valid visible ±1 `source_seq` neighbor turns in the same session."""
    if limit <= 0:
        return []
    found: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    for hit in hits:
        if len(found) >= limit:
            break
        cand = pool.get(hit.id)
        if cand is None:
            continue
        keys = set(cand.row.keys())
        if "source_session" not in keys or "source_seq" not in keys:
            continue
        raw_sess = cand.row["source_session"]
        sess = conversation_session(raw_sess)
        seq_val = cand.row["source_seq"]
        if not sess or seq_val is None:
            continue
        center = int(seq_val)
        adj: list[tuple[int, int, int, sqlite3.Connection, sqlite3.Row]] = []
        params = {
            "sess": sess,
            "prev_seq": center - 1,
            "next_seq": center + 1,
            "center": center,
            "now": time_param,
            **ctx.params,
        }
        for conn in ctx.connections():
            try:
                rows = conn.execute(
                    "SELECT f.*, ABS(f.source_seq - :center) AS dist "
                    "FROM facts f "
                    "WHERE f.source_session = :sess "
                    "AND f.source_seq IN (:prev_seq, :next_seq) "
                    f"AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')} "
                    "ORDER BY dist ASC, f.source_seq ASC, f.seq ASC",
                    params,
                ).fetchall()
            except sqlite3.OperationalError:
                return []
            for row in rows:
                adj.append(
                    (
                        int(row["dist"]),
                        int(row["source_seq"]),
                        int(row["seq"]),
                        conn,
                        row,
                    )
                )
        adj.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, conn, row in adj:
            fid = str(row["id"])
            if fid in seen:
                continue
            seen.add(fid)
            found.append((conn, row))
            if len(found) >= limit:
                break
    return found


def _related_hits(
    ctx: Context,
    hits: Sequence[FactHit],
    validity_sql: str,
    time_param: str,
    *,
    as_of: str | None = None,
    limit: int = MAX_RELATED,
    open_conflicts: set[str] | None = None,
    reference: datetime | None = None,
    pool: Mapping[str, _Candidate] | None = None,
) -> list[FactHit]:
    """Valid visible facts linked to top `hits` via edges or ±1 same-session neighbor turns."""
    from ingatan.search.core import _hit

    if not hits or limit <= 0:
        return []
    seen = {h.id for h in hits}
    collected: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    frontier = [h.id for h in hits]
    for _hop in range(MAX_HOPS):
        neighbors = _neighbor_map(ctx, frontier)
        wanted: list[str] = []
        for fact_id in frontier:
            for other in neighbors.get(fact_id, []):
                if other not in seen:
                    seen.add(other)
                    wanted.append(other)
        reached: list[str] = []
        for start in range(0, len(wanted), _RELATED_LOOKUP_CHUNK):
            chunk = wanted[start : start + _RELATED_LOOKUP_CHUNK]
            rows = _rows_by_id(ctx, chunk, validity_sql, time_param)
            for other in chunk:
                found = rows.get(other)
                if found is None:
                    continue
                collected.append(found)
                reached.append(other)
                if len(collected) >= limit:
                    break
            if len(collected) >= limit:
                break
        if len(collected) >= limit:
            break
        frontier = reached
        if not frontier:
            break
    tagged: list[tuple[sqlite3.Connection, sqlite3.Row, str | None]] = [
        (conn, row, None) for conn, row in collected
    ]
    if ctx.scope.expand_neighbors and pool is not None and len(tagged) < limit:
        turn_rows = _neighbor_turn_rows(
            ctx,
            hits,
            pool,
            seen=seen,
            validity_sql=validity_sql,
            time_param=time_param,
            limit=limit - len(tagged),
        )
        for conn, row in turn_rows:
            tagged.append((conn, row, "neighbor_in_session"))
    if not tagged:
        return []
    rel_ids = [str(row["id"]) for _, row, _ in tagged]
    rel_misleading: set[str] | None = None
    if as_of is None:
        rel_misleading = {
            fid
            for fid, summary in feedback_for_facts(ctx, rel_ids, reference=reference).items()
            if summary.needs_check
        }
    inferred_ids = [
        str(row["id"])
        for _, row, _ in tagged
        if "basis" in set(row.keys()) and row["basis"] == "inferred"
    ]
    derived_by_id = _derived_source_ids_batch(ctx, inferred_ids) if inferred_ids else {}
    return [
        _hit(
            ctx,
            _Candidate(row, conn),
            as_of=as_of,
            open_conflicts=open_conflicts,
            misleading_ids=rel_misleading,
            derived_by_id=derived_by_id,
            relation=rel,
        )
        for conn, row, rel in tagged
    ]


def _swap_superseded(
    ordered: list[str],
    pool: dict[str, _Candidate],
    scores: dict[str, float],
    live: Mapping[str, tuple[sqlite3.Row, sqlite3.Connection]],
    *,
    category: str | None,
    details: dict[str, dict[str, SignalDetail]] | None,
    explain_maps: Sequence[dict[str, float] | None] = (),
) -> tuple[list[str], dict[str, str], list[str]]:
    """`ordered` with every superseded fact replaced, at its place, by its live successor."""
    olds = {fid for fid in ordered if pool[fid].row["superseded_by"] is not None}
    if not olds:
        return ordered, {}, []
    result: list[str] = []
    placed: set[str] = set()
    replaces: dict[str, str] = {}
    added: list[str] = []
    for fid in ordered:
        if fid not in olds:
            if fid not in placed:
                result.append(fid)
                placed.add(fid)
            continue
        entry = live.get(fid)
        if entry is None:
            continue
        row, conn = entry
        succ = str(row["id"])
        if succ in placed:
            continue
        if category is not None and (
            "category" not in set(row.keys()) or row["category"] != category
        ):
            continue
        if succ in pool:
            scores[succ] = max(scores[succ], scores[fid])
        else:
            pool[succ] = _Candidate(row, conn)
            scores[succ] = scores[fid]
            added.append(succ)
            if details is not None and fid in details:
                details[succ] = dict(details[fid])
            for m in explain_maps:
                if m is not None and fid in m:
                    m[succ] = m[fid]
        replaces[succ] = fid
        result.append(succ)
        placed.add(succ)
    return result, replaces, added
