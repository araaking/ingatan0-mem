"""Connection-keyed caches, SQL validity filters, and tiny JSON/row helpers for search."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from typing import Any

from ingatan import timeutil
from ingatan.scope import Context

# Conflict detection tuning (prevents false positives on generic entities and noisy overlaps).
GENERIC_ENTITY_MIN_FACTS = 10
GENERIC_ENTITY_FREQ_RATIO = 0.35

# `_generic_entities` counts every entity of every valid fact: a pass over the whole table
# (about 0.1 s at 50,000 facts), on every recall and every `remember`. Its answer is kept
# until a file changes. `_touch` writes on every recall but never changes an entity, so its
# own writes are left out of the comparison.
_GENERIC_CACHE_MAX = 16
_cache_lock = threading.Lock()
_entity_counts_cache: OrderedDict[
    tuple[object, ...], tuple[tuple[sqlite3.Connection, ...], dict[str, tuple[str, int]]]
] = OrderedDict()
# Exact validity interval `(floor_ts, ceil_ts)` for each key in `_entity_counts_cache`:
# `floor_ts <= stamp < ceil_ts` guarantees no fact became valid or expired since computation.
_entity_counts_bounds: dict[tuple[object, ...], tuple[str, str]] = {}
_entity_df_cache: OrderedDict[
    tuple[object, ...], tuple[tuple[sqlite3.Connection, ...], dict[str, int]]
] = OrderedDict()
_entity_df_bounds: dict[tuple[object, ...], tuple[str, str]] = {}
# Backwards-compatible alias for tests inspecting the entity cache directly.
_generic_cache = _entity_counts_cache
# Auxiliary per-connection caches keyed on `_change_marker` (excluding `_touch` writes).
_aliases_cache: OrderedDict[
    int, tuple[sqlite3.Connection, tuple[int, int], tuple[tuple[str, str], ...]]
] = OrderedDict()
_has_superseded_cache: OrderedDict[
    tuple[object, ...], tuple[tuple[sqlite3.Connection, ...], bool]
] = OrderedDict()
_open_conflicts_pairs_cache: OrderedDict[
    int, tuple[sqlite3.Connection, tuple[int, int], tuple[tuple[str, str], ...]]
] = OrderedDict()
# Rows `_touch` changed, per connection (the connection is kept so its id is not reused).
_usage_writes: OrderedDict[int, tuple[sqlite3.Connection, int]] = OrderedDict()

# Scopes in tie-break order, narrowest first.
_TIER_ORDER = {"agent": 0, "business": 1, "global": 2}


def _now() -> str:
    return timeutil.iso(timeutil.now())


def _json_list(raw: str) -> list[str]:
    value: Any = json.loads(raw)
    return [str(v) for v in value] if isinstance(value, list) else []


def _json_dict(raw: str) -> dict[str, Any]:
    value: Any = json.loads(raw)
    return value if isinstance(value, dict) else {}


def _write_order(row: sqlite3.Row) -> tuple[int, int]:
    """Tie-break for equal facts stamped in the same second (`valid_from` holds whole
    seconds, and a frozen clock stamps every fact alike): the narrower scope first, then
    the later write within its own file. A fact id is random, so ending on the id alone
    made equal facts swap places from one run to the next."""
    keys = set(row.keys())
    tier = _TIER_ORDER.get(row["tier"], len(_TIER_ORDER)) if "tier" in keys else len(_TIER_ORDER)
    seq = -int(row["seq"]) if "seq" in keys and row["seq"] is not None else 0
    return tier, seq


def is_valid_sql(alias: str = "", *, as_of_mode: bool = False) -> str:
    """The validity filter. Bind `:now` to `timeutil.iso(timeutil.now())` (or `as_of`).

    When `as_of_mode` is True (time-travel query), facts that were valid at `:now` are included
    even if they were superseded at a later timestamp. A retracted fact is not: it was
    withdrawn as never true, so it was not valid at any time.
    """
    p = f"{alias}." if alias else ""
    if as_of_mode:
        return (
            f"({p}valid_from <= :now AND ({p}valid_to IS NULL OR {p}valid_to > :now) "
            f"AND {p}retracted_at IS NULL)"
        )
    return (
        f"({p}valid_from <= :now AND ({p}valid_to IS NULL OR {p}valid_to > :now) "
        f"AND {p}superseded_by IS NULL AND {p}retracted_at IS NULL)"
    )


def _only_superseded_sql(alias: str = "f") -> str:
    """Facts closed only by a later version (never retracted ones: those were never true).

    A superseded fact can match a query its replacement does not, because a correction is
    often worded differently. These rows are looked up apart from the live candidates (see
    `_admit_superseded`), so they can never crowd a live fact out of a candidate list.
    """
    p = f"{alias}."
    return f"({p}valid_from <= :now AND {p}superseded_by IS NOT NULL AND {p}retracted_at IS NULL)"


def drop_connection_caches(conn: sqlite3.Connection) -> None:
    """Forget every cache entry that pins `conn` (call when a context is closed).

    Long-lived HTTP processes open and close many contexts; without an explicit drop the
    caches keep closed connections alive until evicted by newer entries.
    """
    with _cache_lock:
        entry = _usage_writes.get(id(conn))
        if entry is not None and entry[0] is conn:
            _usage_writes.pop(id(conn), None)
        alias_entry = _aliases_cache.get(id(conn))
        if alias_entry is not None and alias_entry[0] is conn:
            _aliases_cache.pop(id(conn), None)
        conf_entry = _open_conflicts_pairs_cache.get(id(conn))
        if conf_entry is not None and conf_entry[0] is conn:
            _open_conflicts_pairs_cache.pop(id(conn), None)
        for key in list(_entity_counts_cache):
            if conn in _entity_counts_cache[key][0]:
                _entity_counts_cache.pop(key, None)
                _entity_counts_bounds.pop(key, None)
        for key in list(_entity_df_cache):
            if conn in _entity_df_cache[key][0]:
                _entity_df_cache.pop(key, None)
                _entity_df_bounds.pop(key, None)
        for key in list(_has_superseded_cache):
            if conn in _has_superseded_cache[key][0]:
                _has_superseded_cache.pop(key, None)


def clear_caches() -> None:
    """Drop all connection caches (call on server shutdown)."""
    with _cache_lock:
        _entity_counts_cache.clear()
        _entity_counts_bounds.clear()
        _entity_df_cache.clear()
        _entity_df_bounds.clear()
        _aliases_cache.clear()
        _has_superseded_cache.clear()
        _open_conflicts_pairs_cache.clear()
        _usage_writes.clear()


def _note_usage_writes(conn: sqlite3.Connection, rows: int) -> None:
    with _cache_lock:
        entry = _usage_writes.pop(id(conn), None)
        previous = entry[1] if entry is not None and entry[0] is conn else 0
        _usage_writes[id(conn)] = (conn, previous + rows)
        while len(_usage_writes) > 4 * _GENERIC_CACHE_MAX:
            _usage_writes.popitem(last=False)


def _change_marker(conn: sqlite3.Connection) -> tuple[int, int]:
    """Changes to this file: commits by other connections (`data_version`), and this
    connection's own writes apart from `_touch`'s usage counts."""
    version = int(conn.execute("PRAGMA data_version").fetchone()[0])
    with _cache_lock:
        entry = _usage_writes.get(id(conn))
        usage = entry[1] if entry is not None and entry[0] is conn else 0
    return version, conn.total_changes - usage


def entity_counts(ctx: Context, now: str | None = None) -> dict[str, tuple[str, int]]:
    """Cached `{casefold_entity: (most_common_spelling, valid_fact_count)}` for `ctx`.

    Counted inside SQLite so no fact row is read into Python, and cached until a file
    changes (excluding `_touch` usage writes) or a fact crosses a `valid_from`/`valid_to`
    boundary. Shared by `_generic_entities` and F10 entity-drift hints.
    """
    stamp = now if now is not None else _now()
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache_lock:
        cached = _entity_counts_cache.get(key)
        bounds = _entity_counts_bounds.get(key)
        if (
            cached is not None
            and bounds is not None
            and bounds[0] <= stamp < bounds[1]
            and all(a is b for a, b in zip(cached[0], conns, strict=True))
        ):
            _entity_counts_cache.move_to_end(key)
            return cached[1]
    # Track exact spelling counts per casefolded entity so we return the canonical spelling.
    per_cf: dict[str, dict[str, int]] = {}
    floor_ts = ""
    ceil_ts = "\uffff"
    for conn in conns:
        rows = conn.execute(
            "SELECT j.value AS entity, count(DISTINCT f.seq) AS n "
            "FROM facts f, json_each(f.entities) j "
            f"WHERE {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} "
            "GROUP BY j.value",
            {"now": stamp, **ctx.params},
        )
        for row in rows:
            raw_name = str(row["entity"]).strip()
            cf = raw_name.casefold()
            if cf:
                bucket = per_cf.setdefault(cf, {})
                bucket[raw_name] = bucket.get(raw_name, 0) + int(row["n"])
        b_row = conn.execute(
            "SELECT "
            "  max(CASE WHEN f.valid_from <= :now THEN f.valid_from END) AS max_vf_past, "
            "  max(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to <= :now "
            "    THEN f.valid_to END) AS max_vt_past, "
            "  min(CASE WHEN f.valid_from > :now THEN f.valid_from END) AS min_vf_future, "
            "  min(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to > :now "
            "    THEN f.valid_to END) AS min_vt_future "
            f"FROM facts f WHERE f.superseded_by IS NULL AND f.retracted_at IS NULL "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            {"now": stamp, **ctx.params},
        ).fetchone()
        if b_row is not None:
            for past_val in (b_row["max_vf_past"], b_row["max_vt_past"]):
                if past_val is not None and str(past_val) > floor_ts:
                    floor_ts = str(past_val)
            for fut_val in (b_row["min_vf_future"], b_row["min_vt_future"]):
                if fut_val is not None and str(fut_val) < ceil_ts:
                    ceil_ts = str(fut_val)
    result: dict[str, tuple[str, int]] = {}
    for cf, spellings in per_cf.items():
        total_n = sum(spellings.values())
        best_spelling = max(spellings.items(), key=lambda kv: (kv[1], kv[0]))[0]
        result[cf] = (best_spelling, total_n)
    with _cache_lock:
        _entity_counts_cache[key] = (conns, result)
        _entity_counts_bounds[key] = (floor_ts, ceil_ts)
        _entity_counts_cache.move_to_end(key)
        while len(_entity_counts_cache) > _GENERIC_CACHE_MAX:
            evicted_key, _ = _entity_counts_cache.popitem(last=False)
            _entity_counts_bounds.pop(evicted_key, None)
    return result


def entity_doc_freqs(ctx: Context, now: str | None = None) -> dict[str, int]:
    """Cached `{entity_norm: df}` via `fact_entities` (pre-0023 `json_each` fallback)."""
    stamp = now if now is not None else _now()
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache_lock:
        cached = _entity_df_cache.get(key)
        bounds = _entity_df_bounds.get(key)
        if (
            cached is not None
            and bounds is not None
            and bounds[0] <= stamp < bounds[1]
            and all(a is b for a, b in zip(cached[0], conns, strict=True))
        ):
            _entity_df_cache.move_to_end(key)
            return cached[1]

    counts: dict[str, int] = {}
    floor_ts = ""
    ceil_ts = "\uffff"
    params = {"now": stamp, **ctx.params}
    for conn in conns:
        try:
            rows = conn.execute(
                "SELECT fe.entity_norm AS entity_norm, COUNT(*) AS df "
                "FROM fact_entities fe "
                "JOIN facts f ON f.seq = fe.fact_seq "
                f"WHERE {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} "
                "GROUP BY fe.entity_norm",
                params,
            )
        except sqlite3.OperationalError:
            rows = conn.execute(
                "SELECT lower(trim(j.value)) AS entity_norm, count(DISTINCT f.seq) AS df "
                "FROM facts f, json_each(f.entities) j "
                f"WHERE {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} "
                "AND typeof(j.value) = 'text' AND trim(j.value) != '' "
                "GROUP BY entity_norm",
                params,
            )
        for row in rows:
            norm = str(row["entity_norm"]).strip()
            if norm:
                counts[norm] = counts.get(norm, 0) + int(row["df"])
        b_row = conn.execute(
            "SELECT "
            "  max(CASE WHEN f.valid_from <= :now THEN f.valid_from END) AS max_vf_past, "
            "  max(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to <= :now "
            "    THEN f.valid_to END) AS max_vt_past, "
            "  min(CASE WHEN f.valid_from > :now THEN f.valid_from END) AS min_vf_future, "
            "  min(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to > :now "
            "    THEN f.valid_to END) AS min_vt_future "
            f"FROM facts f WHERE f.superseded_by IS NULL AND f.retracted_at IS NULL "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            params,
        ).fetchone()
        if b_row is not None:
            for past_val in (b_row["max_vf_past"], b_row["max_vt_past"]):
                if past_val is not None and str(past_val) > floor_ts:
                    floor_ts = str(past_val)
            for fut_val in (b_row["min_vf_future"], b_row["min_vt_future"]):
                if fut_val is not None and str(fut_val) < ceil_ts:
                    ceil_ts = str(fut_val)

    with _cache_lock:
        _entity_df_cache[key] = (conns, counts)
        _entity_df_bounds[key] = (floor_ts, ceil_ts)
        _entity_df_cache.move_to_end(key)
        while len(_entity_df_cache) > _GENERIC_CACHE_MAX:
            evicted_key, _ = _entity_df_cache.popitem(last=False)
            _entity_df_bounds.pop(evicted_key, None)
    return counts


def _generic_entities(ctx: Context, total: int, now: str) -> set[str]:
    """Entities that represent the scope or appear too widely to signal a conflict."""
    generic = {ctx.scope.business.casefold(), ctx.scope.agent.casefold()}
    if total < GENERIC_ENTITY_MIN_FACTS:
        return generic
    counts = entity_counts(ctx, now)
    cutoff = total * GENERIC_ENTITY_FREQ_RATIO
    frequent = {name for name, (_disp, freq) in counts.items() if freq >= cutoff}
    return generic | frequent


def _valid_fact_count(
    ctx: Context, validity_sql: str | None = None, time_param: str | None = None
) -> int:
    """How many visible facts the search runs over: valid now, or at `time_param` by
    `validity_sql` (written for the alias `f`) for a point-in-time or closed-fact recall."""
    where = validity_sql if validity_sql is not None else is_valid_sql("f")
    when = time_param if time_param is not None else _now()
    total = 0
    for conn in ctx.connections():
        total += int(
            conn.execute(
                f"SELECT count(*) FROM facts f WHERE {where} "
                f"AND {ctx.visible_sql(conn, alias='f')}",
                {"now": when, **ctx.params},
            ).fetchone()[0]
        )
    return total


def _has_superseded(ctx: Context) -> bool:
    """True when any visible fact is superseded (cached per DB change marker)."""
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache_lock:
        cached = _has_superseded_cache.get(key)
        if cached is not None and all(a is b for a, b in zip(cached[0], conns, strict=True)):
            _has_superseded_cache.move_to_end(key)
            return cached[1]
    found = False
    for conn in conns:
        row = conn.execute(
            "SELECT 1 FROM facts f WHERE f.superseded_by IS NOT NULL AND f.retracted_at IS NULL "
            f"AND {ctx.visible_sql(conn, alias='f')} LIMIT 1",
            ctx.params,
        ).fetchone()
        if row is not None:
            found = True
            break
    with _cache_lock:
        _has_superseded_cache[key] = (conns, found)
        _has_superseded_cache.move_to_end(key)
        while len(_has_superseded_cache) > _GENERIC_CACHE_MAX:
            _has_superseded_cache.popitem(last=False)
    return found


def _cached_aliases(ctx: Context) -> tuple[tuple[str, str], ...]:
    """Cached `(term, canonical)` rows from `ctx.business.aliases`, invalidated on DB writes."""
    conn = ctx.business
    marker = _change_marker(conn)
    with _cache_lock:
        cached = _aliases_cache.get(id(conn))
        if cached is not None and cached[0] is conn and cached[1] == marker:
            _aliases_cache.move_to_end(id(conn))
            return cached[2]
    rows = conn.execute("SELECT term, canonical FROM aliases").fetchall()
    pairs = tuple((str(r["term"]), str(r["canonical"])) for r in rows)
    with _cache_lock:
        _aliases_cache[id(conn)] = (conn, marker, pairs)
        _aliases_cache.move_to_end(id(conn))
        while len(_aliases_cache) > _GENERIC_CACHE_MAX:
            _aliases_cache.popitem(last=False)
    return pairs


def _in_open_conflict(ctx: Context, fact_id: str) -> bool:
    """An unresolved pair counts only while the other fact is still valid and visible."""
    now = _now()
    rows = ctx.business.execute(
        "SELECT CASE WHEN fact_a = :id THEN fact_b ELSE fact_a END AS other FROM conflicts "
        "WHERE resolved_at IS NULL AND (fact_a = :id OR fact_b = :id)",
        {"id": fact_id},
    ).fetchall()
    for r in rows:
        for conn in ctx.connections():
            hit = conn.execute(
                f"SELECT 1 FROM facts WHERE id = :other AND {is_valid_sql()} "
                f"AND {ctx.visible_sql(conn)}",
                {"other": r["other"], "now": now, **ctx.params},
            ).fetchone()
            if hit is not None:
                return True
    return False


def _open_conflict_ids(ctx: Context) -> set[str]:
    """Every fact whose status would say `possible conflict`, found in one pass.

    The rule of `_in_open_conflict`: an unresolved pair counts for a fact only while the
    other fact of the pair is still valid and visible to the caller. Pairs live in the
    business file; the facts they name may be in either file.
    """
    biz = ctx.business
    marker = _change_marker(biz)
    with _cache_lock:
        cached_pairs = _open_conflicts_pairs_cache.get(id(biz))
        if cached_pairs is not None and cached_pairs[0] is biz and cached_pairs[1] == marker:
            _open_conflicts_pairs_cache.move_to_end(id(biz))
            pairs = cached_pairs[2]
        else:
            pairs = None
    if pairs is None:
        pairs = tuple(
            (str(row["fact_a"]), str(row["fact_b"]))
            for row in biz.execute("SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL")
        )
        with _cache_lock:
            _open_conflicts_pairs_cache[id(biz)] = (biz, marker, pairs)
            _open_conflicts_pairs_cache.move_to_end(id(biz))
            while len(_open_conflicts_pairs_cache) > _GENERIC_CACHE_MAX:
                _open_conflicts_pairs_cache.popitem(last=False)
    if not pairs:
        return set()
    named = json.dumps(sorted({fact_id for pair in pairs for fact_id in pair}))
    live: set[str] = set()
    for conn in ctx.connections():
        live.update(
            str(row["id"])
            for row in conn.execute(
                "SELECT id FROM facts WHERE id IN (SELECT value FROM json_each(:ids)) "
                f"AND {is_valid_sql()} AND {ctx.visible_sql(conn)}",
                {"ids": named, "now": _now(), **ctx.params},
            )
        )
    # Both must be live: a fact the caller cannot see is never named, not even here.
    return {fact_id for pair in pairs if live.issuperset(pair) for fact_id in pair}


open_conflict_ids = _open_conflict_ids
