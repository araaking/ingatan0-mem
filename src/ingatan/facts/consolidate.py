"""Agent-driven consolidation pass ("dreaming") (F13, D7).

The server decides when housekeeping is due, builds a SQL work list strictly scoped by
`visible_sql` and bounded by a token budget, tracks the cursor per agent, and records every
mutation written during a pass under its `pass_id` so the user can inspect (`ingatan log
--pass N`) or reverse (`ingatan undo --pass N`) the whole pass. Nothing is merged by code.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any

from ingatan import audit, timeutil
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts._util import loads_list, now_iso
from ingatan.scope import Context
from ingatan.search import (
    CONFIDENCE_CHECK_FIRST,
    entity_counts,
    is_valid_sql,
    open_conflict_ids,
)
from ingatan.search.core import (
    GENERIC_ENTITY_FREQ_RATIO,
    GENERIC_ENTITY_MIN_FACTS,
    _extract_variant_codes,  # pyright: ignore[reportPrivateUsage]
    _variant_codes_disjoint,  # pyright: ignore[reportPrivateUsage]
)
from ingatan.search.feedback import misleading_fact_ids
from ingatan.search.stopwords import extract_content_tokens

__all__ = [
    "DEFAULT_CONSOLIDATE_BUDGET",
    "GROUP_MIN_FACTS",
    "MAX_ABANDONED_HOLDS",
    "CheckFirstWorkItem",
    "ConflictWorkItem",
    "ConsolidationWork",
    "CorrectionWorkItem",
    "DueStatus",
    "FinishPassResult",
    "GroupWorkItem",
    "TwinOrSlotWorkItem",
    "abandon_pass",
    "apply_decay",
    "finish_pass",
    "fold_day_notes",
    "is_due",
    "preview_work",
    "render_work_list",
    "start_pass",
]

DEFAULT_CONSOLIDATE_BUDGET = 2000
CHARS_PER_TOKEN = 4
GROUP_MIN_FACTS = 3
MAX_ABANDONED_HOLDS = 3
MAX_CARRY_GROUPS = 50
MAX_DISPLAY_IDS = 10
MAX_DECAY_PER_PASS = 200
FOLD_MIN_JACCARD = 0.40
FOLD_MAX_CHARS = 600
FOLD_MAX_CLUSTER = 6
FOLD_MIN_CLUSTER = 3
_EVIDENCE_RANK = {"user_confirmed": 2, "tool_verified": 1, "unverified": 0}


@dataclass(frozen=True)
class ConflictWorkItem:
    pair_id: int
    a_id: str
    a_text: str
    b_id: str
    b_text: str
    created_at: str


@dataclass(frozen=True)
class CheckFirstWorkItem:
    fact_id: str
    text: str
    tier: str
    reason: str


@dataclass(frozen=True)
class TwinOrSlotWorkItem:
    kind: str  # "twin" | "slot"
    label: str
    fact_ids: tuple[str, ...]
    texts: tuple[str, ...]


@dataclass(frozen=True)
class CorrectionWorkItem:
    episode_id: int
    user_text: str
    assistant_text: str
    created_at: str


@dataclass(frozen=True)
class GroupWorkItem:
    kind: str  # "entity" | "slot"
    label: str
    fact_ids: tuple[str, ...]
    texts: tuple[str, ...]
    max_seq_business: int = 0
    max_seq_global: int = 0
    key: str = ""  # `_group_key` of the group: what a pass stores instead of its label


@dataclass(frozen=True)
class DueStatus:
    due: bool
    new_facts: int
    hours_elapsed: float
    conflicts: int
    check_first: int
    twins: int
    corrections: int
    groups: int

    def __bool__(self) -> bool:
        return self.due

    def brief_line(self) -> str:
        parts: list[str] = []
        if self.conflicts:
            parts.append(f"{self.conflicts} open conflict(s)")
        if self.check_first:
            parts.append(f"{self.check_first} check-first")
        if self.twins:
            parts.append(f"{self.twins} twin/slot duplicate(s)")
        if self.corrections:
            parts.append(f"{self.corrections} correction episode(s)")
        if self.groups:
            parts.append(f"{self.groups} fact group(s) to summarize")
        summary = ", ".join(parts) if parts else "items ready"
        return f"Housekeeping is due: {summary}. Call consolidate()."


@dataclass(frozen=True)
class ConsolidationWork:
    pass_id: int
    conflicts: tuple[ConflictWorkItem, ...]
    check_first: tuple[CheckFirstWorkItem, ...]
    twins: tuple[TwinOrSlotWorkItem, ...]
    corrections: tuple[CorrectionWorkItem, ...]
    groups: tuple[GroupWorkItem, ...]
    cursor_seq: int
    cursor_seq_global: int
    truncated: bool
    text: str


@dataclass(frozen=True)
class FinishPassResult:
    pass_id: int
    cursor_seq: int
    cursor_seq_global: int
    message: str


def _flat(text: str, limit: int = 180) -> str:
    one = " ".join(text.split())
    return one if len(one) <= limit else one[: limit - 1].rstrip() + "…"


def _group_key(kind: str, label: str) -> str:
    """Hash that names a group inside `passes`. The row never holds an entity or slot name."""
    return hashlib.sha256(f"{kind}:{label.casefold()}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class _PassState:
    cursor_seq: int
    cursor_seq_global: int
    last_finished: str | None
    holds: dict[str, int]
    carry: list[dict[str, Any]]  # groups the last settled pass did not show


def _pass_state(ctx: Context) -> _PassState:
    """Cursor, last finish time, abandon counters and carried groups of this agent."""
    row = ctx.business.execute(
        "SELECT cursor_seq, cursor_seq_global, holds FROM passes "
        "WHERE agent = ? ORDER BY id DESC LIMIT 1",
        (ctx.scope.agent,),
    ).fetchone()
    if row is None:
        return _PassState(0, 0, None, {}, [])
    holds_raw = json.loads(str(row["holds"] or "{}"))
    holds = {str(k): int(v) for k, v in holds_raw.items()} if isinstance(holds_raw, dict) else {}
    last_done = ctx.business.execute(
        "SELECT finished_at FROM passes WHERE agent = ? AND status = 'done' "
        "ORDER BY id DESC LIMIT 1",
        (ctx.scope.agent,),
    ).fetchone()
    finished_at = str(last_done["finished_at"]) if last_done and last_done["finished_at"] else None
    # The carry of a pass counts once the pass is settled: done, or abandoned and released.
    carry: list[dict[str, Any]] = []
    for prev in ctx.business.execute(
        "SELECT status, counts FROM passes WHERE agent = ? AND status IN ('done', 'abandoned') "
        "ORDER BY id DESC",
        (ctx.scope.agent,),
    ).fetchall():
        counts = json.loads(str(prev["counts"] or "{}"))
        if prev["status"] == "done" or counts.get("released"):
            raw = counts.get("carry")
            carry = [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []
            break
    return _PassState(
        int(row["cursor_seq"]), int(row["cursor_seq_global"]), finished_at, holds, carry
    )


def _count_new_facts(ctx: Context, cursor_seq: int, cursor_seq_global: int, now: str) -> int:
    n_biz = int(
        ctx.business.execute(
            f"SELECT count(*) FROM facts WHERE seq > :c AND {is_valid_sql()} "
            f"AND {ctx.visible_sql(ctx.business)}",
            {"c": cursor_seq, "now": now, **ctx.params},
        ).fetchone()[0]
    )
    n_glob = int(
        ctx.glob.execute(
            f"SELECT count(*) FROM facts WHERE seq > :c AND {is_valid_sql()} "
            f"AND {ctx.visible_sql(ctx.glob)}",
            {"c": cursor_seq_global, "now": now, **ctx.params},
        ).fetchone()[0]
    )
    return n_biz + n_glob


def _earliest_visible_fact_time(ctx: Context, now: str) -> str | None:
    stamps: list[str] = []
    for conn in ctx.connections():
        row = conn.execute(
            f"SELECT min(created_at) FROM facts WHERE {is_valid_sql()} AND {ctx.visible_sql(conn)}",
            {"now": now, **ctx.params},
        ).fetchone()
        if row is not None and row[0]:
            stamps.append(str(row[0]))
    return min(stamps) if stamps else None


def _collect_work_items(
    ctx: Context,
    *,
    cursor_seq: int,
    cursor_seq_global: int,
    now: str,
    carry: list[dict[str, Any]] | None = None,
) -> tuple[
    list[ConflictWorkItem],
    list[CheckFirstWorkItem],
    list[TwinOrSlotWorkItem],
    list[CorrectionWorkItem],
    list[GroupWorkItem],
    int,
    int,
]:
    """Gather all five work categories strictly through `visible_sql`.

    The last two numbers are the highest visible open seq of the business file and of
    `global.db` (at least the cursors): what a pass has seen.
    """
    # Preload every open visible fact by id for safe, leak-free lookup.
    visible_open: dict[str, tuple[sqlite3.Row, bool]] = {}  # id -> (row, is_global)
    max_seq_biz = cursor_seq
    max_seq_glob = cursor_seq_global
    for conn in ctx.connections():
        is_glob = conn is ctx.glob
        rows = conn.execute(
            f"SELECT * FROM facts WHERE {is_valid_sql()} AND {ctx.visible_sql(conn)} "
            "ORDER BY seq ASC",
            {"now": now, **ctx.params},
        ).fetchall()
        for r in rows:
            visible_open[str(r["id"])] = (r, is_glob)
            if is_glob:
                max_seq_glob = max(max_seq_glob, int(r["seq"]))
            else:
                max_seq_biz = max(max_seq_biz, int(r["seq"]))

    # 1. Open conflicts, oldest first (both facts must be visible and open).
    conflicts: list[ConflictWorkItem] = []
    for pair in ctx.business.execute(
        "SELECT id, fact_a, fact_b, created_at FROM conflicts "
        "WHERE resolved_at IS NULL ORDER BY created_at ASC, id ASC"
    ).fetchall():
        fa = visible_open.get(str(pair["fact_a"]))
        fb = visible_open.get(str(pair["fact_b"]))
        if fa is None or fb is None:
            continue
        conflicts.append(
            ConflictWorkItem(
                pair_id=int(pair["id"]),
                a_id=str(pair["fact_a"]),
                a_text=str(fa[0]["text"]),
                b_id=str(pair["fact_b"]),
                b_text=str(fb[0]["text"]),
                created_at=str(pair["created_at"]),
            )
        )

    # 2. Check-first facts (overdue, sources_changed_at, or misleading feedback: a score at or
    # below `FEEDBACK_CHECK_FIRST`).
    misleading = misleading_fact_ids(ctx, reference=timeutil.parse(now))
    check_first: list[CheckFirstWorkItem] = []
    for fid, (row, _is_glob) in visible_open.items():
        if row["pending_proposal"] is not None:
            continue
        reasons: list[str] = []
        if (
            row["kind"] == "volatile"
            and row["review_after"] is not None
            and str(row["review_after"]) < now
        ):
            reasons.append("overdue")
        if "sources_changed_at" in set(row.keys()) and row["sources_changed_at"] is not None:
            reasons.append("source changed")
        if fid in misleading:
            reasons.append("misleading feedback")
        keys = set(row.keys())
        cat = str(row["category"]) if "category" in keys and row["category"] else "fact"
        is_pinned = bool(row["pinned"]) if "pinned" in keys else False
        if (
            "confidence" in keys
            and row["confidence"] is not None
            and float(row["confidence"]) < CONFIDENCE_CHECK_FIRST
            and cat not in ("rule", "procedure")
            and not is_pinned
        ):
            reasons.append("low confidence, idle")
        if reasons:
            check_first.append(
                CheckFirstWorkItem(
                    fact_id=fid,
                    text=str(row["text"]),
                    tier=str(row["tier"]),
                    reason=", ".join(reasons),
                )
            )

    # 3. Same-text twins (same tier + text_key) and multi-open slots (same tier + slot).
    twins: list[TwinOrSlotWorkItem] = []
    by_text_key: dict[tuple[str, str], list[sqlite3.Row]] = {}
    by_slot: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for row, _ in visible_open.values():
        tier = str(row["tier"])
        tk = str(row["text_key"] or "")
        if tk:
            by_text_key.setdefault((tier, tk), []).append(row)
        sl = str(row["slot"]) if "slot" in set(row.keys()) and row["slot"] else ""
        if sl:
            by_slot.setdefault((tier, sl), []).append(row)
    for (tier, _tk), rows in sorted(by_text_key.items()):
        if len(rows) > 1:
            twins.append(
                TwinOrSlotWorkItem(
                    kind="twin",
                    label=f"same-text ({tier})",
                    fact_ids=tuple(str(r["id"]) for r in rows),
                    texts=tuple(str(r["text"]) for r in rows),
                )
            )
    for (tier, sl), rows in sorted(by_slot.items()):
        if len(rows) > 1:
            twins.append(
                TwinOrSlotWorkItem(
                    kind="slot",
                    label=f"slot {sl} ({tier})",
                    fact_ids=tuple(str(r["id"]) for r in rows),
                    texts=tuple(str(r["text"]) for r in rows),
                )
            )

    # 4. Undigested user corrections (this agent's pending correction episodes only).
    corrections: list[CorrectionWorkItem] = []
    for ep in ctx.business.execute(
        "SELECT id, user_text, assistant_text, created_at FROM episodes "
        "WHERE agent = ? AND status = 'pending' AND signal = 'correction' "
        "ORDER BY id ASC",
        (ctx.scope.agent,),
    ).fetchall():
        corrections.append(
            CorrectionWorkItem(
                episode_id=int(ep["id"]),
                user_text=str(ep["user_text"]),
                assistant_text=str(ep["assistant_text"]),
                created_at=str(ep["created_at"]),
            )
        )

    # 5. Groups: open visible facts sharing an entity or slot (>= 3), from the carry of the
    # last pass (rebuilt from ids that are still open and visible) and from facts above the
    # cursor.
    scope_ents = {ctx.scope.business.casefold(), ctx.scope.agent.casefold()}
    entity_buckets: dict[str, dict[str, tuple[sqlite3.Row, bool]]] = {}
    slot_buckets: dict[str, dict[str, tuple[sqlite3.Row, bool]]] = {}
    entity_display: dict[str, str] = {}

    def _slot_of(row: sqlite3.Row) -> str:
        return str(row["slot"]) if "slot" in set(row.keys()) and row["slot"] else ""

    for item in carry or []:
        kind, key = str(item.get("kind")), str(item.get("k"))
        raw_ids = item.get("ids")
        for fid in [str(i) for i in raw_ids] if isinstance(raw_ids, list) else []:
            hit = visible_open.get(fid)
            if hit is None:
                continue
            if kind == "entity":
                for ent in loads_list(str(hit[0]["entities"])):
                    cf = ent.casefold().strip()
                    if cf and cf not in scope_ents and _group_key("entity", cf) == key:
                        entity_display.setdefault(cf, ent)
                        entity_buckets.setdefault(cf, {})[fid] = hit
            elif kind == "slot":
                sl = _slot_of(hit[0])
                if sl and _group_key("slot", sl) == key:
                    slot_buckets.setdefault(sl, {})[fid] = hit
    for fid, (row, is_glob) in visible_open.items():
        seq = int(row["seq"])
        if is_glob and seq <= cursor_seq_global:
            continue
        if not is_glob and seq <= cursor_seq:
            continue
        for ent in loads_list(str(row["entities"])):
            cf = ent.casefold().strip()
            if cf and cf not in scope_ents:
                entity_display.setdefault(cf, ent)
                entity_buckets.setdefault(cf, {})[fid] = (row, is_glob)
        sl = _slot_of(row)
        if sl:
            slot_buckets.setdefault(sl, {})[fid] = (row, is_glob)

    groups: list[GroupWorkItem] = []
    for gkind, buckets in (("entity", entity_buckets), ("slot", slot_buckets)):
        for bkey, members in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(members) < GROUP_MIN_FACTS:
                continue
            items = list(members.values())
            groups.append(
                GroupWorkItem(
                    kind=gkind,
                    label=entity_display[bkey] if gkind == "entity" else bkey,
                    fact_ids=tuple(members),
                    texts=tuple(str(r["text"]) for r, _ in items),
                    max_seq_business=max((int(r["seq"]) for r, g in items if not g), default=0),
                    max_seq_global=max((int(r["seq"]) for r, g in items if g), default=0),
                    key=_group_key(gkind, bkey),
                )
            )

    return conflicts, check_first, twins, corrections, groups, max_seq_biz, max_seq_glob


def is_due(ctx: Context) -> DueStatus:
    """Whether a consolidation pass is due for `ctx.scope.agent` (read-only)."""
    now = now_iso()
    now_dt = timeutil.parse(now)
    state = _pass_state(ctx)
    cursor_seq, cursor_seq_global = state.cursor_seq, state.cursor_seq_global
    new_facts = _count_new_facts(ctx, cursor_seq, cursor_seq_global, now)
    anchor = state.last_finished or _earliest_visible_fact_time(ctx, now)
    hours_elapsed = (
        max(0.0, (now_dt - timeutil.parse(anchor)).total_seconds() / 3600.0) if anchor else 0.0
    )
    conflicts, check_first, twins, corrections, groups, _, _ = _collect_work_items(
        ctx, cursor_seq=cursor_seq, cursor_seq_global=cursor_seq_global, now=now, carry=state.carry
    )
    has_work = bool(conflicts or check_first or twins or corrections or groups)
    cfg = ctx.scope.consolidate
    due = has_work and new_facts >= cfg.min_new_facts and hours_elapsed >= cfg.min_hours
    return DueStatus(
        due=due,
        new_facts=new_facts,
        hours_elapsed=hours_elapsed,
        conflicts=len(conflicts),
        check_first=len(check_first),
        twins=len(twins),
        corrections=len(corrections),
        groups=len(groups),
    )


def _format_ids(ids: tuple[str, ...]) -> str:
    if len(ids) <= MAX_DISPLAY_IDS:
        return ", ".join(ids)
    shown = ", ".join(ids[:MAX_DISPLAY_IDS])
    return f"{shown} (+{len(ids) - MAX_DISPLAY_IDS} more)"


def render_work_list(
    pass_id: int | None,
    conflicts: list[ConflictWorkItem],
    check_first: list[CheckFirstWorkItem],
    twins: list[TwinOrSlotWorkItem],
    corrections: list[CorrectionWorkItem],
    groups: list[GroupWorkItem],
    *,
    token_budget: int = DEFAULT_CONSOLIDATE_BUDGET,
) -> tuple[
    list[ConflictWorkItem],
    list[CheckFirstWorkItem],
    list[TwinOrSlotWorkItem],
    list[CorrectionWorkItem],
    list[GroupWorkItem],
    bool,
    str,
]:
    """Render the work list within `token_budget`, trimming lower-priority items cleanly.

    `pass_id=None` renders a preview: nothing is open and the header says so.
    """
    char_limit = max(200, token_budget * CHARS_PER_TOKEN)
    if pass_id is None:
        header = (
            "# Consolidation work list (preview)\n"
            "This is a preview: no pass was opened and nothing was written. "
            "Run `ingatan consolidate --start` to open a pass."
        )
    else:
        header = (
            f"# Consolidation pass #{pass_id}\n"
            "Use supersede, confirm, retract, or remember(derived_from=[...]). "
            "Any fact saved while this pass is open must name its sources in derived_from. "
            f"Call consolidate_done(pass_id={pass_id}) when finished."
        )
    lines: list[str] = [header]
    used = len(header)
    truncated = False

    def _try_add_section(title: str, entries: list[tuple[Any, str]]) -> list[Any]:
        nonlocal used, truncated
        if not entries:
            return []
        kept: list[Any] = []
        sec_head = f"\n\n## {title}"
        for item, line in entries:
            cost = len(line) + 1 + (len(sec_head) if not kept else 0)
            if used + cost > char_limit:
                truncated = True
                break
            if not kept:
                lines.append(sec_head)
                used += len(sec_head)
            lines.append(line)
            used += len(line) + 1
            kept.append(item)
        return kept

    kept_conflicts = _try_add_section(
        "Open conflicts (oldest first)",
        [
            (
                c,
                f"- pair #{c.pair_id}: [{c.a_id}] {_flat(c.a_text, 100)} "
                f"<-> [{c.b_id}] {_flat(c.b_text, 100)}",
            )
            for c in conflicts
        ],
    )
    kept_check = _try_add_section(
        "Check first",
        [(c, f"- [{c.fact_id}] ({c.tier}; {c.reason}) {_flat(c.text, 120)}") for c in check_first],
    )
    kept_twins = _try_add_section(
        "Same-text twins & multi-open slots",
        [
            (
                t,
                f"- {_flat(t.label, 60)}: {_format_ids(t.fact_ids)} — {_flat(t.texts[0], 100)}",
            )
            for t in twins
        ],
    )
    kept_corr = _try_add_section(
        "Undigested user corrections",
        [
            (
                ep,
                f"- episode {ep.episode_id} ({ep.created_at[:10]}): {_flat(ep.user_text, 120)}",
            )
            for ep in corrections
        ],
    )
    kept_groups = _try_add_section(
        "Groups to summarize (use remember with derived_from=[...])",
        [
            (
                g,
                f"- {g.kind} '{_flat(g.label, 60)}' ({len(g.fact_ids)} facts: "
                f"{_format_ids(g.fact_ids)}): " + "; ".join(_flat(t, 60) for t in g.texts[:3]),
            )
            for g in groups
        ],
    )
    if not (kept_conflicts or kept_check or kept_twins or kept_corr or kept_groups):
        if truncated:
            lines.append(
                "\n(Work list truncated to token budget; remaining items wait for next pass.)"
            )
        else:
            lines.append("\nNo consolidation work is pending.")
    elif truncated:
        lines.append("\n(Work list truncated to token budget; remaining items wait for next pass.)")
    return (
        kept_conflicts,
        kept_check,
        kept_twins,
        kept_corr,
        kept_groups,
        truncated,
        "\n".join(lines),
    )


def preview_work(ctx: Context, *, token_budget: int = DEFAULT_CONSOLIDATE_BUDGET) -> str:
    """The work list a pass would show now, without opening a pass or writing anything."""
    state = _pass_state(ctx)
    conflicts, check_first, twins, corrections, groups, _, _ = _collect_work_items(
        ctx,
        cursor_seq=state.cursor_seq,
        cursor_seq_global=state.cursor_seq_global,
        now=now_iso(),
        carry=state.carry,
    )
    return render_work_list(
        None, conflicts, check_first, twins, corrections, groups, token_budget=token_budget
    )[-1]


def _hold_abandoned(
    counts: dict[str, Any],
    holds: dict[str, int],
    cursor_seq: int,
    cursor_seq_global: int,
    carry: list[dict[str, Any]],
) -> tuple[int, int, list[dict[str, Any]]]:
    """Count an abandoned pass against the groups it showed (`holds`, changed in place).

    After `MAX_ABANDONED_HOLDS` such passes the stuck pass counts as finished for the
    cursor: it moves to what the pass saw, its carried groups go on, and `counts` gets
    `released`. Returns the new `(cursor_seq, cursor_seq_global, carry)`.
    """
    keys = [str(gk) for gk in counts.get("group_keys") or []]
    for gk in keys:
        holds[gk] = holds.get(gk, 0) + 1
    if any(holds.get(gk, 0) >= MAX_ABANDONED_HOLDS for gk in keys):
        cursor_seq = max(cursor_seq, int(counts.get("seen_max_seq", cursor_seq)))
        cursor_seq_global = max(
            cursor_seq_global, int(counts.get("seen_max_seq_global", cursor_seq_global))
        )
        raw_carry = counts.get("carry")
        carry = [c for c in raw_carry if isinstance(c, dict)] if raw_carry else []
        counts["released"] = True
        for gk in keys:
            holds.pop(gk, None)
    return cursor_seq, cursor_seq_global, carry


def start_pass(
    ctx: Context, *, token_budget: int = DEFAULT_CONSOLIDATE_BUDGET
) -> ConsolidationWork:
    """Open a consolidation pass for the calling agent and return its budgeted work list.

    If a previous pass for this agent was never closed with `finish_pass`, it is marked
    `'abandoned'` and does not move the cursor. After `MAX_ABANDONED_HOLDS` (3) abandoned
    passes that showed the same group, that pass counts as finished for the cursor (it moves
    to what the pass saw and its carried groups go on), so one stuck group cannot stall the
    store. What a pass stores about groups is a hash, never an entity or slot name.
    """
    now = now_iso()
    with transaction(ctx.business):
        state = _pass_state(ctx)
        cursor_seq, cursor_seq_global = state.cursor_seq, state.cursor_seq_global
        holds, carry = state.holds, state.carry
        # Abandon any previously unclosed pass for this agent and bump hold counters.
        open_rows = ctx.business.execute(
            "SELECT id, counts FROM passes WHERE agent = ? AND status = 'open' ORDER BY id ASC",
            (ctx.scope.agent,),
        ).fetchall()
        for prev in open_rows:
            prev_counts = json.loads(str(prev["counts"] or "{}"))
            cursor_seq, cursor_seq_global, carry = _hold_abandoned(
                prev_counts, holds, cursor_seq, cursor_seq_global, carry
            )
            ctx.business.execute(
                "UPDATE passes SET status = 'abandoned', finished_at = ?, counts = ?, "
                "cursor_seq = ?, cursor_seq_global = ?, holds = ? WHERE id = ?",
                (
                    now,
                    json.dumps(prev_counts),
                    cursor_seq,
                    cursor_seq_global,
                    json.dumps(holds),
                    int(prev["id"]),
                ),
            )

        conflicts, check_first, twins, corrections, groups, seen_biz, seen_glob = (
            _collect_work_items(
                ctx,
                cursor_seq=cursor_seq,
                cursor_seq_global=cursor_seq_global,
                now=now,
                carry=carry,
            )
        )
        # Placeholder row to allocate pass_id atomically.
        cur = ctx.business.execute(
            "INSERT INTO passes "
            "(agent, started_at, status, cursor_seq, cursor_seq_global, holds, counts) "
            "VALUES (?, ?, 'open', ?, ?, ?, '{}')",
            (ctx.scope.agent, now, cursor_seq, cursor_seq_global, json.dumps(holds)),
        )
        assert cur.lastrowid is not None
        pass_id = int(cur.lastrowid)

        (
            kept_conflicts,
            kept_check,
            kept_twins,
            kept_corr,
            kept_groups,
            truncated,
            text,
        ) = render_work_list(
            pass_id,
            conflicts,
            check_first,
            twins,
            corrections,
            groups,
            token_budget=token_budget,
        )
        shown = {g.key for g in kept_groups}
        counts_payload: dict[str, Any] = {
            "conflicts": len(kept_conflicts),
            "check_first": len(kept_check),
            "twins": len(kept_twins),
            "corrections": len(kept_corr),
            "groups": len(kept_groups),
            "seen_max_seq": seen_biz,
            "seen_max_seq_global": seen_glob,
            "group_keys": [g.key for g in kept_groups],
            # The process that runs the pass: only its writes are tagged into it (`audit`).
            "pid": os.getpid(),
            # Groups cut off by the budget: offered again by the next pass.
            "carry": [
                {"k": g.key, "kind": g.kind, "ids": list(g.fact_ids)}
                for g in groups
                if g.key not in shown
            ][:MAX_CARRY_GROUPS],
        }
        ctx.business.execute(
            "UPDATE passes SET counts = ? WHERE id = ?",
            (json.dumps(counts_payload), pass_id),
        )

    return ConsolidationWork(
        pass_id=pass_id,
        conflicts=tuple(kept_conflicts),
        check_first=tuple(kept_check),
        twins=tuple(kept_twins),
        corrections=tuple(kept_corr),
        groups=tuple(kept_groups),
        cursor_seq=cursor_seq,
        cursor_seq_global=cursor_seq_global,
        truncated=truncated,
        text=text,
    )


def abandon_pass(ctx: Context, pass_id: int) -> None:
    """Mark an open pass abandoned without moving the cursor (a run that failed).

    Like the abandon of a pass that was never closed, it counts against the groups it
    showed, so a group that makes every run fail (`--llm`) is released after
    `MAX_ABANDONED_HOLDS` runs instead of being offered forever.
    """
    with transaction(ctx.business):
        row = ctx.business.execute(
            "SELECT id, counts, cursor_seq, cursor_seq_global, holds FROM passes "
            "WHERE id = ? AND agent = ? AND status = 'open'",
            (int(pass_id), ctx.scope.agent),
        ).fetchone()
        if row is None:
            return
        counts = json.loads(str(row["counts"] or "{}"))
        holds_raw = json.loads(str(row["holds"] or "{}"))
        holds = (
            {str(k): int(v) for k, v in holds_raw.items()} if isinstance(holds_raw, dict) else {}
        )
        cursor_seq, cursor_seq_global, _ = _hold_abandoned(
            counts,
            holds,
            int(row["cursor_seq"]),
            int(row["cursor_seq_global"]),
            _pass_state(ctx).carry,
        )
        ctx.business.execute(
            "UPDATE passes SET status = 'abandoned', finished_at = ?, counts = ?, "
            "cursor_seq = ?, cursor_seq_global = ?, holds = ? WHERE id = ?",
            (
                now_iso(),
                json.dumps(counts),
                cursor_seq,
                cursor_seq_global,
                json.dumps(holds),
                int(pass_id),
            ),
        )


def finish_pass(ctx: Context, pass_id: int) -> FinishPassResult:
    """Close an open pass and move the agent's cursor to everything the pass saw."""
    now = now_iso()
    with transaction(ctx.business):
        row = ctx.business.execute(
            "SELECT * FROM passes WHERE id = ? AND agent = ?",
            (int(pass_id), ctx.scope.agent),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No consolidation pass {pass_id} for agent '{ctx.scope.agent}'.")
        if row["status"] != "open":
            raise ValidationError(f"Consolidation pass {pass_id} is already {row['status']}.")
        counts = json.loads(str(row["counts"] or "{}"))
        new_cursor_biz = max(int(row["cursor_seq"]), int(counts.get("seen_max_seq", 0)))
        new_cursor_glob = max(
            int(row["cursor_seq_global"]), int(counts.get("seen_max_seq_global", 0))
        )
        ctx.business.execute(
            "UPDATE passes SET status = 'done', finished_at = ?, "
            "cursor_seq = ?, cursor_seq_global = ?, holds = '{}' WHERE id = ?",
            (now, new_cursor_biz, new_cursor_glob, int(pass_id)),
        )
    logged = len(audit.entries(ctx, pass_id=pass_id))
    return FinishPassResult(
        pass_id=int(pass_id),
        cursor_seq=new_cursor_biz,
        cursor_seq_global=new_cursor_glob,
        message=(
            f"Closed consolidation pass #{pass_id} ({logged} logged change(s); "
            f"cursor at seq {new_cursor_biz}/{new_cursor_glob})."
        ),
    )


def apply_decay(ctx: Context) -> int:
    """Decay `facts.confidence` x0.85 for idle, non-rule facts across business & global DBs.

    A fact is idle when it was not accessed for 30+ days
    (`COALESCE(last_accessed_at, last_used, created_at)`). Rules, procedures, and pinned
    facts are never decayed. Only facts visible to `ctx` are touched and each update is
    written to the audit log with `op="decay"`. Bounded to `MAX_DECAY_PER_PASS` per pass.
    Fail-open when `confidence` or `last_accessed_at` columns are absent (pre-0020 open).
    """
    if ctx.scope.read_only:
        return 0
    now = now_iso()
    updated = 0
    try:
        with transaction(ctx.business), transaction(ctx.glob):
            for conn in ctx.connections():
                remaining = MAX_DECAY_PER_PASS - updated
                if remaining <= 0:
                    break
                rows = _select_decay_candidates(ctx, conn, now, remaining)
                for row in rows:
                    old_conf = float(row["confidence"])
                    new_conf = old_conf * 0.85
                    conn.execute(
                        "UPDATE facts SET confidence = ? WHERE id = ?",
                        (new_conf, row["id"]),
                    )
                    audit.write(
                        conn,
                        agent=ctx.scope.agent,
                        **audit.pass_kwargs(ctx),
                        op="decay",
                        fact_id=str(row["id"]),
                        tier=str(row["tier"]),
                        owner=str(row["agent"]),
                        before={"confidence": old_conf},
                        after={"confidence": new_conf, "idle_days": 30},
                    )
                    updated += 1
            return updated
    except sqlite3.OperationalError:
        return 0


def _select_decay_candidates(
    ctx: Context, conn: sqlite3.Connection, now: str, limit: int
) -> list[sqlite3.Row]:
    base_sql = (
        "SELECT id, tier, agent, confidence FROM facts "
        "WHERE confidence > 0.35 "
        "AND category NOT IN ('rule', 'procedure') "
        "AND pinned = 0 "
        "AND superseded_by IS NULL AND valid_to IS NULL AND retracted_at IS NULL "
        f"AND {ctx.visible_sql(conn)} "
    )
    params: dict[str, Any] = {"now": now, "limit": limit, **ctx.params}
    try:
        return conn.execute(
            base_sql + "AND julianday(:now) - julianday("
            "COALESCE(last_accessed_at, last_used, created_at)) >= 30 "
            "ORDER BY seq ASC LIMIT :limit",
            params,
        ).fetchall()
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "last_accessed_at" not in msg:
            return []
        try:
            return conn.execute(
                base_sql + "AND julianday(:now) - julianday(COALESCE(last_used, created_at)) >= 30 "
                "ORDER BY seq ASC LIMIT :limit",
                params,
            ).fetchall()
        except sqlite3.OperationalError:
            return []


def _split_fold_chunks(items: list[sqlite3.Row]) -> list[list[sqlite3.Row]]:
    """Split a cluster into chunks of `FOLD_MIN_CLUSTER..FOLD_MAX_CLUSTER` without 1-2 orphans."""
    n = len(items)
    if n < FOLD_MIN_CLUSTER:
        return []
    chunks: list[list[sqlite3.Row]] = []
    idx = 0
    while n - idx > FOLD_MAX_CLUSTER:
        rem = n - idx
        take = (
            FOLD_MAX_CLUSTER
            if rem - FOLD_MAX_CLUSTER >= FOLD_MIN_CLUSTER
            else rem - FOLD_MIN_CLUSTER
        )
        chunks.append(items[idx : idx + take])
        idx += take
    chunks.append(items[idx:])
    return chunks


@dataclass
class _FoldCluster:
    members: list[sqlite3.Row]
    shared_ents: set[str]
    tokens: set[str]
    member_codes: list[dict[str, set[str]]]


def fold_day_notes(ctx: Context, date: str) -> int:
    """Losslessly fold same-day volatile episodic facts into topic-coherent summaries (G9).

    Excludes open-conflict facts, facts with slots, and facts lacking a non-generic entity.
    Within each `(tier, owner)`, greedily clusters facts sharing >= 1 specific entity,
    content-token Jaccard >= `FOLD_MIN_JACCARD`, and no conflicting SKU/variant codes.
    Splits large clusters into 3..6 item chunks, joins unique snippets losslessly (skipping
    any chunk exceeding `FOLD_MAX_CHARS` rather than truncating), inherits best evidence
    and max confidence, and supersedes each member.
    """
    from ingatan.facts.change import supersede as _supersede
    from ingatan.facts.create import remember as _remember

    if ctx.scope.read_only:
        return 0
    now = now_iso()
    try:
        rows = ctx.business.execute(
            "SELECT * FROM facts "
            f"WHERE substr(valid_from, 1, 10) = :date AND {is_valid_sql()} "
            f"AND {ctx.visible_sql(ctx.business)} "
            "AND category = 'fact' AND kind = 'volatile' AND pinned = 0 AND slot IS NULL "
            "ORDER BY seq ASC LIMIT 200",
            {"date": date, "now": now, **ctx.params},
        ).fetchall()
    except Exception:
        return 0
    if not rows:
        return 0

    doubted = open_conflict_ids(ctx)
    total_valid = sum(
        int(
            conn.execute(
                f"SELECT count(*) FROM facts WHERE {is_valid_sql()} AND {ctx.visible_sql(conn)}",
                {"now": now, **ctx.params},
            ).fetchone()[0]
        )
        for conn in ctx.connections()
    )
    generic = {ctx.scope.business.casefold(), ctx.scope.agent.casefold()}
    if total_valid >= GENERIC_ENTITY_MIN_FACTS:
        counts = entity_counts(ctx, now)
        cutoff = total_valid * GENERIC_ENTITY_FREQ_RATIO
        generic |= {name for name, (_disp, freq) in counts.items() if freq >= cutoff}

    display_by_cf: dict[str, str] = {}
    by_bucket: dict[
        tuple[str, str], list[tuple[sqlite3.Row, set[str], set[str], dict[str, set[str]]]]
    ] = {}
    for row in rows:
        fid = str(row["id"])
        if fid in doubted:
            continue
        tier = str(row["tier"])
        if tier not in ("agent", "business"):
            continue
        if tier != "agent" and ctx.scope.require_approval:
            continue
        raw_ents = [e.strip() for e in loads_list(str(row["entities"])) if e.strip()]
        spec_ents = {e.casefold() for e in raw_ents} - generic
        if not spec_ents:
            continue
        for ent in raw_ents:
            cf = ent.casefold()
            if cf in spec_ents:
                display_by_cf.setdefault(cf, ent)
        owner = str(row["agent"]) if tier == "agent" else ""
        tokens = extract_content_tokens(str(row["text"]))
        codes = _extract_variant_codes(str(row["text"]))
        by_bucket.setdefault((tier, owner), []).append((row, spec_ents, tokens, codes))

    folded = 0
    for (tier, _owner), entries in by_bucket.items():
        clusters: list[_FoldCluster] = []
        for row, spec_ents, tokens, codes in entries:
            placed = False
            for cluster in clusters:
                if not (spec_ents & cluster.shared_ents):
                    continue
                union_len = len(tokens | cluster.tokens)
                jaccard = (len(tokens & cluster.tokens) / union_len) if union_len else 0.0
                if jaccard < FOLD_MIN_JACCARD:
                    continue
                if codes and any(
                    _variant_codes_disjoint(codes, existing_codes)
                    for existing_codes in cluster.member_codes
                    if existing_codes
                ):
                    continue
                cluster.members.append(row)
                cluster.shared_ents &= spec_ents
                cluster.tokens |= tokens
                cluster.member_codes.append(codes)
                placed = True
                break
            if not placed:
                clusters.append(_FoldCluster([row], set(spec_ents), set(tokens), [codes]))

        for cluster in clusters:
            entity_list = [display_by_cf[cf] for cf in sorted(cluster.shared_ents)]
            entity_display = ", ".join(entity_list)
            for sub in _split_fold_chunks(cluster.members):
                unique_snippets = list(
                    dict.fromkeys(str(m["text"]).strip() for m in sub if str(m["text"]).strip())
                )
                if not unique_snippets:
                    continue
                joined = " ; ".join(unique_snippets)
                summary = f"[{date} | {entity_display} ({len(sub)} notes)] {joined}"
                if len(summary) > FOLD_MAX_CHARS:
                    continue
                try:
                    result = _remember(
                        ctx,
                        summary,
                        keywords=["ringkasan", *sorted(cluster.shared_ents)],
                        entities=entity_list,
                        tier=tier,
                        category="fact",
                        basis="inferred",
                        derived_from=[str(m["id"]) for m in sub],
                        check_conflicts=False,
                        dedup=False,
                    )
                except Exception:
                    continue
                if result.fact_id is None:
                    continue
                best_evidence = max(
                    (
                        str(m["evidence"])
                        if "evidence" in set(m.keys()) and m["evidence"]
                        else "unverified"
                        for m in sub
                    ),
                    key=lambda ev: _EVIDENCE_RANK.get(ev, 0),
                )
                max_conf = max(
                    float(m["confidence"])
                    if "confidence" in set(m.keys()) and m["confidence"] is not None
                    else 1.0
                    for m in sub
                )
                try:
                    with transaction(ctx.business):
                        ctx.business.execute(
                            "UPDATE facts SET evidence = ?, confidence = ? WHERE id = ?",
                            (best_evidence, max_conf, result.fact_id),
                        )
                except sqlite3.OperationalError:
                    pass
                for member in sub:
                    try:
                        _supersede(ctx, str(member["id"]), result.fact_id)
                    except Exception:
                        continue
                folded += 1
    return folded
