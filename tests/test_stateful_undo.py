"""Seeded stateful test: undoing the newest changes one by one brings every row back.

Two agents (one of them also in approval mode) run random changes on one store. Then every
change since the last thing without an undo is undone, newest first, and after each one the
tables are compared with what they held before that change. The search indexes are compared
with the facts at the end, and a refused call must leave no trace.

Default: 15 seeds. Set `INGATAN_STATEFUL_SEEDS=1000` for a long run.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.conftest import FrozenClock

from ingatan import audit, facts, proposals, timeutil
from ingatan.audit._undo import can_undo_op
from ingatan.errors import IngatanError
from ingatan.facts import consolidate, review
from ingatan.facts.feedback import rate
from ingatan.facts.links import link_facts, set_pinned, unlink_facts
from ingatan.scope import Context, Scope, open_context

DEFAULT_SEEDS = 15
STEPS = 30
THINGS = ("ongkir", "harga kopi", "jam buka", "stok beras")
CITIES = ("Bandung", "Solo", "Medan")
RELATIONS = ("related_to", "part_of", "derived_from")
Snapshot = dict[tuple[object, ...], Any]
# Usage counters are no change of memory; a proposal keeps its `fact_id` for `forget`.
LEFT_OUT = {"last_used", "use_count", "decided_at", "fact_id", "id", "seq"}


def _seeds() -> list[int]:
    raw = os.environ.get("INGATAN_STATEFUL_SEEDS", "").strip()
    return list(range(1, (int(raw) if raw.isdigit() and int(raw) > 0 else DEFAULT_SEEDS) + 1))


def _snapshot(ctx: Context) -> Snapshot:
    keys = {
        "facts": ("id",),
        "conflicts": ("id",),
        "proposals": ("id",),
        "fact_feedback": ("id",),
        "agent_trust": ("agent", "category"),
        "edges": ("src_id", "dst_id", "relation"),
        "fact_dates": ("fact_seq", "d_start", "d_end"),
        "fact_entities": ("fact_seq", "entity_norm"),
    }
    found: Snapshot = {}
    for file, conn in enumerate(ctx.connections()):
        for table, key in keys.items():
            for row in conn.execute(f"SELECT * FROM {table}"):
                values = {k: row[k] for k in row.keys() if k not in LEFT_OUT}  # noqa: SIM118
                found[(file, table, *(row[k] for k in key))] = values
    return found


def _log(ctx: Context) -> list[tuple[int, str]]:
    """`(id, op)` of every entry, in the order they were written."""
    rows = [r for conn in ctx.connections() for r in conn.execute("SELECT id, op, ord FROM log")]
    return [(int(r["id"]), str(r["op"])) for r in sorted(rows, key=lambda r: r["ord"])]


def _change(rng: random.Random, ctx: Context) -> None:
    """One random change by the agent of `ctx`."""
    ids = [r["id"] for conn in ctx.connections() for r in conn.execute("SELECT id FROM facts")]
    waiting = [p.id for p in proposals.pending(ctx)]

    def pick() -> str:
        return rng.choice(ids) if ids else "f_000000000000"

    weights = {"remember": 16, "supersede": 8, "retract": 5, "confirm": 7, "link": 6, "unlink": 3}
    weights |= {"pin": 5, "decide": 7, "rate": 6, "decay": 2, "review": 4}
    op = rng.choices(list(weights), list(weights.values()))[0]
    if op == "remember":
        extra: dict[str, Any] = {}
        if ids and rng.random() < 0.4:
            extra[rng.choice(RELATIONS)] = [pick()]
        if rng.random() < 0.15:
            days = rng.choice((-5, 10))
            extra["valid_from"] = timeutil.iso(timeutil.now() + timedelta(days=days))
        facts.remember(
            ctx,
            f"{rng.choice(THINGS)} ke {rng.choice(CITIES)} {rng.choice((15, 18, 20))} ribu",
            entities=[rng.choice(CITIES)],
            keywords=rng.choice((None, ["tarif"], ["biaya", "kirim"])),
            tier=rng.choice(("agent", "business", "global")),
            kind=rng.choice(("stable", "volatile")),
            pinned=rng.random() < 0.2,
            slot=rng.choice((None, None, "tarif")),
            **extra,
        )
    elif op == "supersede":
        facts.supersede(
            ctx, pick(), rng.choice(waiting) if waiting and rng.random() < 0.3 else pick()
        )
    elif op == "retract":
        facts.retract(ctx, pick(), "salah baca", by_user=rng.random() < 0.5)
    elif op == "confirm":
        facts.confirm(ctx, pick(), f"dicek, berbeda dari {pick()}")
    elif op == "link":
        link_facts(ctx, pick(), pick(), relation=rng.choice(RELATIONS))
    elif op == "unlink":
        unlink_facts(ctx, pick(), pick())
    elif op == "pin":
        set_pinned(ctx, pick(), rng.random() < 0.6)
    elif op == "decide" and waiting:
        (proposals.approve if rng.random() < 0.8 else proposals.reject)(ctx, rng.choice(waiting))
    elif op == "rate":
        rate(ctx, pick(), rng.choice(("helpful", "misleading", "misleading")), session=pick())
    elif op == "decay":
        consolidate.apply_decay(ctx)
    elif op == "review" and (pairs := review.open_pairs(ctx)):
        review.resolve_pair(ctx, rng.choice(pairs), rng.choice(review.ACTIONS))


def _check_marks(ctx: Context) -> None:
    for conn in ctx.connections():
        dangling = conn.execute(
            "SELECT id FROM facts WHERE pending_proposal IS NOT NULL AND pending_proposal "
            "NOT IN (SELECT id FROM proposals WHERE status = 'pending')"
        ).fetchall()
        assert not dangling, f"marked with a decided proposal: {[r['id'] for r in dangling]}"


def _check_indexes(ctx: Context) -> None:
    """What the full-text indexes hold is what the facts say."""
    for conn in ctx.connections():
        rows = conn.execute("SELECT * FROM facts").fetchall()
        want = {
            r["seq"]: (
                r["text"],
                " ".join(json.loads(r["entities"])),
                " ".join(json.loads(r["keywords"])),
            )
            for r in rows
        }
        # On a new connection: SQLite 3.46 calls a sound index malformed on one that was open
        # while another connection made the first secure delete.
        fresh = sqlite3.connect(conn.execute("PRAGMA database_list").fetchone()[2])
        try:
            for table in ("facts_fts", "facts_tri"):
                have = fresh.execute(f"SELECT rowid, text, entities, keywords FROM {table}")
                assert {r[0]: tuple(r[1:]) for r in have} == want
                fresh.execute(f"INSERT INTO {table} ({table}) VALUES ('integrity-check')")
            fresh.rollback()
        finally:
            fresh.close()


def _check_undone(before: Snapshot, after: Snapshot) -> None:
    changed = {key: (row, after.get(key)) for key, row in before.items() if after.get(key) != row}
    assert not changed
    for key in after.keys() - before.keys():
        table, row = key[1], after[key]
        assert table not in ("edges", "fact_feedback", "agent_trust"), key
        if table == "facts":
            assert row["valid_to"] is not None  # a created fact stays, closed
        elif table == "conflicts":
            assert row["resolved_at"] is not None


@pytest.mark.parametrize("seed", _seeds())
def test_undo_newest_first_brings_every_row_back(
    seed: int, tmp_path: Path, frozen_clock: FrozenClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng, ids = random.Random(seed), random.Random(-seed)
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=ids.getrandbits(128), version=4))
    contexts = [
        open_context(Scope("tokoku", agent, tmp_path, require_approval=approval, max_pinned=3))
        for agent, approval in (("agent-a", False), ("agent-a", True), ("agent-b", False))
    ]
    main = contexts[0]
    done: list[tuple[Context, Snapshot, list[int]]] = []
    try:
        for _ in range(STEPS):
            frozen_clock.advance(seconds=rng.choice((0, 0, 1, 1, 60, 86_400, 20 * 86_400)))
            ctx = rng.choice(contexts)
            before, logged = _snapshot(main), _log(main)
            try:
                _change(rng, ctx)
            except IngatanError:
                assert _snapshot(main) == before and _log(main) == logged
                continue
            _check_marks(main)
            new = _log(main)[len(logged) :]
            if any(not can_undo_op(op) for _, op in new):
                done.clear()  # a proposal is rejected, not undone: nothing before it is compared
            elif new:
                done.append((ctx, before, [entry for entry, _ in new]))
        _check_indexes(main)
        for ctx, before, entries in reversed(done):
            for entry in reversed(entries):
                audit.undo(ctx, entry)
            _check_undone(before, _snapshot(main))
            _check_marks(main)
        _check_indexes(main)
    finally:
        for ctx in contexts:
            ctx.close()
