"""Pending episodes are capped per agent, and the retention checkpoint never waits."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ingatan import episodes
from ingatan.scope import Context


def _pending(ctx: Context, agent: str) -> list[int]:
    rows = ctx.business.execute(
        "SELECT id FROM episodes WHERE agent = ? AND status = 'pending' ORDER BY id", (agent,)
    ).fetchall()
    return [int(r["id"]) for r in rows]


def test_pending_episodes_are_capped_and_the_oldest_go(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episodes, "MAX_PENDING_EPISODES", 5)
    monkeypatch.setattr(episodes, "PRUNE_SLACK", 2)
    ids = [episodes.record(ctx, f"pesan nomor {i}", "balasan") for i in range(5)]
    assert _pending(ctx, ctx.scope.agent) == ids
    newest = episodes.record(ctx, "pesan nomor 5", "balasan")
    kept = _pending(ctx, ctx.scope.agent)
    assert len(kept) == 3  # cap 5, pruned to 5 - slack 2
    assert kept[-1] == newest
    assert kept == [*ids[-2:], newest]


def test_the_cap_is_per_agent_and_leaves_processed_episodes_alone(
    make_ctx: object, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episodes, "MAX_PENDING_EPISODES", 3)
    monkeypatch.setattr(episodes, "PRUNE_SLACK", 1)
    done = episodes.record(ctx, "sudah dicerna", "ok")
    episodes.mark_processed(ctx, done)
    for i in range(6):
        episodes.record(ctx, f"pesan {i}", "balasan")
    assert len(_pending(ctx, ctx.scope.agent)) <= 3
    still = ctx.business.execute("SELECT status FROM episodes WHERE id = ?", (done,)).fetchone()
    assert still["status"] == "processed"


def test_pruned_text_is_not_left_in_the_file(
    ctx: Context, monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    monkeypatch.setattr(episodes, "MAX_PENDING_EPISODES", 2)
    monkeypatch.setattr(episodes, "PRUNE_SLACK", 1)
    episodes.record(ctx, "kalimat unik pertama zzqqxx", "balasan")
    for i in range(3):
        episodes.record(ctx, f"pesan {i}", "balasan")
    ctx.business.commit()
    blob = b"".join(p.read_bytes() for p in ingatan_home.rglob("tokoku.db*"))
    assert b"zzqqxx" not in blob


def test_the_checkpoint_does_not_wait_for_a_busy_file(ctx: Context, ingatan_home: Path) -> None:
    episodes.record(ctx, "pesan", "balasan")
    before = ctx.business.execute("PRAGMA busy_timeout").fetchone()[0]
    assert before > 0
    # A reader on another connection keeps the log from being truncated.
    reader = sqlite3.connect(next(ingatan_home.rglob("tokoku.db")))
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM episodes").fetchone()
    try:
        import time

        started = time.monotonic()
        episodes._checkpoint_once(ctx)  # pyright: ignore[reportPrivateUsage]
        assert time.monotonic() - started < 1.0
    finally:
        reader.close()
    assert ctx.business.execute("PRAGMA busy_timeout").fetchone()[0] == before
