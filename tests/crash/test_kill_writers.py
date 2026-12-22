"""A writer killed while others write, and a background cycle killed half way."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from tests import crash_harness as h

from ingatan import episodes, facts, timeutil
from ingatan.scope import open_context


@pytest.fixture(autouse=True)
def _clock() -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc))


def test_a_writer_killed_among_others_loses_nothing_acknowledged(tmp_path: Path) -> None:
    home = tmp_path / "t"
    open_context(h.scope(home)).close()
    found = h.statements(home, tmp_path, "write", 3)
    commits = [n for n, text in enumerate(found, 1) if text == "COMMIT"]
    for round_number, kill_at in enumerate((commits[1], commits[1] + 1, commits[0] + 7)):
        store = h.copy(home, tmp_path / f"w{round_number}")
        outputs = h.children(store, "write", ["none", "none", f"sql:{kill_at}"], 8)
        acknowledged = [line for out in outputs for line in out.split() if line.startswith("f_")]
        assert len(acknowledged) >= 16
        h.assert_sound(store)
        with open_context(h.scope(store)) as ctx:
            stored = {r[0] for r in ctx.business.execute("SELECT id FROM facts")}
            logged = {
                r[0] for r in ctx.business.execute("SELECT fact_id FROM log WHERE op = 'create'")
            }
        assert set(acknowledged) <= stored, "an acknowledged write is gone"
        assert stored == logged, "a fact without its log entry, or the reverse"


def _summary(home: Path) -> Any:
    """What matters after a cycle, without the random ids."""
    with open_context(h.scope(home)) as ctx:
        rows = ctx.business.execute(
            "SELECT text, valid_to IS NULL, evidence FROM facts ORDER BY seq"
        ).fetchall()
        receipts = ctx.business.execute("SELECT status FROM episodes ORDER BY id").fetchall()
    return [tuple(r) for r in rows], [r[0] for r in receipts]


def _receipts(home: Path, count: int) -> None:
    with open_context(h.scope(home)) as ctx:
        for _ in range(count):
            episodes.capture_receipt(
                ctx,
                command="pytest tests/api/test_billing.py",
                exit_code=1,
                error="AssertionError: invoice total mismatch",
                session="s1",
            )


def _day_notes(home: Path) -> None:
    with open_context(h.scope(home)) as ctx:
        for when in ("pagi", "siang", "sore"):
            facts.remember(
                ctx,
                f"stok gula pasir gudang Melati dihitung {when} hari ini",
                entities=["gudang Melati"],
                kind="volatile",
                check_conflicts=False,
            )


@pytest.mark.parametrize("work", ["fold", "distil", "distil again"])
def test_a_killed_cycle_is_completed_by_the_next(tmp_path: Path, work: str) -> None:
    """Folding day notes and distilling tool failures take several writes each."""
    template = tmp_path / "t"
    if work == "fold":
        _day_notes(template)
    else:
        _receipts(template, 2)
        if work == "distil again":  # a second procedure that replaces the first
            h.child(template, "sleep", "none")
            _receipts(template, 1)
    done = h.copy(template, tmp_path / "done")
    h.child(done, "sleep", "none")
    expected = _summary(done)
    assert expected != _summary(template)

    def check(home: Path, _kill: str) -> None:
        h.child(home, "sleep", "none")
        assert _summary(home) == expected
        h.assert_sound(home)

    found = h.statements(template, tmp_path, "sleep")
    commits = [n for n, text in enumerate(found, 1) if text == "COMMIT"]
    kills = [f"sql:{n + 1}" for n in commits]
    if len(kills) > 8:
        kills = kills[::2]
    h.kill_each(template, tmp_path, "sleep", kills, check)


def test_a_killed_consolidation_pass_does_not_block_the_next(tmp_path: Path) -> None:
    template = tmp_path / "t"
    _day_notes(template)

    def check(home: Path, _kill: str) -> None:
        h.child(home, "consolidate", "none")
        with open_context(h.scope(home)) as ctx:
            statuses = [r[0] for r in ctx.business.execute("SELECT status FROM passes")]
        assert statuses[-1] == "done" and "open" not in statuses
        h.assert_sound(home)

    found = h.statements(template, tmp_path, "consolidate")
    kills = [f"sql:{n}" for n in h.points(found, sample=3)]
    h.kill_each(template, tmp_path, "consolidate", kills, check)
