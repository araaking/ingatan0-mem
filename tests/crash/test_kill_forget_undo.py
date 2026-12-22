"""A process killed during `forget` or `undo`: nothing is half done that cannot be finished."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from tests import crash_harness as h

from ingatan import audit, facts, timeutil
from ingatan.scope import open_context

SECRET = "rahasia zzqxwv diskon gudang belakang"


@pytest.fixture(autouse=True)
def _clock() -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc))


def _store(home: Path, tier: str) -> str:
    """A fact with the secret, quoted by a captured turn, beside a similar fact."""
    with open_context(h.scope(home)) as ctx:
        secret = facts.remember(ctx, SECRET, tier=tier, keywords=["diskon"], kind="stable")
        facts.remember(ctx, "catatan lain soal diskon gudang", tier=tier, kind="stable")
        ctx.business.execute(
            "INSERT INTO episodes (agent, session, user_text, assistant_text, status, created_at) "
            "VALUES ('claude-code', 's', ?, 'ok', 'pending', '2026-11-11T09:00:00Z')",
            (SECRET,),
        )
    assert secret.fact_id
    return secret.fact_id


def _has(home: Path, fact_id: str) -> bool:
    with open_context(h.scope(home)) as ctx:
        return any(
            conn.execute("SELECT 1 FROM facts WHERE id = ?", (fact_id,)).fetchone()
            for conn in ctx.connections()
        )


@pytest.mark.parametrize("tier", ["agent", "global"])
def test_forget_is_finished_or_can_be_run_again(tmp_path: Path, tier: str) -> None:
    template = tmp_path / "t"
    fact_id = _store(template, tier)
    before = h.state(template)
    done = h.copy(template, tmp_path / "done")
    h.child(done, "forget", "none", fact_id)
    after = h.state(done)
    assert h.bytes_present(done, SECRET) == []

    def check(home: Path, kill: str) -> None:
        left = h.bytes_present(home, SECRET)
        # A server that stays open never runs the clean-up of the last close, so whatever
        # is still on disk must be marked as owed (or the fact still be there to forget).
        marked = any(home.glob(".*.scrub"))
        if not _has(home, fact_id):  # opening the store completes the scrub
            assert not left or marked, f"bytes in {left} and no marker: nothing would finish"
            assert h.state(home) == after
        else:
            # Not committed, or (global fact) only the business file was: run it again.
            if tier == "agent":
                assert h.state(home) == before
            h.child(home, "forget", "none", fact_id)
            assert not _has(home, fact_id)
            state = h.state(home)
            for table in after:
                if not table.endswith(".log"):
                    assert state[table] == after[table], table
        h.assert_sound(home)
        assert h.bytes_present(home, SECRET) == []

    found = h.statements(template, tmp_path, "forget", fact_id)
    kills = [f"sql:{n}" for n in h.points(found, sample=5)]
    h.kill_each(template, tmp_path, "forget", kills, check, lambda _home: fact_id)


def test_forget_removes_a_rendered_rules_file_even_when_killed(tmp_path: Path) -> None:
    template = tmp_path / "t"
    fact_id = _store(template, "business")
    (template / "tokoku.AGENTS.md").write_text(f"- {SECRET}\n", encoding="utf-8")
    found = h.statements(template, tmp_path, "forget", fact_id)
    commit = next(n for n, text in enumerate(found, 1) if text == "COMMIT")

    def check(home: Path, _kill: str) -> None:
        assert not (home / "tokoku.AGENTS.md").exists()

    h.kill_each(template, tmp_path, "forget", [f"sql:{commit + 1}"], check, lambda _home: fact_id)


def test_undo_of_a_global_change_is_finished_or_can_be_run_again(tmp_path: Path) -> None:
    template = tmp_path / "t"
    with open_context(h.scope(template)) as ctx:
        old = facts.remember(ctx, "ongkir ke kota lama 12 ribu", tier="global", kind="stable")
        new = facts.remember(ctx, "ongkir ke kota lama 15 ribu", tier="global", kind="stable")
        assert old.fact_id and new.fact_id
        facts.supersede(ctx, old.fact_id, new.fact_id)
        entry = [e for e in audit.entries(ctx) if e.op == "supersede"][-1].id
    before = h.state(template)
    done = h.copy(template, tmp_path / "done")
    h.child(done, "undo", "none", entry)
    after = h.state(done)
    assert after != before

    def check(home: Path, _kill: str) -> None:
        h.assert_sound(home)
        home = h.copy(home, home.with_name(home.name + "-again"))  # without the test fact
        state = h.state(home)
        undone = sum('"undoes"' in str(row) for row in state["global.log"])
        if not undone:
            h.child(home, "undo", "none", entry)
            state = h.state(home)
        for table in after:
            if not table.endswith(".log"):
                assert len(state[table]) >= len(after[table]), table
        with open_context(h.scope(home)) as ctx:
            undos = ctx.glob.execute("SELECT count(*) FROM log WHERE op = 'undo'")
            assert undos.fetchone()[0] == 1
            row = ctx.glob.execute("SELECT valid_to FROM facts WHERE id = ?", (old.fact_id,))
            assert row.fetchone()[0] is None, "the replaced fact is not open again"
            open_pairs = ctx.business.execute(
                "SELECT count(*) FROM conflicts WHERE resolution IS NULL"
            ).fetchone()[0]
        assert open_pairs == sum(row.count(None) > 0 for row in after["tokoku.conflicts"])

    found = h.statements(template, tmp_path, "undo", entry)
    kills = [f"sql:{n}" for n in h.points(found, sample=4)]
    h.kill_each(template, tmp_path, "undo", kills, check, lambda _home: entry)
