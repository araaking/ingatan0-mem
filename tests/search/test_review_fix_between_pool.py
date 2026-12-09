"""`between` restricts the candidate queries to the window, and notes are skipped."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ingatan import facts, search, timeutil
from ingatan.scope import Context
from ingatan.search.core import CANDIDATES_PER_SIGNAL


def test_between_finds_an_in_window_fact_below_the_global_top_candidates(ctx: Context) -> None:
    # Many newer out-of-window facts that match the topic better than the in-window one.
    start = datetime(2025, 1, 10, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(start)
    target = facts.remember(
        ctx,
        "Catatan lama: kopi diskon kecil untuk pelanggan tetap lain.",
        tier="business",
        kind="stable",
        check_conflicts=False,
        dedup=False,
    )
    assert target.fact_id is not None
    for i in range(CANDIDATES_PER_SIGNAL + 20):
        timeutil.set_now(datetime(2026, 3, 1, tzinfo=timezone.utc) + timedelta(hours=i))
        facts.remember(
            ctx,
            f"kopi kopi kopi diskon diskon pelanggan nomor{i}",
            tier="business",
            kind="stable",
            check_conflicts=False,
            dedup=False,
        )
    timeutil.set_now(datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc))
    res = search.recall(ctx, "kopi diskon pelanggan", between=["2025-01-01", "2025-01-31"])
    assert [h.id for h in res.facts] == [target.fact_id]


def test_between_returns_no_notes(ctx: Context) -> None:
    ctx.business.execute(
        "INSERT INTO notes (path, heading, text, file_hash, created_at) "
        "VALUES ('a.md', 'Kopi', 'kopi gayo catatan', 'h', '2026-03-01T00:00:00Z')"
    )
    timeutil.set_now(datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc))
    assert search.recall(ctx, "kopi gayo", between=["2026-01-01", "2026-12-31"]).notes == []
