"""Memory hygiene: orphan metadata, overdue facts, tombstones, and gc."""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType

import pytest

from ingatan import audit, episodes, facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def test_inspect_hygiene_counts_the_clutter(ctx: Context) -> None:
    saved = facts.remember(ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    assert saved.fact_id is not None
    overdue = facts.remember(
        ctx,
        "Stok kopi menipis",
        tier="business",
        kind="volatile",
        review_after="2026-01-01T09:00:00Z",
        keywords=["stok"],
    )
    assert overdue.fact_id is not None
    facts.retract(ctx, saved.fact_id, "Salah ketik dari daftar harga lama", by_user=True)
    report = facts.inspect_hygiene(ctx)
    assert report.overdue_facts >= 1
    assert report.retracted_tombstones == 1
    assert report.orphan_edges == 0
    assert report.orphan_conflicts == 0


def test_global_forget_leaves_orphans_in_the_other_business(make_ctx: MakeContext) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    whole = facts.remember(
        toko_a, "Gudang utama toko.", tier="global", entities=["gudang"], keywords=["gudang"]
    )
    assert whole.fact_id is not None
    part = facts.remember(toko_a, "Rak gula ada di gudang utama.", tier="global", keywords=["rak"])
    assert part.fact_id is not None
    facts.link_facts(toko_a, part.fact_id, whole.fact_id, relation="part_of")
    facts.forget(toko_b, whole.fact_id, by_user=True)

    report = facts.inspect_hygiene(toko_a)
    assert report.orphan_edges >= 1
    counts_before = (
        toko_a.business.execute("SELECT count(*) FROM facts").fetchone()[0],
        len(audit.entries(toko_a)),
    )
    collected = facts.collect_garbage(toko_a, dry_run=False)
    assert collected.removed_edges >= 1
    after = facts.inspect_hygiene(toko_a)
    assert after.orphan_edges == 0
    assert (
        toko_a.business.execute("SELECT count(*) FROM facts").fetchone()[0],
        len(audit.entries(toko_a)),
    ) == counts_before


def test_collect_garbage_dry_run_removes_nothing(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx(business="toko-a")
    other = make_ctx(business="toko-b")
    whole = facts.remember(ctx, "Gudang utama toko.", tier="global", entities=["gudang"])
    assert whole.fact_id is not None
    part = facts.remember(ctx, "Rak gula ada di gudang utama.", tier="global")
    assert part.fact_id is not None
    facts.link_facts(ctx, part.fact_id, whole.fact_id, relation="part_of")
    facts.forget(other, whole.fact_id, by_user=True)
    preview = facts.collect_garbage(ctx, dry_run=True)
    assert preview.removed_edges >= 1
    assert facts.inspect_hygiene(ctx).orphan_edges == preview.removed_edges


def test_orphan_conflict_with_closed_endpoint_is_not_double_counted(
    make_ctx: MakeContext,
) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    global_fact = facts.remember(
        toko_a,
        "Gudang utama di Jalan Mawar nomor 10.",
        tier="global",
        entities=["gudang"],
    ).fact_id
    local_closed = facts.remember(
        toko_a,
        "Gudang utama di Jalan Melati nomor 12.",
        tier="business",
        entities=["gudang"],
    ).fact_id
    assert global_fact is not None and local_closed is not None
    toko_a.business.execute("DELETE FROM conflicts")
    toko_a.business.commit()
    toko_a.business.execute(
        "INSERT OR IGNORE INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
        (global_fact, local_closed, "2026-11-11T09:00:00Z"),
    )
    toko_a.business.commit()
    # Close the local endpoint (without resolving the conflict row) and forget the global one
    # from another business so only one endpoint remains and is closed.
    toko_a.business.execute(
        "UPDATE facts SET valid_to = '2020-01-01T00:00:00Z' WHERE id = ?", (local_closed,)
    )
    toko_a.business.commit()
    facts.forget(toko_b, global_fact, by_user=True)

    report = facts.inspect_hygiene(toko_a)
    assert report.orphan_conflicts == 1
    assert report.stale_open_conflicts == 0

    cleaned = facts.collect_garbage(toko_a, dry_run=False)
    assert cleaned.removed_conflicts == 1
    assert facts.inspect_hygiene(toko_a).orphan_conflicts == 0


def test_stale_open_conflicts_counts_when_both_endpoints_exist_and_one_is_closed(
    ctx: Context,
) -> None:
    a = facts.remember(ctx, "Harga susu Rp 10.000", tier="business", entities=["susu"]).fact_id
    b = facts.remember(ctx, "Harga susu Rp 12.000", tier="business", entities=["susu"]).fact_id
    assert a is not None and b is not None
    ctx.business.execute("DELETE FROM conflicts")
    ctx.business.commit()
    ctx.business.execute(
        "INSERT OR IGNORE INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
        (a, b, "2026-11-11T09:00:00Z"),
    )
    ctx.business.execute("UPDATE facts SET valid_to = '2020-01-01T00:00:00Z' WHERE id = ?", (a,))
    ctx.business.commit()

    report = facts.inspect_hygiene(ctx)
    assert report.orphan_conflicts == 0
    assert report.stale_open_conflicts == 1


def test_left_out_episodes_is_scoped_to_caller_agent(make_ctx: MakeContext) -> None:
    agent_a = make_ctx(agent="agent-a", business="toko-a")
    agent_b = make_ctx(agent="agent-b", business="toko-a")
    ep_a = episodes.record(agent_a, "Tanya A", "Jawab A")
    ep_b1 = episodes.record(agent_b, "Tanya B1", "Jawab B1")
    ep_b2 = episodes.record(agent_b, "Tanya B2", "Jawab B2")
    for _ in range(3):
        episodes.count_failure(agent_a, ep_a)
        episodes.count_failure(agent_b, ep_b1)
        episodes.count_failure(agent_b, ep_b2)

    assert facts.inspect_hygiene(agent_a).left_out_episodes == 1
    assert facts.inspect_hygiene(agent_b).left_out_episodes == 2


def test_collect_garbage_acquires_business_and_glob_locks_before_reading_fact_ids(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import hygiene as hygiene_mod

    events: list[str] = []
    real_tx = hygiene_mod.transaction

    class _Tracker:
        def __init__(self, conn: object) -> None:
            self._conn = conn
            self._cm = real_tx(conn)  # type: ignore[arg-type]

        def __enter__(self) -> object:
            label = "business" if self._conn is ctx.business else "glob"
            events.append(f"lock:{label}")
            return self._cm.__enter__()

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            self._cm.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(hygiene_mod, "transaction", _Tracker)
    report = facts.collect_garbage(ctx, dry_run=False)
    assert report.removed_edges == 0 and report.removed_conflicts == 0
    assert events == ["lock:business", "lock:glob"]


def test_a_scheduled_fact_is_not_counted_as_closed(make_ctx: Callable[..., Context]) -> None:
    from datetime import timedelta

    from ingatan import timeutil
    from ingatan.facts.hygiene import _is_closed

    ctx = make_ctx()
    later = timeutil.iso(timeutil.now() + timedelta(days=10))
    fact_id = facts.remember(ctx, "Harga baru mulai bulan depan", valid_from=later).fact_id
    assert fact_id is not None
    assert _is_closed(ctx, fact_id) is False
