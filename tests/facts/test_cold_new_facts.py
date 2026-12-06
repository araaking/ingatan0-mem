"""F14: a fact that was never recalled is cold only once it is older than COLD_DAYS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from ingatan import facts, search, timeutil
from ingatan.facts.hygiene import COLD_DAYS
from ingatan.scope import Scope, open_context


def test_new_unused_fact_is_warm_old_unused_and_stale_used_are_cold(ingatan_home: Path) -> None:
    t0 = datetime(2026, 9, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        old_unused = facts.remember(ctx, "Ekspor liberika langka.", tier="business")
        stale_used = facts.remember(ctx, "Gudang robusta spesial.", tier="business")
        assert old_unused.fact_id and stale_used.fact_id
        search.recall(ctx, "robusta spesial", touch=True)  # recalled at t0

        later = t0 + timedelta(days=COLD_DAYS + 10)
        timeutil.set_now(later)
        new_unused = facts.remember(ctx, "Pemasok arabika premium.", tier="business")
        assert new_unused.fact_id

        bands = facts.usage_bands(ctx)
        assert (bands.hot, bands.warm, bands.cold) == (0, 1, 2)
        assert {c.id for c in facts.cold_facts(ctx)} == {
            old_unused.fact_id,
            stale_used.fact_id,
        }
