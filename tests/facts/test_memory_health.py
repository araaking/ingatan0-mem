"""Tests for F14: memory health (hot/warm/cold usage bands and opt-in recall misses)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from typer.testing import CliRunner

from ingatan import facts, search, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.scope import Scope, open_context
from ingatan.search.core import MAX_RECALL_MISS_ROWS


def test_usage_bands_hot_warm_cold_with_frozen_clock(ingatan_home: Path) -> None:
    t0 = datetime(2026, 9, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        r_hot = facts.remember(
            ctx, "Pemasok arabika premium.", keywords=["arabika", "premium"], tier="business"
        )
        r_warm = facts.remember(
            ctx, "Gudang robusta spesial.", keywords=["robusta", "spesial"], tier="business"
        )
        r_cold = facts.remember(
            ctx, "Ekspor liberika langka.", keywords=["liberika", "langka"], tier="business"
        )
        assert r_hot.fact_id and r_warm.fact_id and r_cold.fact_id

        # Advance 70 days.
        t_now = t0 + timedelta(days=70)
        timeutil.set_now(t_now)
        # Recall hot 3 times now, warm once 20 days ago, cold never.
        for _ in range(3):
            search.recall(ctx, "arabika premium", touch=True)
        timeutil.set_now(t_now - timedelta(days=20))
        search.recall(ctx, "robusta spesial", touch=True)
        timeutil.set_now(t_now)

        bands = facts.usage_bands(ctx)
        assert bands.hot == 1
        assert bands.warm == 1
        assert bands.cold == 1

        cold = facts.cold_facts(ctx)
        assert [c.id for c in cold] == [r_cold.fact_id]

    runner = CliRunner()
    res = runner.invoke(
        cli_app, ["status", "--usage", "--business", "tokoku", "--agent", "claude-a"]
    )
    assert res.exit_code == 0, res.output
    assert "hot 1, warm 1, cold 1" in res.output

    rev = runner.invoke(
        cli_app, ["review", "--cold", "--list", "--business", "tokoku", "--agent", "claude-a"]
    )
    assert rev.exit_code == 0, rev.output
    assert r_cold.fact_id in rev.output


def test_recall_misses_opt_in_secret_redaction_expiry_and_row_cap(ingatan_home: Path) -> None:
    t0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)

    # Default (`record_misses=False`): nothing is recorded.
    with open_context(Scope("tokoku", "claude-a", ingatan_home, record_misses=False)) as ctx:
        search.recall(ctx, "resep rahasia martabak", touch=True)
        assert facts.list_gaps(ctx) == []

    # Opt-in (`record_misses=True`): zero-result queries are recorded, redacted & stopword-free.
    with open_context(Scope("tokoku", "claude-a", ingatan_home, record_misses=True)) as ctx:
        # Diagnostic recall (`touch=False`) records nothing.
        search.recall(ctx, "kue lapis legit", touch=False)
        assert facts.list_gaps(ctx) == []

        # Query containing a secret records the redaction marker, never the raw secret.
        from ingatan.redact import MARKER

        secret = "ghp_1234567890abcdefghijklmnopqrstuvwxyz1234"
        search.recall(ctx, f"token akses {secret}", touch=True)
        gaps = facts.list_gaps(ctx)
        assert len(gaps) == 1
        assert secret not in gaps[0].words
        assert MARKER in gaps[0].words

        # Repeated query increments count.
        search.recall(ctx, "harga mesin espresso baru", touch=True)
        search.recall(ctx, "harga mesin espresso baru", touch=True)
        gaps = facts.list_gaps(ctx)
        assert gaps[0].count == 2

        # Expiry after 61 days.
        timeutil.set_now(t0 + timedelta(days=61))
        assert facts.list_gaps(ctx) == []

        # Row cap (500 max rows).
        for i in range(MAX_RECALL_MISS_ROWS + 15):
            search.recall(ctx, f"kueri kosong unik nomor{i}", touch=True)
        total_rows = int(ctx.business.execute("SELECT count(*) FROM recall_misses").fetchone()[0])
        assert total_rows <= MAX_RECALL_MISS_ROWS

    # CLI `gaps --clear` empties the table.
    runner = CliRunner()
    res = runner.invoke(cli_app, ["gaps", "--clear", "--business", "tokoku", "--agent", "claude-a"])
    assert res.exit_code == 0, res.output
    with open_context(Scope("tokoku", "claude-a", ingatan_home, record_misses=True)) as ctx:
        assert facts.list_gaps(ctx) == []
