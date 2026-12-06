"""`recall(between=...)` decides window membership exactly and rejects impossible dates."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from ingatan import facts, search, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.errors import ValidationError
from ingatan.scope import Context
from ingatan.search.core import CANDIDATES_PER_SIGNAL
from ingatan.search.dates import parse_between


def test_between_keeps_every_fact_in_the_window_beyond_the_candidate_cap(ctx: Context) -> None:
    start = datetime(2026, 2, 1, 9, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(start)
    target = facts.remember(
        ctx,
        "Pesanan khusus kopi gayo dikirim lewat kurir darat.",
        tier="business",
        kind="stable",
        check_conflicts=False,
        dedup=False,
    )
    assert target.fact_id is not None
    # More than CANDIDATES_PER_SIGNAL newer facts inside the same window.
    for i in range(1, CANDIDATES_PER_SIGNAL + 10):
        timeutil.set_now(start + timedelta(days=i))
        facts.remember(
            ctx,
            f"Pesanan reguler nomor{i} selesai dikemas.",
            tier="business",
            kind="stable",
            check_conflicts=False,
            dedup=False,
        )
    timeutil.set_now(datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc))

    res = search.recall(ctx, "kopi gayo", between=["2026-01-01", "2026-12-31"], explain=True)
    assert [h.id for h in res.facts] == [target.fact_id]
    assert "date" in res.explanations[target.fact_id].signals

    outside = search.recall(ctx, "kopi gayo", between=["2027-01-01", "2027-12-31"])
    assert outside.facts == []


def test_between_rejects_a_date_that_does_not_exist() -> None:
    with pytest.raises(ValidationError, match="2026-02-30"):
        parse_between(["2026-02-30", "2026-03-05"])
    with pytest.raises(ValidationError, match="2026-13-01"):
        parse_between(["2026-03-05", "2026-13-01"])


def test_cli_between_shows_an_invalid_date_as_a_normal_error(ctx: Context) -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "recall",
            "kopi",
            "--between",
            "2026-02-30..2026-03-05",
            "--business",
            "tokoku",
            "--agent",
            "claude-a",
        ],
    )
    assert res.exit_code == 1
    assert "2026-02-30" in res.output
    assert "Traceback" not in res.output
    assert not isinstance(res.exception, ValueError)
