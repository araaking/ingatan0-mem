"""Which facts expire when the caller does not say `stable` or `volatile`."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from ingatan import facts, search, timeutil
from ingatan.scope import Context


def _row(ctx: Context, fact_id: str | None) -> Any:
    return ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()


@pytest.mark.parametrize(
    ("category", "kind"),
    [("rule", "stable"), ("preference", "stable"), ("procedure", "volatile"), ("fact", "volatile")],
)
def test_a_rule_or_preference_stays_valid(ctx: Context, category: str, kind: str) -> None:
    saved = facts.remember(ctx, "Selalu tulis harga dalam rupiah", category=category)
    row = _row(ctx, saved.fact_id)
    assert row["kind"] == kind and bool(row["review_after"]) == (kind == "volatile")
    timeutil.set_now(timeutil.now() + timedelta(days=45))
    try:
        hit = search.recall(ctx, "harga rupiah", touch=False).facts[0]
    finally:
        timeutil.set_now(None)
    assert (hit.status == "valid") == (kind == "stable")


@pytest.mark.parametrize("extra", [{"review_after": "2099-01-01"}, {"kind": "volatile"}])
def test_the_caller_can_still_ask_for_a_review(ctx: Context, extra: dict[str, Any]) -> None:
    saved = facts.remember(ctx, "Diskon 10% selama promo", category="rule", **extra)
    row = _row(ctx, saved.fact_id)
    assert row["kind"] == "volatile" and row["review_after"]
