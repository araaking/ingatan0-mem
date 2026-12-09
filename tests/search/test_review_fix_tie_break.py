"""Equal facts stamped in the same second come back in a fixed order, not by random id."""

from __future__ import annotations

import pytest

from ingatan import facts, search
from ingatan.facts import create
from ingatan.scope import Context


@pytest.fixture
def ids_in_reverse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each new fact gets a smaller id than the one before, so an order that fell back to
    the id would put the later write first only by luck of the id."""
    counter = iter(range(999, 0, -1))
    monkeypatch.setattr(create, "new_id", lambda prefix: f"{prefix}{next(counter):012d}")


@pytest.fixture
def ids_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = iter(range(1, 1000))
    monkeypatch.setattr(create, "new_id", lambda prefix: f"{prefix}{next(counter):012d}")


def _equal_pair(ctx: Context) -> tuple[str, str]:
    business = facts.remember(
        ctx, "Laporan penjualan dikirim tiap Senin.", tier="business", kind="stable"
    )
    global_ = facts.remember(
        ctx, "Laporan penjualan dicetak tiap Jumat.", tier="global", kind="stable"
    )
    assert business.fact_id and global_.fact_id
    return business.fact_id, global_.fact_id


@pytest.mark.usefixtures("frozen_clock")
@pytest.mark.parametrize("ids", ["ids_in_order", "ids_in_reverse"])
def test_equal_business_and_global_facts_keep_one_order(
    ctx: Context, ids: str, request: pytest.FixtureRequest
) -> None:
    request.getfixturevalue(ids)
    business_id, global_id = _equal_pair(ctx)

    res = search.recall(ctx, "laporan penjualan", limit=5, touch=False)

    hits = {h.id: h for h in res.facts}
    assert hits[business_id].score == hits[global_id].score
    assert [h.id for h in res.facts][:2] == [business_id, global_id]


@pytest.mark.usefixtures("frozen_clock")
@pytest.mark.parametrize("ids", ["ids_in_order", "ids_in_reverse"])
def test_equal_facts_in_one_file_put_the_later_write_first(
    ctx: Context, ids: str, request: pytest.FixtureRequest
) -> None:
    request.getfixturevalue(ids)
    # Same words and same length: the word and trigram indexes score them alike.
    first = facts.remember(
        ctx, "Laporan penjualan masuk berkas merah.", kind="stable", check_conflicts=False
    )
    second = facts.remember(
        ctx, "Laporan penjualan masuk berkas putih.", kind="stable", check_conflicts=False
    )
    assert first.fact_id and second.fact_id

    res = search.recall(ctx, "laporan penjualan", limit=5, touch=False)

    hits = {h.id: h for h in res.facts}
    assert hits[first.fact_id].score == hits[second.fact_id].score
    assert [h.id for h in res.facts][:2] == [second.fact_id, first.fact_id]
