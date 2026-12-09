"""A log entry never names another agent's private dependant, and undo still clears its mark."""

from __future__ import annotations

import json
from collections.abc import Callable

from ingatan import audit, facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def _stamp(ctx: Context, fact_id: str) -> str | None:
    row = ctx.business.execute(
        "SELECT sources_changed_at FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    return row["sources_changed_at"]


def test_supersede_stamps_every_dependant_but_logs_only_visible_ids(make_ctx: MakeContext) -> None:
    alice = make_ctx(agent="agent-a")
    bob = make_ctx(agent="agent-b")
    source = facts.remember(
        alice, "Harga kopi Rp 18.000", keywords=["kopi"], tier="business", kind="stable"
    ).fact_id
    assert source
    own = facts.remember(
        alice, "Ringkasan publik kopi", keywords=["ringkasan"], derived_from=[source]
    ).fact_id
    private = facts.remember(
        bob, "Catatan rahasia bob soal kopi", keywords=["rahasia"], derived_from=[source]
    ).fact_id
    assert own and private
    new = facts.remember(
        alice, "Harga kopi Rp 20.000", keywords=["kopi"], tier="business", kind="stable"
    ).fact_id
    assert new

    facts.supersede(alice, source, new)
    assert _stamp(alice, own) is not None
    assert _stamp(alice, private) is not None  # still stamped, whoever owns it

    entry = next(e for e in audit.entries(alice) if e.op == "supersede" and e.fact_id == source)
    raw = json.dumps(entry.change)
    assert private not in raw
    assert entry.change is not None
    assert entry.change["after"]["marked_derived"] == [own]
    assert len(entry.change["after"]["marked_derived_hidden"]) == 1
    # A third agent reads the business-tier entries too, and sees nothing of bob's fact.
    carol = make_ctx(agent="agent-c")
    assert private not in json.dumps([e.change for e in audit.entries(carol)])

    audit.undo(alice, entry.id)
    assert _stamp(alice, own) is None
    assert _stamp(alice, private) is None


def test_retract_does_not_name_a_private_dependant_and_undo_clears_it(
    make_ctx: MakeContext,
) -> None:
    alice = make_ctx(agent="agent-a")
    bob = make_ctx(agent="agent-b")
    source = facts.remember(
        alice, "Promo kopi berlaku", keywords=["promo"], tier="business", kind="stable"
    ).fact_id
    assert source
    private = facts.remember(
        bob, "Rencana rahasia bob promo", keywords=["rencana"], derived_from=[source]
    ).fact_id
    assert private
    facts.retract(alice, source, "salah catat", by_user=True)
    assert _stamp(alice, private) is not None
    entry = next(e for e in audit.entries(alice) if e.op == "retract" and e.fact_id == source)
    assert private not in json.dumps(entry.change)
    audit.undo(alice, entry.id)
    assert _stamp(alice, private) is None
