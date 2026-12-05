"""`forget --also-episode-in` still deletes the episode when `forget` ends with its busy note."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import episodes, facts
from ingatan.errors import IngatanError
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def test_the_episode_is_deleted_although_forget_reports_a_busy_database(
    configured: None, make_ctx: MakeContext, invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    episode = episodes.record(toko_a, "Catat ya: pemilik suka kopi tanpa gula", "Baik.")
    saved = facts.remember(
        toko_a, "Pemilik suka kopi tanpa gula", tier="global", entities=["pemilik"], episode=episode
    )
    assert saved.fact_id is not None
    real = facts.forget

    def forget_then_busy(ctx: Context, fact_id: str, **kwargs: Any) -> Any:
        real(ctx, fact_id, **kwargs)
        raise IngatanError("The fact was deleted, but another process kept the database busy.")

    monkeypatch.setattr(facts, "forget", forget_then_busy)

    result = invoke("forget", saved.fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "toko-a")

    assert result.exit_code == 1  # the note still ends the run with an error
    assert "kept the database busy" in result.stderr
    assert f"Forgotten e_{episode} of business toko-a" in result.stdout
    assert toko_a.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0
    assert toko_b.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


def test_a_forget_error_before_the_fact_is_gone_still_stops_everything(
    configured: None, make_ctx: MakeContext, invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    toko_a = make_ctx(business="toko-a")
    make_ctx(business="toko-b")
    episode = episodes.record(toko_a, "Catat ya: pemilik suka kopi tanpa gula", "Baik.")
    saved = facts.remember(
        toko_a, "Pemilik suka kopi tanpa gula", tier="global", entities=["pemilik"], episode=episode
    )
    assert saved.fact_id is not None

    def refuse(ctx: Context, fact_id: str, **kwargs: Any) -> Any:
        raise IngatanError("refused")

    monkeypatch.setattr(facts, "forget", refuse)

    result = invoke("forget", saved.fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "toko-a")

    assert result.exit_code == 1 and "refused" in result.stderr
    assert toko_a.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 1
