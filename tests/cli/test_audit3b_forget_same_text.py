"""`forget` says when the same statement still exists under another id."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]

TEXT = "Pemilik toko suka kopi tanpa gula."


def _twins(ctx: Context) -> tuple[str, str]:
    """One statement saved twice with other entity tags: a same-text twin exists."""
    first = facts.remember(ctx, TEXT, entities=["pemilik"])
    second = facts.remember(ctx, TEXT, entities=["kopi"])
    assert first.fact_id is not None and second.fact_id is not None
    assert first.fact_id != second.fact_id
    return first.fact_id, second.fact_id


def test_forget_names_the_twin_that_is_still_stored(cli_ctx: Context, invoke: Invoke) -> None:
    first, second = _twins(cli_ctx)
    result = invoke("forget", second, "--yes")
    assert result.exit_code == 0, result.output
    assert f"Forgotten {second}." in result.stdout
    assert f"The same statement is still stored as {first} (not removed)" in result.stdout


def test_forget_without_a_twin_says_nothing_more(cli_ctx: Context, invoke: Invoke) -> None:
    saved = facts.remember(cli_ctx, TEXT, entities=["pemilik"])
    assert saved.fact_id is not None
    result = invoke("forget", saved.fact_id, "--yes")
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == (
        f"Forgotten {saved.fact_id}. Its content is gone from the database and the log."
    )


def test_conflicts_review_forget_names_the_twin(
    cli_ctx: Context, invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)
    first, second = _twins(cli_ctx)
    result = invoke("conflicts", "review", input="f\nnewer\ny\n")
    assert result.exit_code == 0, result.output
    forgotten, kept = (
        (second, first) if f"Forgotten {second}." in result.stdout else (first, second)
    )
    assert f"Forgotten {forgotten}." in result.stdout
    assert f"The same statement is still stored as {kept} (not removed)" in result.stdout
