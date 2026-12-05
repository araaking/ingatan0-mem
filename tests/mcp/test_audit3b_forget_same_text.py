"""The MCP `forget` tool says when the same statement still exists under another id."""

from __future__ import annotations

import pytest

try:
    from ingatan.mcp.server import _exec_forget
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import facts
from ingatan.scope import Context

TEXT = "Pemilik toko suka kopi tanpa gula."


def test_forget_names_the_twin_that_is_still_stored(make_ctx: object) -> None:
    ctx: Context = make_ctx()  # type: ignore[operator]
    first = facts.remember(ctx, TEXT, entities=["pemilik"])
    second = facts.remember(ctx, TEXT, entities=["kopi"])
    assert first.fact_id is not None and second.fact_id is not None
    message = _exec_forget(ctx, second.fact_id)
    assert message.startswith(f"Forgot {second.fact_id}. Its text is deleted for good;")
    assert f"The same statement is still stored as {first.fact_id} (not removed)" in message


def test_forget_without_a_twin_is_unchanged(make_ctx: object) -> None:
    ctx: Context = make_ctx()  # type: ignore[operator]
    saved = facts.remember(ctx, TEXT, entities=["pemilik"])
    assert saved.fact_id is not None
    assert _exec_forget(ctx, saved.fact_id) == (
        f"Forgot {saved.fact_id}. Its text is deleted for good; "
        "a log entry without content remains."
    )
