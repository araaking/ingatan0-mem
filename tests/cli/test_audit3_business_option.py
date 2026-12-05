"""A `--business` given before the command, or on a command group, reaches the command."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context, resolve_scope

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


@pytest.fixture(autouse=True)
def _project_of_toko_a(monkeypatch: pytest.MonkeyPatch) -> None:
    """A project folder whose `.ingatan.toml` says toko-a (the cwd of every test here)."""
    (Path.cwd() / ".ingatan.toml").write_text(
        'business = "toko-a"\nagent = "asisten"\n', encoding="utf-8"
    )
    monkeypatch.setenv("INGATAN_BUSINESS", "placeholder")
    monkeypatch.delenv("INGATAN_BUSINESS")  # restored to "unset" when the test ends


def fake_server(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A `run` that records the business the real one would resolve at that moment."""
    seen: list[str] = []
    module = types.ModuleType("ingatan.mcp.server")
    module.run = lambda: seen.append(resolve_scope().business)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ingatan.mcp.server", module)
    return seen


def test_bare_command_with_a_business_serves_that_business(
    invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_server(monkeypatch)
    assert invoke("--business", "toko-b").exit_code == 0
    assert seen == ["toko-b"]


def test_serve_with_a_business_before_it_serves_that_business(
    invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_server(monkeypatch)
    assert invoke("--business", "toko-b", "serve").exit_code == 0
    assert seen == ["toko-b"]


def test_serve_without_a_business_keeps_the_project_one(
    invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_server(monkeypatch)
    assert invoke("serve").exit_code == 0
    assert seen == ["toko-a"]


def test_serve_with_an_invalid_business_is_a_clean_error(
    invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_server(monkeypatch)
    result = invoke("--business", "Toko Ku", "serve")
    assert result.exit_code == 1 and seen == []
    assert "Traceback" not in result.output


# ---- conflicts group ---------------------------------------------------------------------


def _two_businesses(make_ctx: MakeContext) -> tuple[Context, Context]:
    a = make_ctx(agent="asisten", business="toko-a")
    b = make_ctx(agent="asisten", business="toko-b")
    for ctx in (a, b):
        facts.remember(ctx, "Tarif kurir kota Rp 12.000", entities=["JNE"], tier="business")
    facts.remember(b, "Tarif kurir kota Rp 15.000", entities=["JNE"], tier="business")
    return a, b


def test_conflicts_group_business_reaches_the_subcommand(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    _two_businesses(make_ctx)
    assert invoke("conflicts", "--business", "toko-b", "scan").exit_code == 0
    listed = invoke("conflicts", "--business", "toko-b", "list")
    assert listed.exit_code == 0, listed.output
    assert "Rp 15.000" in listed.stdout  # toko-b's pair, not toko-a's (which has none)
    other = invoke("conflicts", "list")
    assert "No open conflicts" in other.stdout


def test_conflicts_subcommand_option_wins_over_the_group_one(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    _two_businesses(make_ctx)
    assert (
        invoke("conflicts", "--business", "toko-a", "scan", "--business", "toko-b").exit_code == 0
    )
    listed = invoke("conflicts", "list", "--business", "toko-b")
    assert "Rp 15.000" in listed.stdout
    assert "No open conflicts" in invoke("conflicts", "list").stdout


def test_conflicts_report_without_a_subcommand_uses_the_group_business(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    _two_businesses(make_ctx)
    result = invoke("conflicts", "--business", "toko-b")
    assert result.exit_code == 0, result.output


# ---- embeddings enable --------------------------------------------------------------------


def test_embeddings_enable_reindexes_the_business_named_before_the_command(
    invoke: Invoke, make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.search import embed as embed_store
    from ingatan.search import local as local_models

    monkeypatch.setattr(local_models, "pull", lambda *_a, **_k: [])
    monkeypatch.setattr(local_models, "missing_packages", lambda: [])
    monkeypatch.setattr(embed_store, "_embed_raw", lambda *_a, **_k: [1.0, 0.0, 0.0])
    monkeypatch.delenv("INGATAN_EMBED_PROVIDER")
    a = make_ctx(agent="asisten", business="toko-a")
    b = make_ctx(agent="asisten", business="toko-b")
    facts.remember(a, "Ongkir ke Bandung Rp 15.000 per kg.", tier="business")
    facts.remember(b, "Jam buka toko 08.00 WIB", tier="business")

    result = invoke("--business", "toko-b", "embeddings", "enable")

    assert result.exit_code == 0, result.output
    count = "SELECT count(*) FROM fact_embeddings"
    assert b.business.execute(count).fetchone()[0] == 1
    assert a.business.execute(count).fetchone()[0] == 0
