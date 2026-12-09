from __future__ import annotations

import gc
from pathlib import Path

import pytest

from ingatan.errors import ConfigError, IngatanError

try:
    from ingatan.mcp import server as server_module
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan.search import RecallLedger


def _ledger_count() -> int:
    gc.collect()
    return sum(1 for obj in gc.get_objects() if isinstance(obj, RecallLedger))


def test_invalid_business_names_do_not_leak_ledgers(ingatan_home: Path) -> None:
    server, _opened = server_module.build_multi_server(
        ["toko-a", "toko-b"], agent="asisten", home=ingatan_home
    )
    manager = server._tool_manager  # pyright: ignore[reportPrivateUsage]
    recall = manager.get_tool("recall")
    assert recall is not None
    provider = recall.fn.__closure__  # the tool closes over its ledger provider
    assert provider is not None
    ledger_provider = next(
        cell.cell_contents
        for cell in provider
        if callable(cell.cell_contents) and cell.cell_contents.__name__ == "multi_ledger"
    )
    before = _ledger_count()
    for i in range(30):
        ledger_provider(f"toko-palsu-{i}")
    assert _ledger_count() <= before + 1
    assert ledger_provider("toko-a") is ledger_provider("toko-a")


def test_error_scrubs_the_servers_own_home_and_its_resolved_form(tmp_path: Path) -> None:
    real = tmp_path / "data-asli"
    real.mkdir()
    link = tmp_path / "data-link"
    link.symlink_to(real)
    exc = IngatanError(f"cannot open {link}/tokoku.db and {real.resolve()}/global.db")
    message = str(server_module._error(exc, link))  # pyright: ignore[reportPrivateUsage]
    assert str(tmp_path) not in message
    assert "<data-home>/tokoku.db" in message
    assert "<data-home>/global.db" in message


@pytest.mark.parametrize("home", ["/", "", "/a"])
def test_error_does_not_garble_messages_for_a_tiny_home(home: str) -> None:
    exc = ConfigError("Business 'toko-a' is not allowed at /usr/lib/x")
    message = str(server_module._error(exc, Path(home)))  # pyright: ignore[reportPrivateUsage]
    assert message == "Business 'toko-a' is not allowed at /usr/lib/x"


def test_stdio_server_never_records_a_project_choice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake_multi(*_a: object, **kw: object) -> None:
        seen["multi"] = kw
        return None

    def fake_scope(*_a: object, **kw: object) -> None:
        seen["single"] = kw
        raise ConfigError("not confirmed")

    monkeypatch.setattr(server_module, "resolve_allowed_businesses", fake_multi)
    monkeypatch.setattr(server_module, "resolve_scope", fake_scope)
    with pytest.raises(SystemExit):
        server_module.run()
    assert seen["multi"] == {"report_project_choice": False}
    assert seen["single"] == {"report_project_choice": False}
    assert "not confirmed" in capsys.readouterr().err
