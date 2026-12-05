"""`TokenStore` does not remember a failed read as "no tokens", and rejects bad hashes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingatan import tokens
from ingatan.errors import ConfigError


def _break_reads(monkeypatch: pytest.MonkeyPatch, path: Path, failing: list[bool]) -> None:
    """Make `path.read_text` raise a "too many open files" error while `failing[0]` is set."""
    real = Path.read_text

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        if failing[0] and self == path:
            raise OSError(24, "Too many open files")
        return real(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(Path, "read_text", read_text)


def test_a_failed_first_read_is_tried_again_on_the_next_request(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, _ = tokens.add(ingatan_home, "tokoku", "asisten")
    failing = [True]
    _break_reads(monkeypatch, tokens.tokens_path(ingatan_home), failing)
    store = tokens.TokenStore(ingatan_home)

    assert store.lookup(raw) is None
    assert store.active_scopes() == set()

    failing[0] = False  # the file did not change, only the OS recovered
    scope = store.lookup(raw)
    assert scope is not None and (scope.business, scope.agent) == ("tokoku", "asisten")
    assert store.active_scopes() == {("tokoku", "asisten")}


def test_a_failed_reread_keeps_the_previous_records_until_it_succeeds(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = tokens.add(ingatan_home, "tokoku", "asisten")
    store = tokens.TokenStore(ingatan_home)
    assert store.lookup(first) is not None

    second, _ = tokens.add(ingatan_home, "toko-a", "kasir")  # the file changed on disk
    failing = [True]
    _break_reads(monkeypatch, tokens.tokens_path(ingatan_home), failing)
    assert store.lookup(first) is not None  # still served from the last good read
    assert store.lookup(second) is None  # not known yet

    failing[0] = False
    assert store.lookup(second) is not None
    assert store.lookup(first) is not None


def test_a_file_that_is_readable_but_invalid_still_lets_nobody_in(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "tokoku", "asisten")
    store = tokens.TokenStore(ingatan_home)
    assert store.lookup(raw) is not None
    tokens.tokens_path(ingatan_home).write_text("{ not json", encoding="utf-8")
    assert store.lookup(raw) is None
    assert store.active_scopes() == set()


def _write_hash(home: Path, value: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    tokens.tokens_path(home).write_text(
        json.dumps(
            {
                "tokens": [
                    {
                        "id": "t_00000001",
                        "hash": value,
                        "business": "tokoku",
                        "agent": "asisten",
                        "label": "",
                        "created": "2026-01-01T00:00:00Z",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("bad", ["é" * 64, "A" * 64, "a" * 63, "a" * 65, "", "g" * 64, "١" * 64])
def test_a_malformed_hash_is_rejected_when_records_are_loaded(ingatan_home: Path, bad: str) -> None:
    _write_hash(ingatan_home, bad)
    with pytest.raises(ConfigError, match="hash"):
        tokens.list_tokens(ingatan_home)
    store = tokens.TokenStore(ingatan_home)
    assert store.lookup("igt_whatever") is None  # no TypeError from compare_digest


def test_a_wellformed_hash_is_accepted(ingatan_home: Path) -> None:
    _write_hash(ingatan_home, "0" * 64)
    (record,) = tokens.list_tokens(ingatan_home)
    assert record.hash == "0" * 64
