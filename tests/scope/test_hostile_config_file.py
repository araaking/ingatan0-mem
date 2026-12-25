"""A `.ingatan.toml` that came with a repository gives one clear error, soon."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import load_home_config, resolve_scope

NAMES = b'business = "tokoku"\nagent = "claude-code"\n'


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b"# caf\xe9\n", "not valid TOML"),
        (b"x = " + b"[" * 15_000 + b"]" * 15_000, "not valid TOML|too large"),
        (b"x = " + b"{a=" * 5_000 + b"1" + b"}" * 5_000, "not valid TOML"),
        (b"x = " + b"9" * 5_000, "not valid TOML"),
        (b"x = [", "not valid TOML"),
        (b".".join([b"a"] * 40_000) + b" = 1\n", "too large"),
        (b"#" * 5_000_000, "too large"),
    ],
    ids=["latin-1", "deep-array", "deep-table", "digits", "cut", "dotted", "huge"],
)
def test_a_hostile_project_file_is_a_config_error(
    ingatan_home: Path, tmp_path: Path, body: bytes, reason: str
) -> None:
    (tmp_path / ".ingatan.toml").write_bytes(NAMES + body)
    started = time.perf_counter()
    with pytest.raises(ConfigError, match=reason) as caught:
        resolve_scope(tmp_path, {"INGATAN_HOME": str(ingatan_home)})
    assert ".ingatan.toml" in caught.value.message
    assert time.perf_counter() - started < 5


def test_the_home_file_may_be_larger_and_is_checked_the_same_way(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    config = ingatan_home / "config.toml"
    config.write_text("# note\n" * 20_000 + 'default_agent = "a1"\n', encoding="utf-8")
    assert load_home_config(ingatan_home) == {"default_agent": "a1"}
    config.write_bytes(b"\xff\xfe")
    with pytest.raises(ConfigError):
        load_home_config(ingatan_home)
