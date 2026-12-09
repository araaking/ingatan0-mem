from __future__ import annotations

from pathlib import Path

import pytest

from ingatan.cli.cmd_server import _apply_changes  # pyright: ignore[reportPrivateUsage]
from ingatan.errors import ConfigError
from ingatan.integrations._shared import ConfigChange


def test_a_stale_later_file_blocks_every_write(tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    second.write_text("{}\n", encoding="utf-8")
    changes = [
        ConfigChange(path=first, before="", after='{"x": 1}\n'),
        ConfigChange(path=second, before="{ }\n", after='{"y": 1}\n'),
    ]
    with pytest.raises(ConfigError):
        _apply_changes("demo", changes, assume_yes=True, interactive=False)
    assert not first.exists()
    assert second.read_text(encoding="utf-8") == "{}\n"
