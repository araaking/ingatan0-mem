from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.integrations import _shared
from ingatan.integrations._hooks import read_transcript_assistant_delta
from ingatan.integrations._shared import ConfigChange, write_change
from ingatan.scope import Scope

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")


@posix_only
def test_write_change_keeps_a_private_file_private(tmp_path: Path) -> None:
    tmp_path = tmp_path / "cfg"
    tmp_path.mkdir()
    target = tmp_path / "settings.json"
    target.write_text("{}\n", encoding="utf-8")
    target.chmod(0o600)
    write_change(ConfigChange(path=target, before="{}\n", after='{"a": 1}\n', note=""))
    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


@posix_only
def test_write_change_new_file_is_private(tmp_path: Path) -> None:
    target = tmp_path / "new.json"
    write_change(ConfigChange(path=target, before="", after="{}\n", note=""))
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_write_change_leaves_no_temp_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = tmp_path / "cfg"
    tmp_path.mkdir()
    target = tmp_path / "settings.json"
    target.write_text("{}\n", encoding="utf-8")

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(_shared.os, "replace", boom)
    with pytest.raises(ConfigError):
        write_change(ConfigChange(path=target, before="{}\n", after="[]\n", note=""))
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]
    assert target.read_text(encoding="utf-8") == "{}\n"


@posix_only
def test_resolve_ingatan_command_does_not_follow_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "Cellar" / "1.0" / "bin" / "ingatan"
    real.parent.mkdir(parents=True)
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o755)
    link = tmp_path / "bin" / "ingatan"
    link.parent.mkdir()
    link.symlink_to(real)
    monkeypatch.setattr(sys, "argv", [str(link)])
    assert _shared.resolve_ingatan_command() == str(link)
    monkeypatch.setattr(sys, "argv", ["something-else"])
    monkeypatch.setattr(_shared.shutil, "which", lambda _n: str(link))
    assert _shared.resolve_ingatan_command() == str(link)


def test_cache_path_detection() -> None:
    assert _shared.is_ephemeral_command("/home/u/.cache/uv/archive-v0/abc/bin/ingatan")
    assert _shared.is_ephemeral_command("/home/u/.cache/uv/builds-v0/x/bin/ingatan")
    assert not _shared.is_ephemeral_command("/usr/local/bin/ingatan")


def _line(role: str, text: str) -> str:
    return json.dumps({"type": role, "message": {"role": role, "content": text}})


def test_partial_transcript_line_is_not_consumed(ingatan_home: Path, tmp_path: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    transcript = tmp_path / "t.jsonl"
    full = _line("assistant", "halo dunia")
    transcript.write_bytes(full[:20].encode())
    assert read_transcript_assistant_delta(scope, str(transcript)) == ""
    transcript.write_bytes((full + "\n").encode())
    assert read_transcript_assistant_delta(scope, str(transcript)) == "halo dunia"


def test_complete_json_without_newline_is_consumed(ingatan_home: Path, tmp_path: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    transcript = tmp_path / "t.jsonl"
    transcript.write_bytes(_line("assistant", "balasan").encode())
    assert read_transcript_assistant_delta(scope, str(transcript)) == "balasan"
    assert read_transcript_assistant_delta(scope, str(transcript)) == ""
