"""How a caller starts the shared embedding process: which program, which environment.

The caller is not always Ingatan's own interpreter: the Hermes plugin runs inside Hermes,
whose Python may reach Ingatan only through a path the plugin added and has none of the
model packages. And it may hold API keys the shared process has no use for.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ingatan.search import shared

IDLE = 120
SERVE_ARGS = ["embeddings", "serve", "--idle-seconds", str(IDLE)]


@pytest.fixture(autouse=True)
def fresh_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "_probe_cache", {})
    monkeypatch.delenv("INGATAN_BIN", raising=False)


def fake_ingatan(folder: Path) -> Path:
    """An executable named like the installed tool, in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    name = "ingatan.exe" if os.name == "nt" else "ingatan"
    path = folder / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_the_child_environment_keeps_ingatan_and_system_names_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-the-child")
    monkeypatch.setenv("HERMES_GATEWAY_TOKEN", "secret")
    monkeypatch.setenv("INGATAN_EMBED_THREADS", "2")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")  # Windows Python needs it for sockets
    env = shared._child_env()  # pyright: ignore[reportPrivateUsage]
    assert "OPENAI_API_KEY" not in env
    assert "HERMES_GATEWAY_TOKEN" not in env
    assert env["INGATAN_EMBED_THREADS"] == "2"
    assert env["INGATAN_HOME"] == os.environ["INGATAN_HOME"]
    assert env["LC_ALL"] == "C.UTF-8"
    assert env["SYSTEMROOT"] == r"C:\Windows"
    assert env["PATH"] == os.environ["PATH"]


def test_ingatan_bin_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGATAN_BIN", "/opt/ingatan/bin/ingatan")
    command = shared._serve_command(IDLE, {}, None)  # pyright: ignore[reportPrivateUsage]
    assert command == ["/opt/ingatan/bin/ingatan", *SERVE_ARGS]


def test_this_interpreter_when_it_can_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tool = fake_ingatan(tmp_path / "bin")
    monkeypatch.setattr(shared, "_interpreter_can_serve", lambda env, cwd: True)
    command = shared._serve_command(IDLE, {"PATH": str(tool.parent)}, None)  # pyright: ignore[reportPrivateUsage]
    assert command == [sys.executable, "-m", "ingatan.cli", *SERVE_ARGS]


def test_the_installed_tool_when_this_interpreter_cannot_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tool = fake_ingatan(tmp_path / "bin")
    monkeypatch.setattr(shared, "_interpreter_can_serve", lambda env, cwd: False)
    command = shared._serve_command(IDLE, {"PATH": str(tool.parent)}, None)  # pyright: ignore[reportPrivateUsage]
    assert Path(command[0]).resolve() == tool.resolve()
    assert command[1:] == SERVE_ARGS


def test_this_interpreter_when_there_is_no_better_choice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(shared, "_interpreter_can_serve", lambda env, cwd: False)
    command = shared._serve_command(IDLE, {"PATH": str(tmp_path)}, None)  # pyright: ignore[reportPrivateUsage]
    assert command[0] == sys.executable


def test_the_probe_answers_for_a_fresh_process_and_is_asked_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = shared._child_env()  # pyright: ignore[reportPrivateUsage]
    # Where the optional vector packages are installed, a fresh process can serve. Without
    # them the probe correctly says "no", so this one premise is skipped on such a machine;
    # the rest of the test needs no packages.
    probed = ("ingatan.cli", "numpy", "onnxruntime", "sentencepiece")
    if all(importlib.util.find_spec(name) for name in probed):
        assert shared._interpreter_can_serve(env, None) is True  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(shared, "_probe_cache", {})
    # A module a fresh process cannot find gives a clean "no", which is remembered.
    monkeypatch.setattr(
        shared,
        "_PROBE",
        "import importlib.util as u, sys; sys.exit(0 if u.find_spec('no_such_mod_xyz') else 1)",
    )
    assert shared._interpreter_can_serve(env, None) is False  # pyright: ignore[reportPrivateUsage]
    calls: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a))
    assert shared._interpreter_can_serve(env, None) is False  # pyright: ignore[reportPrivateUsage]
    assert calls == []


def test_a_probe_that_cannot_run_keeps_this_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no fork")

    monkeypatch.setattr(subprocess, "run", broken)
    assert shared._interpreter_can_serve({}, None) is None  # pyright: ignore[reportPrivateUsage]
    command = shared._serve_command(IDLE, {}, None)  # pyright: ignore[reportPrivateUsage]
    assert command[0] == sys.executable


def test_the_child_gets_the_scrubbed_environment_and_the_data_folder(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    seen: dict[str, Any] = {}

    class FakePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            seen["argv"] = argv
            seen.update(kwargs)

        def wait(self) -> int:
            return 0

    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-the-child")
    monkeypatch.setattr(shared, "_interpreter_can_serve", lambda env, cwd: True)
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    shared._spawn(IDLE)  # pyright: ignore[reportPrivateUsage]
    assert "OPENAI_API_KEY" not in seen["env"]
    assert seen["env"]["INGATAN_HOME"] == str(ingatan_home)
    # `python -m` puts the working folder first on sys.path: never the caller's project.
    assert Path(seen["cwd"]) == ingatan_home
    assert seen["stdout"] == subprocess.DEVNULL
