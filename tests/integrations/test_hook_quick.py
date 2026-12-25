"""Hook calls with nothing to do are answered before Ingatan is loaded, and answered alike."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes
from ingatan.integrations import _quick
from ingatan.integrations.claude_code import hooks
from ingatan.scope import Scope, open_context

posix_only = pytest.mark.skipif(os.name == "nt", reason="stdin is not read ahead on Windows")
_SRC = str(Path(__file__).resolve().parents[2] / "src")


def _bash(command: str, **fields: Any) -> dict[str, Any]:
    payload = {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": command}}
    return {
        **payload,
        "tool_response": {"stdout": "x", "stderr": "", "interrupted": False},
        **fields,
    }


def _agy(**fields: Any) -> dict[str, Any]:
    call = {"name": "run_command", "args": {"CommandLine": "ls"}}
    return {"conversationId": "c1", "toolCall": call, "lastUserInput": "Berapa ongkir?", **fields}


POST, PRE = "post-tool-use", "pre-invocation"
CASES: list[tuple[str, str, Any, bool]] = [
    # event, client, payload, answered without the hooks
    (PRE, "antigravity", _agy(invocationNum=3), True),
    ("PreInvocation", "Antigravity", _agy(invocationNum=1), True),
    (PRE, "antigravity", _agy(invocationNum=0), False),
    (PRE, "antigravity", _agy(), False),
    (PRE, "antigravity", _agy(invocationNum=True), False),
    (PRE, "claude-code", _agy(invocationNum=3), False),
    (POST, "antigravity", _agy(stepIdx=5), True),
    (POST, "antigravity", _agy(error="exit status 1"), False),
    (POST, "antigravity", _agy(result="Command exited with code 2"), False),
    (POST, "claude-code", _bash("ls -la"), True),
    ("PostToolUse", "claude-code", _bash("git status"), True),
    (POST, "claude-code", _bash("npm run lint"), False),
    (POST, "claude-code", _bash("ingatan recall ongkir"), False),
    (POST, "claude-code", _bash("ls", tool_response={"exit_code": 2}), False),
    (POST, "claude-code", _bash("ls", tool_response={"success": False}), False),
    (POST, "claude-code", _bash("ls", tool_response={"interrupted": True}), False),
    (POST, "claude-code", _bash("ls", tool_response="Exit code 2"), False),
    (POST, "claude-code", _bash("ls", exit_code=2), False),
    (POST, "claude-code", {**_bash("ls"), "tool_name": "mcp__ingatan__recall"}, False),
    (POST, "claude-code", _bash("ls", session_id=None), False),
    (POST, "codex", _bash("ls", tool_response="x", tool_use_id="c0", transcript_path="S"), True),
    (POST, "codex", _bash("ls", tool_response="x", tool_use_id="c1", transcript_path="S"), False),
    (POST, "codex", _bash("ls", tool_response="x"), False),
    ("stop", "claude-code", _bash("ls"), False),
    (POST, "claude-code", [], False),
    (POST, "claude-code", None, False),
]


class _Pipe:
    """`sys.stdin` as a real pipe that holds `body`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, body: bytes, *, close: bool = True) -> None:
        self.read, self.write = os.pipe()
        os.write(self.write, body)
        if close:
            os.close(self.write)
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(os.fdopen(self.read, "rb")))


@posix_only
@pytest.mark.parametrize(("event", "client", "payload", "quick"), CASES)
def test_the_quick_answer_is_the_answer_of_the_hooks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ingatan_home: Path,
    tmp_path: Path,
    event: str,
    client: str,
    payload: Any,
    quick: bool,
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    open_context(Scope(business="tokoku", agent="claude-code", home=ingatan_home)).close()
    if isinstance(payload, dict) and payload.get("transcript_path") == "S":  # pyright: ignore[reportUnknownMemberType]
        session = tmp_path / "rollout.jsonl"
        items = [{"type": "CommandExecution", "id": f"c{n}", "exit_code": n} for n in (0, 1)]
        session.write_text("".join(json.dumps({"payload": {"item": i}}) + "\n" for i in items))
        payload = {**payload, "transcript_path": str(session)}
    body = json.dumps(payload).encode("utf-8")
    _Pipe(monkeypatch, body)
    answer = _quick.answer(event, client)
    assert (answer is not None) == quick
    if not quick:
        assert sys.stdin.buffer.read() == body  # nothing is lost for the hooks
        return
    before = sorted(p.name for p in ingatan_home.rglob("*"))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(body)))
    assert hooks.run(event, harness=client) == 0
    assert capsys.readouterr().out == answer
    assert sorted(p.name for p in ingatan_home.rglob("*")) == before


def test_the_copied_constants_are_the_same() -> None:
    assert _quick.CHECK_WORDS == episodes.VERIFICATION_KEYWORDS
    assert (*_quick.SHELL_TOOLS, "") == hooks._SHELL_TOOLS  # pyright: ignore[reportPrivateUsage]


@posix_only
def test_a_success_after_a_failure_is_counted(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    pending = ingatan_home / "pending"
    pending.mkdir(parents=True)
    (pending / "s1.failures").write_text("{}")
    _Pipe(monkeypatch, json.dumps(_bash("ls")).encode())
    assert _quick.answer(POST, "claude-code") is None


@posix_only
def test_the_count_ends_once_no_failure_is_left_in_the_window(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    failures = ingatan_home / "pending" / "s1.failures"

    def fire(event: str, payload: dict[str, Any]) -> None:
        body = io.BytesIO(json.dumps(payload).encode())
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(body))
        hooks.run(event)

    fire("post-tool-use-failure", _bash("ls /x", tool_response=None, error="Exit code 2"))
    for _ in range(hooks.FAILURE_WINDOW - 1):
        assert failures.is_file()
        fire(POST, _bash("ls"))
    fire(POST, _bash("ls"))
    assert not failures.exists()


@posix_only
def test_stdin_that_stays_open_is_left_to_the_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _Pipe(monkeypatch, b'{"invocationNum"', close=False)
    started = time.monotonic()
    assert _quick.answer(PRE, "antigravity") is None
    assert time.monotonic() - started < 2
    os.write(pipe.write, b": 3}")
    os.close(pipe.write)
    assert sys.stdin.buffer.read() == b'{"invocationNum": 3}'


@posix_only
def test_a_quick_answer_does_not_load_ingatan(ingatan_home: Path) -> None:
    code = (
        "import sys; sys.argv = ['ingatan', 'hook', '--harness', 'antigravity', 'PreInvocation'];"
        "import ingatan.cli; ingatan.cli.main();"
        "loaded = [m for m in sys.modules if m.startswith('ingatan')];"
        "assert not {'ingatan.scope', 'ingatan.db', 'sqlite3'} & set(sys.modules), loaded"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": _SRC, "INGATAN_HOME": str(ingatan_home)},
        input=json.dumps(_agy(invocationNum=2)).encode(),
        capture_output=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"injectSteps": [], "terminationBehavior": ""}
    assert not ingatan_home.exists()
