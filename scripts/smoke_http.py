"""Maintainer smoke test: a real `ingatan serve --http` process on a real loopback socket.

    python scripts/smoke_http.py [--keep]

The automated tests drive the HTTP app in process. This script starts the server of the
current checkout as a child process, talks MCP to it with `urllib`, and prints one PASS/FAIL
line per check. It exits non-zero when any check fails.

Everything happens in a fresh temporary INGATAN_HOME (never the real `~/.ingatan`), reached
through the environment of the child processes only. Tokens are read from the CLI output and
are never printed. Each server is terminated through its own `Popen` handle, also on failure.
Standard library only; local only (127.0.0.1).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUSINESS = "tokoku"
AGENT = "penguji"
FACT = "Ongkir ke Bandung Rp 15.000 per kg lewat kurir reguler."
QUERY = "ongkir Bandung"
DEFAULT_TOOLS = {
    "brief",
    "recall",
    "remember",
    "supersede",
    "confirm",
    "retract",
    "forget",
    "history",
}
READ_TOOLS = {"brief", "recall", "history"}
MCP_PATH = "/mcp"
SESSION_HEADER = "X-Ingatan-Session"
SERVED_MARKER = "already shown in this session"
CLI_TIMEOUT = 120
REQUEST_TIMEOUT = 30
START_TIMEOUT = 60
LAUNCH = "from ingatan.cli import main; main()"


# --------------------------------------------------------------------------- pure helpers


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


def child_env(home: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process: no INGATAN_* of the caller, a throwaway home."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("INGATAN_")}
    env["INGATAN_HOME"] = str(home)
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra or {})
    return env


def ingatan_command(*args: str) -> list[str]:
    """Command line that runs the current checkout's CLI (the package has no `__main__`)."""
    return [sys.executable, "-c", LAUNCH, *args]


def token_from_output(output: str) -> str:
    """The raw token `ingatan token add` prints on its last non-empty line."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines or " " in lines[-1]:
        raise ValueError("no token on the last line of the `token add` output")
    return lines[-1]


def parse_body(body: str) -> dict[str, Any]:
    """A JSON-RPC answer, whether the server sent plain JSON or one SSE `data:` event."""
    text = body.strip()
    if text.startswith("{"):
        data = json.loads(text)
    else:
        events = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")]
        if not events:
            raise ValueError(f"neither JSON nor an event stream: {text[:80]!r}")
        data = json.loads(events[-1])
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    return data


def tool_names(answer: Mapping[str, Any]) -> set[str]:
    return {str(t.get("name")) for t in answer.get("result", {}).get("tools", [])}


def call_failed(answer: Mapping[str, Any]) -> bool:
    """True when a `tools/call` answer is a JSON-RPC error or a tool error."""
    if "error" in answer:
        return True
    result = answer.get("result")
    return not isinstance(result, dict) or bool(result.get("isError"))  # pyright: ignore[reportUnknownMemberType]


def call_text(answer: Mapping[str, Any]) -> str:
    result = answer.get("result", {})
    parts = result.get("content", []) if isinstance(result, dict) else []  # pyright: ignore[reportUnknownVariableType]
    return "\n".join(
        str(p.get("text", ""))
        for p in parts
        if isinstance(p, dict) and p.get("type") == "text"  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    )


def render_table(checks: Sequence[Check]) -> str:
    width = max((len(c.name) for c in checks), default=0)
    lines = [
        f"{'PASS' if c.passed else 'FAIL'}  {c.name.ljust(width)}"
        + (f"  {c.detail}" if c.detail else "")
        for c in checks
    ]
    failed = sum(1 for c in checks if not c.passed)
    lines.append(
        f"{len(checks) - failed}/{len(checks)} passed" + (f", {failed} FAILED" if failed else "")
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- processes


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_cli(args: Sequence[str], env: Mapping[str, str]) -> str:
    done = subprocess.run(
        ingatan_command(*args),
        env=dict(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=CLI_TIMEOUT,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"`ingatan {' '.join(args[:2])}` exited {done.returncode}: {done.stderr.strip()[-300:]}"
        )
    return done.stdout


def terminate(proc: subprocess.Popen[bytes]) -> None:
    """Stop a child this script started: polite first, then forced. Never raises."""
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


@contextlib.contextmanager
def serving(
    home: Path,
    log_dir: Path,
    label: str,
    extra_args: Sequence[str] = (),
    extra_env: Mapping[str, str] | None = None,
) -> Iterator[str]:
    """Run `ingatan serve --http` on a free loopback port; yield its base URL."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = log_dir / f"server-{label}.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            ingatan_command(
                "serve", "--http", "--host", "127.0.0.1", "--port", str(port), *extra_args
            ),
            env=child_env(home, extra_env),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + START_TIMEOUT
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server {label} exited early ({proc.returncode}); see {log_path}"
                    )
                try:
                    with urllib.request.urlopen(f"{base}/healthz", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, OSError):
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"server {label} did not answer within {START_TIMEOUT}s; see {log_path}"
                    )
                time.sleep(0.2)
            yield base
        finally:
            terminate(proc)


def post(
    base: str, token: str | None, body: Mapping[str, Any], headers: Mapping[str, str] | None = None
) -> tuple[int, str]:
    """POST one JSON-RPC message to the MCP path. Returns (status, body text)."""
    request_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    request_headers.update(headers or {})
    request = urllib.request.Request(
        base + MCP_PATH,
        data=json.dumps(body).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


_ids = iter(range(1, 10**9))


def rpc(
    base: str,
    token: str | None,
    method: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    status, text = post(
        base,
        token,
        {"jsonrpc": "2.0", "id": next(_ids), "method": method, "params": dict(params or {})},
        headers,
    )
    if status != 200:
        raise RuntimeError(f"{method} answered HTTP {status}")
    return parse_body(text)


def list_tools(base: str, token: str) -> set[str]:
    return tool_names(rpc(base, token, "tools/list"))


def call_tool(
    base: str,
    token: str,
    name: str,
    arguments: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return rpc(base, token, "tools/call", {"name": name, "arguments": dict(arguments)}, headers)


# --------------------------------------------------------------------------- the checks


def guarded(checks: list[Check], name: str, body: Callable[[], tuple[bool, str]]) -> None:
    """Run one check; an exception is a FAIL with its message, never a crash."""
    try:
        passed, detail = body()
    except Exception as exc:
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    checks.append(Check(name, passed, detail))


def run_checks(home: Path, log_dir: Path) -> list[Check]:
    checks: list[Check] = []
    env = child_env(home)
    plain = token_from_output(
        run_cli(["token", "add", "--business", BUSINESS, "--agent", AGENT], env)
    )
    readonly = token_from_output(
        run_cli(["token", "add", "--business", BUSINESS, "--agent", AGENT, "--read-only"], env)
    )

    with serving(home, log_dir, "normal") as base:

        def auth() -> tuple[bool, str]:
            codes = [
                post(base, None, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[0],
                post(base, "x" * 40, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})[0],
            ]
            return codes == [401, 401], f"status codes {codes}"

        def tools_plain() -> tuple[bool, str]:
            names = list_tools(base, plain)
            return names == DEFAULT_TOOLS, f"{len(names)} tools"

        def write_read() -> tuple[bool, str]:
            saved = call_tool(
                base,
                plain,
                "remember",
                {"text": FACT, "keywords": ["ongkir", "tarif"], "tier": "business"},
            )
            found = call_tool(base, plain, "recall", {"query": QUERY})
            brief = call_tool(base, plain, "brief", {})
            ok = not call_failed(saved) and not call_failed(found) and "Bandung" in call_text(found)
            ok = ok and not call_failed(brief) and bool(call_text(brief).strip())
            return ok, "" if ok else f"remember={call_text(saved)[:80]!r}"

        def read_only_token() -> tuple[bool, str]:
            names = list_tools(base, readonly)
            refused = call_failed(
                call_tool(
                    base,
                    readonly,
                    "remember",
                    {"text": "Teks yang tidak boleh tersimpan.", "tier": "business"},
                )
            )
            found = call_tool(base, readonly, "recall", {"query": QUERY})
            ok = names == READ_TOOLS and refused and "Bandung" in call_text(found)
            return ok, f"tools={sorted(names)} remember_refused={refused}"

        def skip_served() -> tuple[bool, str]:
            args = {"query": QUERY, "skip_served": True}
            header = {SESSION_HEADER: f"smoke-{os.getpid()}-{int(time.time())}"}
            first = call_text(call_tool(base, plain, "recall", args, header))
            second = call_text(call_tool(base, plain, "recall", args, header))
            call_text(call_tool(base, plain, "recall", args))
            bare_second = call_text(call_tool(base, plain, "recall", args))
            ok = (
                SERVED_MARKER not in first
                and SERVED_MARKER in second
                and SERVED_MARKER not in bare_second
            )
            return (
                ok,
                f"header: second={SERVED_MARKER in second}; none: {SERVED_MARKER in bare_second}",
            )

        guarded(checks, "1 no token and wrong token get 401", auth)
        guarded(checks, "2 plain token lists the eight default tools", tools_plain)
        guarded(checks, "3 remember then recall over HTTP, brief returns text", write_read)
        guarded(
            checks, "4 read-only token: three tools, remember fails, recall works", read_only_token
        )
        guarded(checks, "7 skip_served follows X-Ingatan-Session", skip_served)

    def read_only_server(
        name: str, label: str, args: Sequence[str], extra: Mapping[str, str] | None
    ) -> None:
        def body() -> tuple[bool, str]:
            with serving(home, log_dir, label, args, extra) as base:
                names = list_tools(base, plain)
            return names == READ_TOOLS, f"tools={sorted(names)}"

        guarded(checks, name, body)

    read_only_server(
        "5 INGATAN_READ_ONLY=1: plain token lists only read tools",
        "env-read-only",
        (),
        {"INGATAN_READ_ONLY": "1"},
    )
    read_only_server(
        "6 --read-only: plain token lists only read tools", "flag-read-only", ("--read-only",), None
    )
    return sorted(checks, key=lambda c: c.name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Smoke test of `ingatan serve --http` on a real socket."
    )
    parser.add_argument(
        "--keep", action="store_true", help="Keep the temporary folder and print its path."
    )
    args = parser.parse_args(argv)

    root = Path(tempfile.mkdtemp(prefix="ingatan-smoke-http-"))
    home = root / "home"
    home.mkdir()
    try:
        checks = run_checks(home, root)
    except Exception as exc:
        print(f"setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        checks = [Check("setup", False, str(exc))]
    finally:
        if args.keep:
            print(f"kept: {root}")
        else:
            shutil.rmtree(root, ignore_errors=True)
    print(render_table(checks))
    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
