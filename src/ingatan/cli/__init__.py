"""Command line entry point: `ingatan` (bare: the MCP server), `ingatan <command>`."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typer import Typer

    app: Typer

__all__ = ["app", "main"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from ingatan.cli.commands import app as cli_app

        globals()["app"] = cli_app
        return cli_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), "app"})


def _limit_math_threads() -> None:
    """Keep NumPy's BLAS to one thread without eagerly importing `ingatan.search.local`."""
    if "numpy" not in sys.modules:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _use_utf8() -> None:
    """NFR-17: Indonesian text must not crash or turn into mojibake on a Windows console.

    stdin too, because hooks receive their JSON there.
    """
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")


def _parse_hook_argv(argv: Sequence[str]) -> tuple[str, str, str | None] | None:
    """Parse simple `ingatan hook ...` argv without importing Typer.

    Returns `(event, harness, agent)` for unambiguous hook calls, or `None` to fall back
    to Typer for `--help`, errors, root options, or complex argument forms.
    """
    if len(argv) < 2 or argv[0] != "hook":
        return None
    event: str | None = None
    harness = "claude-code"
    agent: str | None = None
    i = 1
    while i < len(argv):
        token = argv[i]
        if token in ("-h", "--help", "--"):
            return None
        if token == "--harness":
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                return None
            harness = argv[i + 1]
            i += 2
            continue
        if token.startswith("--harness="):
            harness = token[len("--harness=") :]
            i += 1
            continue
        if token == "--agent":
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                return None
            agent = argv[i + 1]
            i += 2
            continue
        if token.startswith("--agent="):
            agent = token[len("--agent=") :]
            i += 1
            continue
        if token.startswith("-"):
            return None
        if event is not None:
            return None
        event = token
        i += 1
    if event is None:
        return None
    return event, harness, agent


def _dispatch_hook(argv: Sequence[str]) -> bool:
    """Run simple `ingatan hook` invocations directly without importing Typer."""
    parsed = _parse_hook_argv(argv)
    if parsed is None:
        return False
    event, harness, agent = parsed
    from ingatan.integrations._quick import answer

    done = answer(event, harness)
    if done is not None:
        with contextlib.suppress(OSError, ValueError):
            sys.stdout.write(done)
            sys.stdout.flush()
        return True
    try:
        import inspect

        from ingatan.integrations.claude_code.hooks import run

        sig = inspect.signature(run)
        kwargs: dict[str, Any] = {}
        if "harness" in sig.parameters:
            kwargs["harness"] = harness
        if "agent" in sig.parameters and agent is not None:
            kwargs["agent"] = agent
        run(event, **kwargs)
    except (Exception, SystemExit) as exc:
        from ingatan.cli.cmd_server import _log_hook_failure  # pyright: ignore[reportPrivateUsage]

        _log_hook_failure(event, exc)
    return True


def main() -> None:
    _use_utf8()
    _limit_math_threads()
    if _dispatch_hook(sys.argv[1:]):
        return
    from ingatan.errors import IngatanError

    try:
        cli_app = globals()["app"]
    except KeyError:
        cli_app = __getattr__("app")
    try:
        cli_app(prog_name="ingatan")
    except IngatanError as exc:
        sys.stderr.write(f"ingatan: {exc.message}\n")
        raise SystemExit(1) from None
    except OSError as exc:  # the output, for a command that does not catch it itself
        sys.stderr.write(f"ingatan: {exc}\n")
        _finish_output(quiet=True)
        raise SystemExit(1) from None
    except SystemExit as exc:
        _finish_output(quiet=bool(exc.code))  # a command that failed has said why
        raise


def _finish_output(*, quiet: bool) -> None:
    """Write out what is still buffered while something can be said about a failure.

    Left to the interpreter's own exit, a reader that has gone (`ingatan log | head`) prints
    "Exception ignored ..." and ends the process with status 120.
    """
    try:
        sys.stdout.flush()
    except (OSError, ValueError) as exc:
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        if not quiet and not isinstance(exc, BrokenPipeError):
            with contextlib.suppress(OSError, ValueError):
                sys.stderr.write(f"ingatan: cannot write the output: {exc}\n")
        raise SystemExit(1) from None
