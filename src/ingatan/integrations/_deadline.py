"""Cross-platform fail-open hook deadline (SIGALRM on POSIX main thread, Timer elsewhere)."""

from __future__ import annotations

import contextlib
import os
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from ingatan.integrations._shared import ERROR_LOG_NAME
from ingatan.scope import (
    DEFAULT_HOOK_DEADLINE_MS,
    MAX_HOOK_DEADLINE_MS,
    MIN_HOOK_DEADLINE_MS,
    data_home,
    parse_hook_deadline_ms,
)

__all__ = [
    "DEFAULT_HOOK_DEADLINE_MS",
    "MAX_HOOK_DEADLINE_MS",
    "MIN_HOOK_DEADLINE_MS",
    "hook_deadline",
    "resolve_deadline_ms",
]


def resolve_deadline_ms(
    configured_ms: int | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve hook deadline in ms from `INGATAN_HOOK_DEADLINE_MS`, `configured_ms`, or default.

    Valid positive integers are clamped to `[MIN_HOOK_DEADLINE_MS, MAX_HOOK_DEADLINE_MS]`.
    Invalid, non-numeric, empty, zero, or negative env values fall back to `configured_ms`
    (if valid positive int) else `DEFAULT_HOOK_DEADLINE_MS` (never minimum `100`).
    """
    base = (
        parse_hook_deadline_ms(configured_ms, default=DEFAULT_HOOK_DEADLINE_MS)
        if configured_ms is not None
        else DEFAULT_HOOK_DEADLINE_MS
    )
    source = os.environ if env is None else env
    raw_env = source.get("INGATAN_HOOK_DEADLINE_MS")
    if raw_env is not None:
        return parse_hook_deadline_ms(raw_env, default=base)
    return base


@contextmanager
def hook_deadline(ms: int, home: Path | None, event: str) -> Iterator[None]:
    """Enforce a fail-open wall-clock deadline around hook execution.

    On timeout, writes one breadcrumb line directly via low-level `os.open`/`os.write`/`os.close`
    and terminates the process with `os._exit(0)` so stdout never receives truncated JSON.
    """
    if ms <= 0:
        yield
        return

    folder = home if home is not None else data_home()
    log_path = folder / ERROR_LOG_NAME

    def _on_timeout(*_args: object) -> None:
        try:
            iso_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            line = f"{iso_now}\thook-timeout\t{event}\t{ms}ms\n".encode("utf-8", errors="replace")
            with contextlib.suppress(OSError):
                folder.mkdir(parents=True, exist_ok=True)
                folder.chmod(0o700)
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except BaseException:
            pass
        os._exit(0)

    setitimer = getattr(signal, "setitimer", None)
    sigalrm = getattr(signal, "SIGALRM", None)
    itimer_real = getattr(signal, "ITIMER_REAL", None)
    if (
        os.name != "nt"
        and threading.current_thread() is threading.main_thread()
        and callable(setitimer)
        and sigalrm is not None
        and itimer_real is not None
    ):
        prev_handler = signal.signal(sigalrm, _on_timeout)
        try:
            setitimer(itimer_real, ms / 1000.0)
            yield
        finally:
            with contextlib.suppress(OSError, ValueError):
                setitimer(itimer_real, 0)
            signal.signal(sigalrm, prev_handler)
    else:
        timer = threading.Timer(ms / 1000.0, _on_timeout)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
