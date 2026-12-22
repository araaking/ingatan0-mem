"""One advisory lock per data folder: who uses the store, and who may replace its files.

Every process that holds a database connection open holds `store.lock` shared. `restore` and
`repair` take it exclusively, so they never swap a file under a running server. The lock file
is never a database file: closing a descriptor of a database would drop SQLite's own locks.

POSIX uses `flock`. Windows has no shared mode in `msvcrt`, so each user locks one byte of
its own and the exclusive holder locks all of them. A file system that supports neither
leaves the store unlocked: `restore` and `repair` then rely on the user stopping the
servers. On Linux `exclusive` also looks for processes that hold the database files open,
which catches a server that was started before this lock existed.
"""

from __future__ import annotations

import contextlib
import errno
import os
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from ingatan.errors import ConfigError

__all__ = ["LOCK_NAME", "exclusive", "hold_shared", "process_alive"]

LOCK_NAME = "store.lock"
_SLOTS = 4096  # Windows: one byte per process using the store
# Windows locks are mandatory: a locked byte cannot be read. These lie far past the end of the
# file, so a backup tool or a scan of the folder can still read it.
_BASE = 1 << 30
_SHARED_WAIT = 10.0
_IN_USE = (
    "Another process is using the store in this data folder. Stop every `ingatan serve` "
    "(quit the MCP clients that started them), `ingatan studio` and agent hosts that load "
    "the Ingatan plugin, then run this again. Nothing was changed."
)
_BUSY = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK})

_GUARD = threading.RLock()
# Per data folder: [descriptor, number of holders in this process, locked byte (Windows)].
_HELD: dict[tuple[int, int], list[int]] = {}


def process_alive(pid: int) -> bool:
    """Cross-platform PID liveness (best effort; unknown => assume alive)."""
    if pid <= 0:
        return False
    try:
        if os.name == "nt":  # pragma: no cover - `os.kill(pid, 0)` would end the process
            import ctypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid
            )
            if handle:
                # An ended process can still be opened while anything holds a handle to it
                # (its parent, usually). A process object is signalled once it has ended.
                ended = ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0  # type: ignore[attr-defined]
                ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
                return not ended
            return False
        os.kill(pid, 0)
        return True
    except PermissionError:
        # EPERM on POSIX means the process exists under another UID.
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return False


def _try_lock(fd: int, *, shared: bool) -> int | None:
    """Lock without waiting. The locked byte (0 on POSIX), or None when someone else holds it.

    A file system without locks counts as locked: there is nothing to wait for.
    """
    try:
        if os.name == "nt":  # pragma: no cover - exercised on Windows only
            import msvcrt

            slot = random.randrange(_SLOTS) if shared else 0
            os.lseek(fd, _BASE + slot, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1 if shared else _SLOTS)  # type: ignore[attr-defined]
            return slot
        import fcntl

        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in _BUSY:
            return None
    return 0


def _unlock_windows(fd: int, slot: int, length: int) -> None:  # pragma: no cover
    import msvcrt

    with contextlib.suppress(OSError):
        os.lseek(fd, _BASE + slot, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, length)  # type: ignore[attr-defined]


def _wait_for(fd: int, *, shared: bool, wait: float) -> int | None:
    deadline = time.monotonic() + wait
    while True:
        slot = _try_lock(fd, shared=shared)
        if slot is not None or time.monotonic() >= deadline:
            return slot
        time.sleep(0.05)


def _key(folder: Path) -> tuple[int, int]:
    """The folder itself, however it is spelled (one system call: this runs on every open)."""
    state = os.stat(folder)
    return state.st_dev, state.st_ino


def _open(folder: Path) -> int | None:
    path = folder / LOCK_NAME
    for flags in (os.O_RDWR | os.O_CREAT, os.O_RDONLY):  # a read-only data folder
        with contextlib.suppress(OSError):
            return os.open(path, flags, 0o600)
    return None


def hold_shared(folder: Path) -> Callable[[], None]:
    """Mark this process as a user of the store in `folder`. Returns the release function."""
    key = _key(folder)
    with _GUARD:
        entry = _HELD.get(key)
        if entry is None:
            fd = _open(folder)
            if fd is None:
                return lambda: None
            slot = _wait_for(fd, shared=True, wait=_SHARED_WAIT)
            if slot is None:
                os.close(fd)
                raise ConfigError(
                    "The memory store is being repaired or restored. Try again when that ends."
                )
            entry = _HELD[key] = [fd, 0, slot]
        entry[1] += 1

    def release() -> None:
        with _GUARD:
            held = _HELD.get(key)
            if held is None:
                return
            held[1] -= 1
            if held[1] <= 0:
                del _HELD[key]
                os.close(held[0])  # closing the descriptor releases the lock

    return release


def _opened_elsewhere(files: Sequence[Path]) -> bool:
    """Whether another process of this user has one of `files` open (Linux `/proc`)."""
    wanted = {os.path.realpath(path) for path in files}
    me = str(os.getpid())
    with contextlib.suppress(OSError):
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or pid == me:
                continue
            with contextlib.suppress(OSError):
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    with contextlib.suppress(OSError):
                        if os.readlink(f"/proc/{pid}/fd/{fd}") in wanted:
                            return True
    return False


@contextlib.contextmanager
def exclusive(folder: Path, files: Sequence[Path] = (), *, wait: float = 3.0) -> Iterator[None]:
    """Hold the store in `folder` alone, or raise `ConfigError` when another process uses it.

    `files` are the database files about to be replaced. `wait` leaves a short-lived hook
    the time to finish. Connections of this process itself do not block.
    """
    deadline = time.monotonic() + wait
    watched = [p.with_name(p.name + suffix) for p in files for suffix in ("", "-wal", "-shm")]
    with _GUARD:
        folder.mkdir(parents=True, exist_ok=True)
        own = _HELD.get(_key(folder))
        fd = own[0] if own is not None else _open(folder)
        if fd is None:
            raise ConfigError(f"Cannot create the lock file in {folder}. Nothing was changed.")
        try:
            if own is not None and os.name == "nt":  # pragma: no cover
                _unlock_windows(fd, own[2], 1)
            if _wait_for(fd, shared=False, wait=wait) is None:
                raise ConfigError(_IN_USE)
            while _opened_elsewhere(watched):
                if time.monotonic() >= deadline:
                    raise ConfigError(_IN_USE)
                time.sleep(0.1)
            yield
        finally:
            if os.name == "nt":  # pragma: no cover
                _unlock_windows(fd, 0, _SLOTS)
            if own is None:
                os.close(fd)
            else:
                # Converting a `flock` may drop it first, so take the shared lock again.
                own[2] = _wait_for(fd, shared=True, wait=_SHARED_WAIT) or 0
