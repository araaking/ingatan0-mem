"""One process holds the embedding model; every Ingatan server asks it for vectors.

Each stdio server otherwise loads its own copy of the model. With `[embeddings] shared`,
the servers of one data folder share a single process instead: `serve` is that process,
`request` is how a server asks it.

How they find and trust each other:

- The process listens on 127.0.0.1 only, on a port the operating system picks, and writes
  `<INGATAN_HOME>/run/embed.json` (pid, port and a random token), readable by the user
  alone. The file never holds fact text, and nothing else is written to disk. A caller
  trusts the file only when it is a regular file of this user that nobody else can read or
  write, in a folder of this user that nobody else can write to (POSIX): otherwise another
  user could point it at a listener of their own.
- A caller always connects to 127.0.0.1, whatever the file says, so text cannot be sent off
  the machine. Before it sends any text it makes the listener prove that it holds the token
  (an HMAC over fresh random bytes from both sides), and proves the same in return. A port
  that another program took over after a crash therefore receives a few random bytes and
  nothing else. The token itself never travels.
- Every exchange has one deadline, not a limit per read. Whatever goes wrong surfaces as
  `Unavailable`, an `OSError`, which the embedding layer already turns into "no vector":
  the server then answers from the word index, exactly as it does when the model is missing.

Frames are a 4-byte big-endian length and that many bytes. A request is one JSON frame; the
answer is one JSON frame (`ok`, and `error` or `dims` and `count`) followed, for vectors, by
one frame of little-endian float32. Texts arrive already prefixed for their model, so the
process only turns texts into vectors. It loads the model on the first request, never
downloads one, and leaves after `idle_unload_seconds` without a request.
"""

from __future__ import annotations

import array
import contextlib
import errno
import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.scope import data_home
from ingatan.search import local

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

__all__ = [
    "HOST",
    "Refused",
    "SharedStatus",
    "Unavailable",
    "embed",
    "request",
    "serve",
    "state_file",
    "status",
    "stop",
]

HOST = "127.0.0.1"
STATE_DIR = "run"
STATE_NAME = "embed.json"
PROTOCOL = 1
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024
MAX_VECTOR_BYTES = 256 * 1024 * 1024
_NONCE_BYTES = 32
_PROOF_BYTES = 32
_HANDSHAKE_SECONDS = 5.0
_REQUEST_SECONDS = 60.0
_CONTROL_SECONDS = 2.0
_TICK_SECONDS = 0.25
_LOOK_UP_SECONDS = 0.1  # how often a waiting handshake checks whether it was dropped
_OWNERSHIP_CHECK_SECONDS = 1.0
# Connections that have not proved the token yet, at most this many at once. Each holds a
# thread and a file descriptor for up to `_HANDSHAKE_SECONDS`; past this the process waits
# for one to finish before it accepts the next, instead of running out of either.
MAX_PENDING_HANDSHAKES = 32
# When every slot is taken by a connection that has not proved the token, one that has had
# this long is closed for the next. A caller needs a few milliseconds; without this another
# user of the machine could hold all slots with silent connections, and every recall would
# wait until its timeout.
PENDING_GRACE_SECONDS = 0.25
# Total concurrent connections (handshake + authenticated payload read / model wait), so
# post-auth callers cannot spawn unbounded threads or hold unbounded 32 MiB request buffers.
MAX_ACTIVE_CONNECTIONS = 32
# How long a process that is leaving waits for the connections it already accepted.
_DRAIN_SECONDS = _HANDSHAKE_SECONDS + 2 * _REQUEST_SECONDS
# `accept` errors after which the listener is gone for good. Anything else (no descriptor or
# memory left for a moment, a connection reset before it was accepted) passes.
_FATAL_ACCEPT_ERRORS = frozenset(
    code
    for code in (
        getattr(errno, "EBADF", None),
        getattr(errno, "EINVAL", None),
        getattr(errno, "ENOTSOCK", None),
        getattr(errno, "EOPNOTSUPP", None),
    )
    if code is not None
)
# `timeout` is how long a caller waits for the process to be there and to shake hands. How
# long the model may take is a different question: it grows with the number of texts, and
# the first request also loads the model. So the answer gets this much per text on top.
ANSWER_SECONDS_PER_TEXT = 5.0
# A caller that finds no process starts one, but not more often than this: when the process
# cannot start at all, every tool call would otherwise launch another.
SPAWN_INTERVAL_SECONDS = 30.0


class Unavailable(OSError):
    """The shared process cannot be reached, cannot be trusted, or could not embed."""


class Refused(Unavailable):
    """The process answered, and the answer was an error (a missing model file, say).

    Starting another process would not help, so the caller does not try.
    """


@dataclass(frozen=True)
class SharedStatus:
    pid: int
    port: int


@dataclass(frozen=True)
class _State:
    pid: int
    port: int
    token: bytes


# ---- the state file -------------------------------------------------------------------------


def state_file(home: Path | None = None) -> Path:
    """Where the process of this data folder records its pid, port and token."""
    base = data_home() if home is None else home
    return base / STATE_DIR / STATE_NAME


def _state_path(home: Path | None = None) -> Path:
    return state_file(home)


class _Untrusted(ValueError):
    """The state file, or its folder, could have been written by someone else."""


def _check_private_folder(folder: Path) -> None:
    """The folder belongs to this user and nobody else can write to it (POSIX only)."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return
    info = os.stat(folder)
    if info.st_uid != getuid() or info.st_mode & 0o022:
        raise _Untrusted(f"{folder} is not a folder only this user can write to")


def _state_text(home: Path | None = None) -> str:
    """The state file's text, if it can be trusted (see the module docstring).

    Raises `OSError` when it cannot be read and `_Untrusted` (a `ValueError`) when another
    user could have written it: a symlink, not a regular file, owned by someone else, open
    to others, or in a folder that others can write to.
    """
    path = _state_path(home)
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return path.read_text(encoding="utf-8")
    _check_private_folder(path.parent)
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _Untrusted(f"{path} is a symbolic link") from exc
        raise
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise _Untrusted(f"{path} is not a regular file")
        if info.st_uid != getuid() or info.st_mode & 0o077:
            raise _Untrusted(f"{path} is not private to this user")
        return handle.read().decode("utf-8")


def _parse_state(text: str) -> _State | None:
    try:
        raw: Any = json.loads(text)
        if not isinstance(raw, dict) or raw.get("v") != PROTOCOL:
            return None
        port, pid = raw.get("port"), raw.get("pid")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        token = bytes.fromhex(str(raw.get("token")))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ValueError:
        return None
    if not isinstance(port, int) or not isinstance(pid, int) or isinstance(port, bool):
        return None
    if not 0 < port < 65536 or len(token) != _NONCE_BYTES:
        return None
    return _State(pid=pid, port=port, token=token)


def _read_state(home: Path | None = None) -> _State | None:
    try:
        text = _state_text() if home is None else _state_text(home)
        return _parse_state(text)
    except (OSError, ValueError):  # ValueError: bytes that are not UTF-8 (a corrupt file)
        return None


@contextlib.contextmanager
def _state_dir_lock(folder: Path) -> Iterator[None]:
    """Serialize state-file replace and shutdown unlink across processes (POSIX flock on dir)."""
    if _fcntl is None or not folder.is_dir():
        yield
        return
    try:
        dir_fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        yield
        return
    try:
        with contextlib.suppress(OSError):
            _fcntl.flock(dir_fd, _fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            _fcntl.flock(dir_fd, _fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(dir_fd)


def _write_state(path: Path, state: _State) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path.parent, 0o700)
    # A folder someone else can write to would let them swap the file for their own.
    _check_private_folder(path.parent)
    with _state_dir_lock(path.parent):
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)  # left by a process that had this pid; never written through
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "v": PROTOCOL,
                    "pid": state.pid,
                    "port": state.port,
                    "token": state.token.hex(),
                },
                handle,
            )
        os.replace(temporary, path)


def _unlink_if_owned(path: Path, token: bytes) -> None:
    """Remove `path` only if it still names this process (token + pid) under the folder lock."""
    with _state_dir_lock(path.parent):
        if _ownership(token):
            with contextlib.suppress(OSError):
                path.unlink()


def _ownership(token: bytes) -> bool | None:
    """Whether the state file names the process that holds `token`.

    True or False when the file could be read (a missing file is False: it was taken away,
    and so is one that is not text: it names no process). None when it could not be read
    just now: on Windows a file that is being replaced or scanned refuses a read for a
    moment, and that is no reason for the process to leave.
    """
    try:
        text = _state_text()
    except FileNotFoundError:
        return False
    except OSError:
        return None
    except ValueError:
        return False
    current = _parse_state(text)
    return current is not None and hmac.compare_digest(current.token, token)


# ---- frames and the handshake ---------------------------------------------------------------


class _Deadline:
    """A moment by which a whole exchange must be over.

    A socket timeout alone bounds each read: a peer that sends one byte just in time, again
    and again, keeps the other side waiting as long as it likes. Every send and every read
    of an exchange takes what is left until its deadline instead.

    With `given_up`, a read looks up every `_LOOK_UP_SECONDS` whether it returns True and ends
    then. Another thread cannot end the read by shutting the socket down: Windows leaves it
    waiting.
    """

    def __init__(self, seconds: float, given_up: Callable[[], bool] | None = None) -> None:
        self._at = time.monotonic() + seconds
        self._given_up = given_up

    def apply(self, sock: socket.socket) -> None:
        left = self._at - time.monotonic()
        if left <= 0:
            raise TimeoutError("the exchange took longer than its time limit")
        if self._given_up is not None:
            if self._given_up():
                raise ConnectionError("the connection was given up")
            left = min(left, _LOOK_UP_SECONDS)
        sock.settimeout(left)

    def read(self, sock: socket.socket, size: int) -> bytes:
        while True:
            self.apply(sock)
            try:
                return sock.recv(size)
            except TimeoutError:
                if self._given_up is None:
                    raise


def _send(sock: socket.socket, payload: bytes, deadline: _Deadline) -> None:
    deadline.apply(sock)
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _receive_exactly(sock: socket.socket, count: int, deadline: _Deadline) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = deadline.read(sock, min(remaining, 1024 * 1024))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _receive(sock: socket.socket, limit: int, deadline: _Deadline) -> bytes:
    (length,) = struct.unpack(">I", _receive_exactly(sock, 4, deadline))
    if length > limit:
        raise ValueError(f"a frame of {length} bytes is over the limit of {limit}")
    return _receive_exactly(sock, length, deadline)


def _proof(token: bytes, role: bytes, first: bytes, second: bytes) -> bytes:
    return hmac.new(token, role + first + second, hashlib.sha256).digest()


def _connect(state: _State, timeout: float) -> socket.socket:
    """A connection to a listener that has proved it holds the token. No text sent yet."""
    deadline = _Deadline(timeout)  # the connection and the whole handshake together
    sock = socket.create_connection((HOST, state.port), timeout=timeout)
    try:
        mine = secrets.token_bytes(_NONCE_BYTES)
        _send(sock, mine, deadline)
        answer = _receive(sock, _NONCE_BYTES + _PROOF_BYTES, deadline)
        theirs, proof = answer[:_NONCE_BYTES], answer[_NONCE_BYTES:]
        if len(answer) != _NONCE_BYTES + _PROOF_BYTES or not hmac.compare_digest(
            proof, _proof(state.token, b"server", mine, theirs)
        ):
            raise Unavailable("the listener on the recorded port is not the shared process")
        _send(sock, _proof(state.token, b"client", theirs, mine), deadline)
    except BaseException:
        sock.close()
        raise
    return sock


def _call(
    state: _State,
    payload: dict[str, Any],
    *,
    timeout: float,
    vectors: bool = False,
    answer_timeout: float | None = None,
) -> tuple[dict[str, Any], bytes]:
    """One request and its answer. Every failure becomes `Unavailable`.

    `timeout` bounds the connection and the handshake together; `answer_timeout` (default:
    the same) bounds sending the request and receiving the whole answer. Each is one
    deadline, not a limit per read.
    """
    try:
        with _connect(state, timeout) as sock:
            deadline = _Deadline(timeout if answer_timeout is None else answer_timeout)
            _send(sock, json.dumps(payload, ensure_ascii=False).encode("utf-8"), deadline)
            header: Any = json.loads(_receive(sock, MAX_HEADER_BYTES, deadline))
            if not isinstance(header, dict):
                raise ValueError("the answer is not a JSON object")
            if not header.get("ok"):  # pyright: ignore[reportUnknownMemberType]
                raise Refused(str(header.get("error") or "the shared process refused"))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            blob = _receive(sock, MAX_VECTOR_BYTES, deadline) if vectors else b""
    except Unavailable:
        raise
    except (OSError, ValueError) as exc:
        raise Unavailable(f"the shared embedding process did not answer: {exc}") from exc
    return header, blob  # pyright: ignore[reportUnknownVariableType]


# ---- the caller's side ----------------------------------------------------------------------


def request(
    texts: Sequence[str],
    *,
    model_name: str,
    model_dir: Path | str,
    threads: int,
    timeout: float,
) -> list[list[float]]:
    """Vectors for `texts`, in order, from the running process. Never starts one.

    Raises `Unavailable` when no process runs, when it cannot be trusted, when it does not
    answer within `timeout` seconds, or when the model failed there (the message says why).
    """
    if not texts:
        return []
    state = _read_state()
    if state is None:
        raise Unavailable(f"the shared embedding process is not running (no {_state_path()})")
    header, blob = _call(
        state,
        {
            "op": "embed",
            "model": model_name,
            "model_dir": str(model_dir),
            "threads": threads,
            "texts": list(texts),
        },
        timeout=timeout,
        vectors=True,
        answer_timeout=timeout + ANSWER_SECONDS_PER_TEXT * len(texts),
    )
    dims, count = header.get("dims"), header.get("count")
    if (
        not isinstance(dims, int)
        or isinstance(dims, bool)
        or not isinstance(count, int)
        or isinstance(count, bool)
        or dims <= 0
        or count != len(texts)
        or len(blob) != dims * count * 4
    ):
        raise Unavailable("the shared embedding process sent vectors of the wrong shape")
    flat = array.array("f")
    flat.frombytes(blob)
    if sys.byteorder == "big":
        flat.byteswap()
    return [list(flat[index * dims : (index + 1) * dims]) for index in range(count)]


_spawn_lock = threading.Lock()
_last_spawn = float("-inf")
_spawn_event: threading.Event | None = None


# What the shared process inherits from its caller. Ingatan's own settings and what an
# interpreter needs to start and find its packages; nothing else. A caller can be another
# application (the Hermes plugin runs inside Hermes), whose API keys must not end up in a
# long-lived process that never needs them. Compared upper-case: Windows names are not
# case-sensitive. SYSTEMROOT in particular: without it Python on Windows cannot open sockets.
_CHILD_ENV_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "USERNAME",
        "SHELL",
        "LANG",
        "LANGUAGE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "OMP_NUM_THREADS",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "ALLUSERSPROFILE",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "OS",
    }
)
_CHILD_ENV_PREFIXES = ("INGATAN_", "LC_")
# Run by the caller's interpreter, in the child's environment: can a fresh process there
# start the serve command and load the model? `find_spec` locates without importing.
_PROBE = (
    "import importlib.util as u, sys; "
    "sys.exit(0 if all(u.find_spec(m) for m in "
    "('ingatan.cli', 'numpy', 'onnxruntime', 'sentencepiece')) else 1)"
)
_PROBE_SECONDS = 15.0
_probe_lock = threading.Lock()
_probe_cache: dict[str, bool] = {}


def _child_env() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if name.upper() in _CHILD_ENV_NAMES or name.upper().startswith(_CHILD_ENV_PREFIXES)
    }


def _child_cwd() -> str | None:
    """The data folder: `python -m` puts the working folder first on `sys.path`, and the
    caller's working folder can be any project (a `numpy.py` there must not be imported)."""
    try:
        home = data_home()
        home.mkdir(parents=True, exist_ok=True)
        return str(home)
    except OSError:
        return None


def _interpreter_can_serve(env: Mapping[str, str], cwd: str | None) -> bool | None:
    """True or False when a fresh `sys.executable` can (not) run the serve command with the
    model packages; None when that could not be found out. Asked once per process."""
    with _probe_lock:
        if sys.executable in _probe_cache:
            return _probe_cache[sys.executable]
    try:
        done = subprocess.run(
            [sys.executable, "-c", _PROBE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(env),
            cwd=cwd,
            timeout=_PROBE_SECONDS,
            check=False,
        )
    except Exception:
        return None
    if done.returncode not in (0, 1):
        return None
    result = done.returncode == 0
    with _probe_lock:
        _probe_cache[sys.executable] = result
    return result


def _serve_command(idle_unload_seconds: int, env: Mapping[str, str], cwd: str | None) -> list[str]:
    """How to start `ingatan embeddings serve`.

    `INGATAN_BIN` (an `ingatan` executable) when set. Otherwise this interpreter, when a fresh
    process of it has Ingatan and the model packages: that is the case for the MCP server and
    the CLI, and keeps caller and process on the same version. Otherwise the `ingatan` on
    PATH: a caller that is another application (the Hermes plugin runs inside Hermes, whose
    Python may reach Ingatan only through a path its plugin added, and lacks the model
    packages) starts the installed tool instead. With none of these, this interpreter.
    """
    args = ["embeddings", "serve", "--idle-seconds", str(idle_unload_seconds)]
    explicit = os.environ.get("INGATAN_BIN", "").strip()
    if explicit:
        return [explicit, *args]
    here = [sys.executable, "-m", "ingatan.cli", *args]
    if _interpreter_can_serve(env, cwd) is False:
        found = shutil.which("ingatan", path=env.get("PATH"))
        if found:
            return [found, *args]
    return here


def _spawn(idle_unload_seconds: int) -> None:
    """Start the process, detached from this one, with nothing connected to its streams.

    A stdio MCP server speaks its protocol on stdout, so the child must never inherit it.
    """
    env = _child_env()
    cwd = _child_cwd()
    options: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
        "cwd": cwd,
    }
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        options["start_new_session"] = True
    child = subprocess.Popen(_serve_command(idle_unload_seconds, env, cwd), **options)
    # Collect its exit status when it leaves, so it never lingers as a defunct process.
    threading.Thread(target=child.wait, name="ingatan-shared-reaper", daemon=True).start()


def _process_answered() -> None:
    """The process was there and answered. The spawn limit is for a process that cannot
    start; one that came up and later left on idleness is started again without waiting."""
    global _last_spawn
    with _spawn_lock:
        _last_spawn = float("-inf")


def _start_process(idle_unload_seconds: int) -> bool:
    """Start the process unless this caller tried a moment ago. True if it was started."""
    global _last_spawn
    with _spawn_lock:
        now = time.monotonic()
        if now - _last_spawn < SPAWN_INTERVAL_SECONDS:
            return False
        _last_spawn = now
    try:
        _spawn(idle_unload_seconds)
    except OSError:
        return False
    return True


def embed(
    texts: Sequence[str],
    *,
    model_name: str,
    model_dir: Path | str,
    threads: int,
    idle_unload_seconds: int,
    timeout: float,
) -> list[list[float]]:
    """Vectors for `texts` from the shared process, starting it when it is not there.

    One attempt to start it, at most once per `SPAWN_INTERVAL_SECONDS` in this process, a
    wait of at most `timeout` seconds for it to answer, then one retry. Concurrent threads
    in the same process wait on an in-flight startup instead of failing early. Raises
    `Unavailable` when that is not enough; the model is never loaded into the calling process
    instead.
    """
    global _last_spawn, _spawn_event
    try:
        vectors = request(
            texts, model_name=model_name, model_dir=model_dir, threads=threads, timeout=timeout
        )
        _process_answered()
        return vectors
    except Refused:
        raise
    except Unavailable:
        # A process that is there and answers a ping did not fail for want of being started:
        # it is slow, or busy with someone else's texts. Starting another, or sending the
        # same texts again behind the first, would only add to its queue.
        if status() is not None:
            raise
        wait_event: threading.Event | None = None
        own_event: threading.Event | None = None
        with _spawn_lock:
            if _spawn_event is not None:
                wait_event = _spawn_event
            else:
                now = time.monotonic()
                if now - _last_spawn < SPAWN_INTERVAL_SECONDS:
                    raise
                _last_spawn = now
                own_event = threading.Event()
                _spawn_event = own_event
        if wait_event is not None:
            wait_event.wait(timeout)
            if status() is None:
                raise
        else:
            assert own_event is not None
            try:
                try:
                    _spawn(idle_unload_seconds)
                except OSError:
                    raise Unavailable("could not start the shared embedding process") from None
                deadline = time.monotonic() + timeout
                while status() is None:
                    if time.monotonic() >= deadline:
                        raise Unavailable(
                            "the shared embedding process was started but did not answer"
                        )
                    time.sleep(0.05)
            finally:
                with _spawn_lock:
                    if _spawn_event is own_event:
                        _spawn_event = None
                own_event.set()
    vectors = request(
        texts, model_name=model_name, model_dir=model_dir, threads=threads, timeout=timeout
    )
    _process_answered()
    return vectors


def status(home: Path | None = None) -> SharedStatus | None:
    """The process that answers for this data folder, or None when none does."""
    state = _read_state(home)
    if state is None:
        return None
    try:
        header, _ = _call(state, {"op": "ping"}, timeout=_CONTROL_SECONDS)
    except Unavailable:
        return None
    pid = header.get("pid")
    return SharedStatus(pid=pid if isinstance(pid, int) else state.pid, port=state.port)


def stop() -> bool:
    """Ask the running process to leave. False when none answered."""
    state = _read_state()
    if state is None:
        return False
    try:
        _call(state, {"op": "stop"}, timeout=_CONTROL_SECONDS)
    except Unavailable:
        return False
    return True


# ---- the process ------------------------------------------------------------------------------


def _listen() -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind((HOST, 0))
        listener.listen(16)
    except BaseException:
        listener.close()
        raise
    return listener


class _Server:
    def __init__(self, token: bytes) -> None:
        self.token = token
        self.stop = threading.Event()
        self.handshakes = threading.BoundedSemaphore(MAX_PENDING_HANDSHAKES)
        self.active_slots = threading.BoundedSemaphore(MAX_ACTIVE_CONNECTIONS)
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)  # notified when `_active` drops
        self._model_lock = threading.Lock()  # one forward pass at a time
        self._active = 0  # connections accepted and not yet closed, in any phase
        self._pending: dict[socket.socket, float] = {}  # not proved yet, oldest first
        self._busy = 0  # connections that proved the token and are not yet answered
        self._last_used = time.monotonic()

    def idle_seconds(self) -> float:
        """How long nothing has been embedded; 0 while a caller with the token is served.

        A caller counts from the moment it has proved the token, not only while the model
        runs: a request that is still arriving must not see the process leave under it.
        """
        with self._lock:
            return 0.0 if self._busy else time.monotonic() - self._last_used

    def accepted(self) -> None:
        """Count a connection before its thread starts, so `drain` cannot miss it."""
        with self._lock:
            self._active += 1

    def take_slot(self, slots: threading.BoundedSemaphore) -> bool:
        """One of `slots`, or False when none is free after a tick."""
        if slots.acquire(blocking=False):
            return True
        self._close_a_silent_connection()
        return slots.acquire(timeout=_TICK_SECONDS)

    def _close_a_silent_connection(self) -> None:
        with self._lock:
            oldest = next(iter(self._pending), None)
            if oldest is None or time.monotonic() - self._pending[oldest] < PENDING_GRACE_SECONDS:
                return
            # Its thread sees that it is off the list, closes the socket and gives the slots
            # back: at once where the shutdown wakes it, else when it looks up.
            del self._pending[oldest]
            with contextlib.suppress(OSError):
                oldest.shutdown(socket.SHUT_RDWR)

    def _was_dropped(self, conn: socket.socket) -> bool:
        with self._lock:
            return conn not in self._pending

    def cancel_accepted(self) -> None:
        """Roll back `accepted()` and both concurrency slots if handler thread start failed."""
        self.handshakes.release()
        self.active_slots.release()
        with self._settled:
            self._active -= 1
            self._settled.notify_all()

    def drain(self, seconds: float) -> None:
        """Wait (at most `seconds`) until every accepted connection has been closed."""
        deadline = time.monotonic() + seconds
        with self._settled:
            while self._active:
                left = deadline - time.monotonic()
                if left <= 0:
                    return
                self._settled.wait(left)

    def handle(self, conn: socket.socket) -> None:
        pending = True  # still holds one of the `handshakes` slots

        def proved() -> None:
            nonlocal pending
            if pending:
                pending = False
                with self._lock:
                    self._pending.pop(conn, None)
                self.handshakes.release()

        with self._lock:
            self._pending[conn] = time.monotonic()
        try:
            with conn:
                try:
                    handshake = _Deadline(_HANDSHAKE_SECONDS, lambda: self._was_dropped(conn))
                    theirs = _receive(conn, _NONCE_BYTES, handshake)
                    mine = secrets.token_bytes(_NONCE_BYTES)
                    _send(conn, mine + _proof(self.token, b"server", theirs, mine), handshake)
                    proof = _receive(conn, _PROOF_BYTES, handshake)
                    if not hmac.compare_digest(proof, _proof(self.token, b"client", mine, theirs)):
                        return  # a caller without the token gets no answer
                    proved()
                    with self._lock:
                        self._busy += 1
                    try:
                        message: Any = json.loads(
                            _receive(conn, MAX_REQUEST_BYTES, _Deadline(_REQUEST_SECONDS))
                        )
                        if isinstance(message, dict):
                            self._answer(conn, message)  # pyright: ignore[reportUnknownArgumentType]
                    finally:
                        with self._lock:
                            self._busy -= 1
                except (OSError, ValueError, RecursionError):
                    return
        finally:
            proved()
            self.active_slots.release()
            with self._settled:
                self._active -= 1
                self._settled.notify_all()

    def _answer(self, conn: socket.socket, message: dict[str, Any]) -> None:
        def header(**fields: Any) -> None:
            _send(conn, json.dumps(fields).encode("utf-8"), _Deadline(_REQUEST_SECONDS))

        op = message.get("op")
        if op == "ping":
            header(ok=True, pid=os.getpid())
        elif op == "stop":
            header(ok=True)
            self.stop.set()
        elif op == "embed":
            texts = message.get("texts")
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):  # pyright: ignore[reportUnknownVariableType]
                header(ok=False, error="`texts` must be a list of strings")
                return
            try:
                with self._model_lock:
                    vectors = local.embed(
                        [str(t) for t in texts],  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
                        model_name=str(message.get("model") or ""),
                        model_dir=str(message.get("model_dir") or ""),
                        threads=int(message.get("threads") or 2),
                        # The process leaves as a whole when idle; until then the model stays.
                        idle_unload_seconds=0,
                    )
            except Exception as exc:  # the caller falls back to the word index
                header(ok=False, error=f"{type(exc).__name__}: {exc}")
                return
            finally:
                with self._lock:
                    self._last_used = time.monotonic()
            dims = len(vectors[0]) if vectors else 0
            if any(len(vector) != dims for vector in vectors):
                header(ok=False, error="the model returned vectors of different lengths")
                return
            flat = array.array("f")
            for vector in vectors:
                flat.extend(vector)
            if sys.byteorder == "big":
                flat.byteswap()
            header(ok=True, dims=dims, count=len(vectors))
            _send(conn, flat.tobytes(), _Deadline(_REQUEST_SECONDS))
        else:
            header(ok=False, error=f"unknown request {op!r}")


def serve(*, idle_unload_seconds: int) -> None:
    """Be the shared process for this data folder until idle, stopped or replaced.

    Returns at once when another process already answers. `idle_unload_seconds` of 0 means
    never leave on idleness. The process also leaves when its state file is deleted or
    names another process, which settles two that started at the same moment. Leaving, it
    stops accepting first and then lets the connections it already accepted finish.
    """
    if status() is not None:
        return
    token = secrets.token_bytes(_NONCE_BYTES)
    listener = _listen()
    server = _Server(token)
    try:
        _write_state(
            _state_path(), _State(pid=os.getpid(), port=listener.getsockname()[1], token=token)
        )
        listener.settimeout(_TICK_SECONDS)
        checked = time.monotonic()
        while not server.stop.is_set():
            if idle_unload_seconds > 0 and server.idle_seconds() >= idle_unload_seconds:
                break
            now = time.monotonic()
            if now - checked >= _OWNERSHIP_CHECK_SECONDS:
                checked = now
                if _ownership(token) is False:
                    break
            if not server.take_slot(server.active_slots):
                continue  # active connection cap reached
            if not server.take_slot(server.handshakes):
                server.active_slots.release()
                continue  # as many callers as allowed are still proving themselves
            try:
                conn, _address = listener.accept()
            except TimeoutError:
                server.handshakes.release()
                server.active_slots.release()
                continue
            except OSError as exc:
                server.handshakes.release()
                server.active_slots.release()
                if exc.errno in _FATAL_ACCEPT_ERRORS:
                    break
                # Out of descriptors or memory for a moment (a flood of connections that
                # never prove the token, say): wait for some to be closed, keep serving.
                time.sleep(_TICK_SECONDS)
                continue
            server.accepted()
            try:
                threading.Thread(
                    target=server.handle, args=(conn,), name="ingatan-shared-handle", daemon=True
                ).start()
            except RuntimeError:
                with contextlib.suppress(OSError):
                    conn.close()
                server.cancel_accepted()
                time.sleep(_TICK_SECONDS)
                continue
            except BaseException:
                with contextlib.suppress(OSError):
                    conn.close()
                server.cancel_accepted()
                raise
    finally:
        listener.close()
        _unlink_if_owned(_state_path(), token)
        server.drain(_DRAIN_SECONDS)
        local.unload()
