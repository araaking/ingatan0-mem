"""Static bearer tokens for HTTP mode (FR-58). Each token maps to one (business, agent) scope.

This is the HTTP equivalent of `.ingatan.toml`: the client cannot choose its scope. Only the
SHA-256 hash of a token is stored, in `<INGATAN_HOME>/tokens.json`. This module is pure
standard library (no `mcp`, `starlette` or `pydantic`), so the CLI can manage tokens cheaply.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from ingatan import timeutil
from ingatan.errors import ConfigError, NotFoundError
from ingatan.scope import (
    DEFAULT_EPISODE_SHARE,
    DEFAULT_MAX_PINNED,
    DEFAULT_TOKEN_BUDGET,
    ConsolidateConfig,
    EpisodesConfig,
    Scope,
    load_home_config,
    parse_bool,
    parse_consolidate,
    parse_embeddings,
    parse_env_timezone,
    parse_episode_share,
    parse_episodes_config,
    parse_feedback_enabled,
    parse_llm,
    parse_max_pinned,
    parse_recall_token_budget,
    parse_record_misses,
    parse_timezone,
    parse_token_budget,
    validate_agent,
    validate_business,
)

__all__ = [
    "TOKEN_PREFIX",
    "Token",
    "TokenStore",
    "add",
    "hash_token",
    "list_tokens",
    "revoke",
    "tokens_path",
]

_T = TypeVar("_T")

TOKEN_PREFIX = "igt_"
FILE_NAME = "tokens.json"
LOCK_NAME = ".tokens.lock"
FILE_VERSION = 2

# Windows refuses access for a moment to a file that was just replaced (a virus scanner or
# the indexer still has it open), where POSIX never does: there a read or a replace that
# meets PermissionError is tried again, for about a second in all.
_RETRY_ACCESS = os.name == "nt"
_ACCESS_RETRIES = 20
_ACCESS_RETRY_SECONDS = 0.05

_LOCK_MAP_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _private_folder(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        home.chmod(0o700)


def _lock_key(home: Path) -> str:
    r"""Which in-process lock guards `home`'s token file: a name worked out from the path
    alone, never by asking the file system.

    `Path.resolve()` opens the file on Windows, and while another handle holds it (a virus
    scanner checking the file just replaced) it can come back as `\\?\C:\...` instead of
    `C:\...`. Two threads then took two different locks for one file, wrote it at the same
    time and lost each other's tokens.
    """
    return os.path.normcase(os.path.abspath(tokens_path(home)))


@contextlib.contextmanager
def _tokens_lock(home: Path) -> Iterator[None]:
    """Serialize `tokens.json` read-modify-write cycles across threads and processes.

    Threads of one process share a `threading.Lock`; processes lock `.tokens.lock` in the
    data folder (`flock` on POSIX, `msvcrt.locking` on Windows). The lock file lives in the
    data folder itself (mode 0700), not in the shared temp folder: there its name was
    predictable, so another local user could create it first and make `ingatan token add`
    and `ingatan token revoke` fail for good.
    """
    key = _lock_key(home)
    with _LOCK_MAP_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
    lock.acquire()
    fd: int | None = None
    try:
        if os.name == "posix":
            import fcntl

            _private_folder(home)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(home / LOCK_NAME, flags, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
        elif sys.platform == "win32":
            import msvcrt

            _private_folder(home)
            fd = os.open(home / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
            # One byte at offset 0. LK_LOCK tries for about ten seconds, then raises.
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fd is not None and os.name == "posix":
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            elif fd is not None and sys.platform == "win32":
                import msvcrt

                with contextlib.suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        lock.release()


@dataclass(frozen=True)
class Token:
    """One stored record. `hash` is the SHA-256 hex digest of the raw token."""

    id: str
    hash: str
    business: str
    agent: str
    label: str
    created: str
    read_only: bool = False


def tokens_path(home: Path) -> Path:
    return home / FILE_NAME


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


_HASH_FORMAT = re.compile(r"[0-9a-f]{64}")


class _UnreadableError(ConfigError):
    """The file could not be read for an OS reason (too many open files, a sharing
    violation). It may read fine a moment later, unlike a file that is invalid."""


def _record(item: object) -> Token:
    if not isinstance(item, dict):
        raise ConfigError("A record in tokens.json is not an object.")
    data: dict[str, Any] = item  # pyright: ignore[reportUnknownVariableType]
    try:
        values = {name: data[name] for name in ("id", "hash", "business", "agent", "created")}
    except KeyError as exc:
        raise ConfigError(f"A record in tokens.json has no {exc.args[0]!r} field.") from exc
    label = data.get("label", "")
    if not all(isinstance(v, str) for v in (*values.values(), label)):
        raise ConfigError("A record in tokens.json has a field that is not text.")
    read_only = data.get("read_only", False)
    if not isinstance(read_only, bool):
        raise ConfigError("A record in tokens.json has a 'read_only' field that is not a boolean.")
    # `hash_token` gives 64 lowercase hex digits. Anything else (also a non-ASCII value,
    # which makes `hmac.compare_digest` raise TypeError) can never match a token.
    if not _HASH_FORMAT.fullmatch(values["hash"]):
        raise ConfigError(
            f"The record {values['id']!r} in tokens.json has a 'hash' that is not 64 "
            "lowercase hex digits."
        )
    return Token(label=label, read_only=read_only, **values)


def _with_access_retries(action: Callable[[], _T]) -> _T:
    """`action()`, tried again on PermissionError where `_RETRY_ACCESS` says so."""
    attempts = _ACCESS_RETRIES if _RETRY_ACCESS else 1
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(_ACCESS_RETRY_SECONDS)
    raise AssertionError("unreachable")  # pragma: no cover


def _read(path: Path) -> list[Token]:
    """The records in the file. A missing file means no tokens."""
    try:
        text = _with_access_retries(lambda: path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise _UnreadableError(f"Cannot read {path}: {exc}") from exc
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f'{path} must hold an object with a "tokens" list.')
    version = document.get("version", 1)  # pyright: ignore[reportUnknownVariableType]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ConfigError(f"{path} has an invalid version {version!r}.")
    if version > FILE_VERSION:
        raise ConfigError(
            f"{path} is at format version {version}, newer than this Ingatan supports "
            f"({FILE_VERSION}). Upgrade Ingatan."
        )
    if version >= 2 and "entries" in document:
        items = document.get("entries")  # pyright: ignore[reportUnknownVariableType]
    else:
        items = document.get("tokens")  # pyright: ignore[reportUnknownVariableType]
    if not isinstance(items, list):
        raise ConfigError(f'{path} must hold an object with a "tokens" list.')
    return [_record(item) for item in items]  # pyright: ignore[reportUnknownVariableType]


def _serialize_record(record: Token) -> dict[str, Any]:
    data = asdict(record)
    if not record.read_only:
        data.pop("read_only", None)
    return data


def _write(path: Path, records: list[Token]) -> None:
    """Atomic rewrite: a temp file in the same folder, then `os.replace`.

    `mkstemp` creates the file with mode 0600 on POSIX; Windows has no such mode bits.
    When any record is `read_only`, writes format version 2 (`"version": 2, "entries": [...]`)
    so an older Ingatan (which ignores unknown keys under `"tokens"`) refuses the file instead
    of granting write access to a read-only token.
    """
    _private_folder(path.parent)
    serialized = [_serialize_record(r) for r in records]
    doc: dict[str, Any] = (
        {"version": FILE_VERSION, "entries": serialized}
        if any(r.read_only for r in records)
        else {"tokens": serialized}
    )
    payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tokens-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            os.chmod(temp_name, 0o600)
        _with_access_retries(lambda: os.replace(temp_name, path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def new_secret() -> str:
    """`igt_` plus 32 random bytes, URL-safe base64 without padding."""
    body = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    return TOKEN_PREFIX + body


def add(
    home: Path, business: str, agent: str, label: str = "", *, read_only: bool = False
) -> tuple[str, Token]:
    """Create a token for a scope. Returns the raw token (shown once) and its stored record."""
    business = validate_business(business)
    agent = validate_agent(agent)
    path = tokens_path(home)
    with _tokens_lock(home):
        records = _read(path)
        taken = {r.id for r in records}
        token_id = f"t_{secrets.token_hex(4)}"
        while token_id in taken:  # pragma: no cover - 1 in 4 billion
            token_id = f"t_{secrets.token_hex(4)}"
        raw = new_secret()
        record = Token(
            id=token_id,
            hash=hash_token(raw),
            business=business,
            agent=agent,
            label=label.strip(),
            created=timeutil.iso(timeutil.now()),
            read_only=bool(read_only),
        )
        _write(path, [*records, record])
        return raw, record


def list_tokens(home: Path) -> list[Token]:
    return _read(tokens_path(home))


def revoke(home: Path, token_id: str) -> Token:
    """Remove a record. Raises `NotFoundError` for an unknown id."""
    path = tokens_path(home)
    with _tokens_lock(home):
        records = _read(path)
        kept = [r for r in records if r.id != token_id]
        if len(kept) == len(records):
            raise NotFoundError(f"No token {token_id}. Run `ingatan token list` to see the ids.")
        removed = next(r for r in records if r.id == token_id)
        _write(path, kept)
        return removed


class TokenStore:
    """Resolves a raw token to its `Scope`, re-reading the file when it changes on disk."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self._lock = threading.RLock()
        self._signature: tuple[int, int, int] | None = None
        self._loaded = False
        self._records: list[Token] = []
        self._cfg_signature: tuple[int, int, int] | None = None
        self._cfg_loaded = False
        self._home_cfg: dict[str, Any] = {}

    def _refresh_home_config(self) -> dict[str, Any]:
        with self._lock:
            cfg_path = self.home / "config.toml"
            try:
                stat = cfg_path.stat()
                sig: tuple[int, int, int] | None = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            except OSError:
                sig = None
            if self._cfg_loaded and sig == self._cfg_signature:
                return self._home_cfg
            self._home_cfg = load_home_config(self.home) if sig is not None else {}
            self._cfg_signature = sig
            self._cfg_loaded = True
            return self._home_cfg

    @property
    def signature(self) -> tuple[int, int, int] | None:
        """The `tokens.json` file signature as of the last read (`_refresh`).

        A cheap change check: an HTTP app compares it between requests instead of
        re-reading the file on every call. Read-only; refresh happens in `_refresh`.
        """
        with self._lock:
            return self._signature

    def active_scopes(self) -> set[tuple[str, str]]:
        """Currently authorized `(business, agent)` pairs from `tokens.json`."""
        with self._lock:
            self._refresh()
            return {(r.business, r.agent) for r in self._records}

    def server_read_only(self) -> bool:
        """Server-wide read-only: `INGATAN_READ_ONLY`, else `[server] read_only` of the home config.

        The same precedence as stdio and the CLI. A read-only token is read-only whatever
        this says; callers combine the two.
        """
        raw_env = (os.environ.get("INGATAN_READ_ONLY") or "").strip()
        if raw_env:
            return parse_bool(raw_env, label="INGATAN_READ_ONLY")
        home_cfg = self._refresh_home_config()
        server_section = home_cfg.get("server")
        if isinstance(server_section, dict) and "read_only" in server_section:
            return parse_bool(
                server_section["read_only"],
                label=f"[server] read_only in {self.home / 'config.toml'}",
            )
        return False

    def active_scope_keys(self) -> set[tuple[str, str, bool]]:
        """Currently authorized `(business, agent, effective read_only)` triples.

        `read_only` is the token's own flag combined with the server-wide setting
        (`server_read_only`), so it matches `Scope.read_only` of a looked-up token.
        """
        with self._lock:
            self._refresh()
            server_ro = self.server_read_only()
            return {(r.business, r.agent, r.read_only or server_ro) for r in self._records}

    def _refresh(self) -> None:
        with self._lock:
            path = tokens_path(self.home)
            try:
                stat = path.stat()
                signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            except OSError:
                signature = None
            if self._loaded and signature == self._signature:
                return
            try:
                records = _read(path) if signature is not None else []
            except _UnreadableError:
                # A failed read says nothing about the file. Keep what the last good read gave
                # (nothing on the first one) and do not store the signature, so the next
                # request reads again instead of answering 401 until the file changes.
                return
            except ConfigError:
                records = []  # an invalid file lets nobody in
            self._records = records
            self._signature = signature
            self._loaded = True

    def count(self) -> int:
        with self._lock:
            self._refresh()
            return len(self._records)

    def lookup(self, raw: str) -> Scope | None:
        """The scope of a valid token, else None. Compares hashes in constant time.

        Raises `ConfigError` when the token is valid but `config.toml` of the data folder
        is not: that is the server's problem, not a wrong token, and saying "unauthorized"
        (and counting it as a failed attempt) would hide it from whoever runs the server.
        """
        with self._lock:
            self._refresh()
            records = list(self._records)
        digest = hash_token(raw)
        match: Token | None = None
        for record in records:  # no early exit: the time does not depend on the match
            if hmac.compare_digest(record.hash, digest):
                match = record
        if match is None:
            return None
        try:
            business = validate_business(match.business)
            agent = validate_agent(match.agent)
        except ConfigError:
            return None  # a hand-edited record with a bad name routes nowhere
        home_cfg = self._refresh_home_config()
        home_origin = str(self.home / "config.toml")
        parsed_budget = parse_token_budget(home_cfg, home_origin)
        budget = DEFAULT_TOKEN_BUDGET if parsed_budget is None else parsed_budget
        raw_approval_env = (os.environ.get("INGATAN_REQUIRE_APPROVAL") or "").strip()
        if raw_approval_env:
            require_approval = parse_bool(raw_approval_env, label="INGATAN_REQUIRE_APPROVAL")
        elif "require_approval" in home_cfg:
            require_approval = parse_bool(
                home_cfg["require_approval"], label=f"require_approval in {home_origin}"
            )
        else:
            require_approval = False
        embeddings = parse_embeddings(os.environ, {}, home_cfg, home_origin=home_origin)
        llm = parse_llm(os.environ, {}, home_cfg, home_origin=home_origin)
        share = parse_episode_share(home_cfg, home_origin)
        max_pinned = parse_max_pinned(home_cfg, home_origin)
        recall_budget = parse_recall_token_budget(home_cfg, home_origin)
        tz_name = parse_env_timezone(os.environ) or parse_timezone(home_cfg, home_origin) or ""
        raw_fb_env = (os.environ.get("INGATAN_FEEDBACK_ENABLED") or "").strip()
        fb_enabled = (
            parse_bool(raw_fb_env, label="INGATAN_FEEDBACK_ENABLED")
            if raw_fb_env
            else bool(parse_feedback_enabled(home_cfg, home_origin))
        )
        cons_base = parse_consolidate(home_cfg, home_origin) or ConsolidateConfig()
        raw_cons_env = (os.environ.get("INGATAN_CONSOLIDATE_ENABLED") or "").strip()
        cons_cfg = (
            ConsolidateConfig(
                enabled=parse_bool(raw_cons_env, label="INGATAN_CONSOLIDATE_ENABLED"),
                min_new_facts=cons_base.min_new_facts,
                min_hours=cons_base.min_hours,
            )
            if raw_cons_env
            else cons_base
        )
        raw_misses_env = (os.environ.get("INGATAN_RECORD_MISSES") or "").strip()
        rec_misses = (
            parse_bool(raw_misses_env, label="INGATAN_RECORD_MISSES")
            if raw_misses_env
            else bool(parse_record_misses(home_cfg, home_origin))
        )
        ep_cfg: EpisodesConfig = parse_episodes_config(
            os.environ, {}, home_origin, home_cfg, home_origin
        )
        return Scope(
            business=business,
            agent=agent,
            home=self.home,
            token_budget=budget,
            require_approval=require_approval,
            embeddings=embeddings,
            llm=llm,
            episode_share=DEFAULT_EPISODE_SHARE if share is None else share,
            read_only=match.read_only or self.server_read_only(),
            max_pinned=DEFAULT_MAX_PINNED if max_pinned is None else max_pinned,
            recall_token_budget=recall_budget,
            timezone=tz_name,
            feedback_enabled=fb_enabled,
            consolidate=cons_cfg,
            record_misses=rec_misses,
            episodes=ep_cfg,
        )
