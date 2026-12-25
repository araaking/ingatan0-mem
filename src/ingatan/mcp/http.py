"""HTTP mode (FR-58): the same eight tools over MCP streamable HTTP, one scope per token.

An outer ASGI app authenticates each request to `/mcp`, resolves the bearer token to a
`Scope` and hands the request to the MCP server of that scope. Those servers are built
lazily with `build_server(ctx)` and cached, one per `(business, agent)`. Stdio mode
(`mcp/server.py`) is not touched.

Nothing here logs or prints a token.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings

from ingatan.db import health
from ingatan.errors import ConfigError, IngatanError
from ingatan.facts import backfill
from ingatan.mcp.server import build_server, damaged_context, new_session_tag
from ingatan.scope import (
    Context,
    Scope,
    data_home,
    is_loopback_host,
    load_home_config,
    open_context,
    open_context_with_retry,
)
from ingatan.search import RecallLedger, clear_caches, drop_connection_caches, unload_local_models
from ingatan.search import embed as embed_store
from ingatan.search.local import limit_math_threads
from ingatan.tokens import TokenStore, hash_token

__all__ = ["DEFAULT_HOST", "DEFAULT_PORT", "HTTPApp", "build_app", "is_loopback", "run_http"]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MCP_PATH = "/mcp"
HEALTH_PATH = "/healthz"
MAX_BODY_BYTES = 1024 * 1024
# uvicorn: at most this many connections at once (503 above it), and an idle keep-alive
# connection is closed after this many seconds.
HTTP_LIMIT_CONCURRENCY = 200
HTTP_LIMIT_CONCURRENCY_ENV = "INGATAN_HTTP_LIMIT_CONCURRENCY"
HTTP_KEEP_ALIVE_SECONDS = 5
# How long a client with a valid token may take to send one request body.
BODY_TIMEOUT_SECONDS = 30.0
MAX_TOKEN_CHARS = 512
# Client addresses whose failed attempts are remembered.
MAX_THROTTLED_ADDRESSES = 10_000

# The SDK's own Host/Origin check (DNS-rebinding protection) is switched off on purpose. By
# default the SDK only allows loopback Host headers when it binds to loopback, and with any
# other bind host it applies whatever allow-list it is given, so a server on 0.0.0.0 behind
# a reverse proxy or Tailscale would answer 421 for its real hostname. Ingatan cannot know
# that hostname. The check protects unauthenticated local services from a web page that
# rebinds DNS; here every request to `/mcp` already needs a bearer token that such a page
# does not have. The SDK still enforces the Content-Type of POST requests.
TRANSPORT_SECURITY = TransportSecuritySettings(enable_dns_rebinding_protection=False)

ASGIScope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ScopeKey = tuple[str, str] | tuple[str, str, bool]


_CURRENT_LEDGER: contextvars.ContextVar[RecallLedger | None] = contextvars.ContextVar(
    "ingatan_http_ledger", default=None
)
# The session tag of the request being served; None when the client named no session: one
# cached server answers every client of a token, so it has no session of its own.
_CURRENT_SESSION: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ingatan_http_session", default=None
)
MAX_HTTP_LEDGERS = 512


def _session_header(scope: ASGIScope) -> str:
    for name, value in scope.get("headers", ()):
        if name in (b"mcp-session-id", b"x-ingatan-session"):
            text = value.decode("latin-1").strip()
            if text:
                return text[:128]
    return ""


def _scope_key(business: str, agent: str, read_only: bool) -> ScopeKey:
    return (business, agent, True) if read_only else (business, agent)


def is_loopback(host: str) -> bool:
    """True for `localhost` and for loopback IP addresses (127.x, ::1, `[::1]`)."""
    return is_loopback_host(host)


async def _respond(
    send: Send,
    status: int,
    body: object,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    *,
    head_only: bool = False,
) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
                *extra_headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": b"" if head_only else payload})


async def _unauthorized(send: Send) -> None:
    # One answer for a missing, malformed and unknown token: the caller learns nothing.
    await _respond(send, 401, {"error": "unauthorized"}, ((b"www-authenticate", b"Bearer"),))


def _bearer_token(scope: ASGIScope) -> str | None:
    """The token from `Authorization: Bearer <token>`, or None if absent or malformed."""
    for name, value in scope.get("headers", ()):
        if name != b"authorization":
            continue
        # Refuse oversized headers before decoding or splitting into lists.
        if len(value) > MAX_TOKEN_CHARS + 16:
            return None
        parts = value.decode("latin-1").split(" ")
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1]
        if not token or len(token) > MAX_TOKEN_CHARS:
            return None
        return token
    return None


@dataclass
class _ScopeServer:
    """The running MCP server of one scope."""

    context: Context
    manager: StreamableHTTPSessionManager
    stop: asyncio.Event
    task: asyncio.Task[None]
    active_requests: int = 0
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    last_used: float = field(default_factory=time.monotonic)
    closing: bool = False

    def __post_init__(self) -> None:
        if self.active_requests == 0:
            self.idle.set()


class HTTPApp:
    """The ASGI application. Use `async with app.lifespan():` when you drive it yourself."""

    # Defence in depth against token guessing: after 30 failed auth attempts per client IP
    # per minute, further requests without a valid token get 429. Tokens are 256-bit, so
    # this is a brake, not the lock. A valid token is never throttled: otherwise anyone who
    # shares the client's IP (a web page posting to 127.0.0.1, every client behind one
    # proxy) could lock that client out.
    MAX_FAILED_AUTH_PER_MINUTE: int = 30
    DRAIN_TIMEOUT_SECONDS: float = 10.0
    EVICT_INTERVAL_SECONDS: float = 30.0
    IDLE_TTL_SECONDS: float = 1800.0
    OPEN_ATTEMPTS: int = 40
    OPEN_DELAY_SECONDS: float = 0.25

    def __init__(self, home: Path, *, read_only: bool = False) -> None:
        self.home = home
        self.read_only = bool(read_only)
        self.tokens = TokenStore(home)
        self._servers: dict[ScopeKey, _ScopeServer] = {}
        self._closing: dict[int, _ScopeServer] = {}
        self._close_tasks: set[asyncio.Task[None]] = set()
        self._scope_locks: dict[ScopeKey, asyncio.Lock] = {}
        self._session_ledgers: OrderedDict[tuple[str, str], RecallLedger] = OrderedDict()
        self._lock: asyncio.Lock | None = None
        self._failed_auth: dict[str, list[float]] = {}
        self._last_config_error: str | None = None
        self._last_seen_sig: tuple[int, int, int] | None = None
        self._last_evict_at = 0.0
        self._sweep_wake: asyncio.Event | None = None
        self._sweep_stopping = False

    # ---- lifecycle ---------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Allow scope servers to start; on exit stop them all and close their contexts."""
        self._lock = asyncio.Lock()
        self._sweep_wake = asyncio.Event()
        self._sweep_stopping = False
        # Fills the vectors of facts saved without one (`defer`, or a model that did not
        # answer), off the event loop.
        backfill.start_worker()
        sweep = asyncio.create_task(self._sweep_loop())
        try:
            yield
        finally:
            self._sweep_stopping = True
            self._sweep_wake.set()
            sweep.cancel()
            await asyncio.gather(sweep, return_exceptions=True)
            close_tasks = list(self._close_tasks)
            self._close_tasks.clear()
            for task in close_tasks:
                task.cancel()
            if close_tasks:
                await asyncio.gather(*close_tasks, return_exceptions=True)
            self._lock = None
            servers = list(
                {id(s): s for s in (*self._servers.values(), *self._closing.values())}.values()
            )
            self._servers.clear()
            self._closing.clear()
            self._scope_locks.clear()
            self._session_ledgers.clear()
            for server in servers:
                server.stop.set()
            await asyncio.gather(*(s.task for s in servers), return_exceptions=True)
            for server in servers:
                await asyncio.to_thread(server.context.close)
            await asyncio.to_thread(backfill.stop_worker, 5.0)
            clear_caches()
            worker_alive = any(
                t.name == backfill.WORKER_NAME and t.is_alive() for t in threading.enumerate()
            )
            if not worker_alive:
                unload_local_models()

    async def _lifespan_protocol(self, receive: Receive, send: Send) -> None:
        await receive()  # lifespan.startup
        stack = contextlib.AsyncExitStack()
        try:
            await stack.enter_async_context(self.lifespan())
        except Exception as exc:
            await send({"type": "lifespan.startup.failed", "message": str(exc)})
            return
        await send({"type": "lifespan.startup.complete"})
        await receive()  # lifespan.shutdown
        await stack.aclose()
        await send({"type": "lifespan.shutdown.complete"})

    def _schedule_close(self, server: _ScopeServer, *, drain: bool = True) -> None:
        """Drain and close `server` in a tracked background task so callers are never stalled."""
        self._closing[id(server)] = server

        async def _runner() -> None:
            try:
                await self._close_server(server, drain=drain)
            except asyncio.CancelledError:
                await self._close_server(server, drain=False)
                raise
            except Exception as exc:
                print(f"ingatan: scope close error: {exc}", file=sys.stderr)

        task = asyncio.create_task(_runner())
        self._close_tasks.add(task)
        task.add_done_callback(self._close_tasks.discard)

    async def _close_server(self, server: _ScopeServer, *, drain: bool = True) -> None:
        self._closing[id(server)] = server
        try:
            if drain:
                # Wait for in-flight requests on this scope server to finish before closing its DBs.
                with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
                    await asyncio.wait_for(server.idle.wait(), timeout=self.DRAIN_TIMEOUT_SECONDS)
                if server.active_requests > 0:
                    # Do not tear down `manager` or close DBs mid-flight while requests are still
                    # active: mark it closing so `_release_server` closes it as soon as it idles
                    # (or `lifespan` exit forces shutdown).
                    server.closing = True
                    return
            server.stop.set()
            await asyncio.gather(server.task, return_exceptions=True)
            # `close` waits for the context lock, which a tool call still running in a worker
            # thread holds (a slow remote embedding, say). Off the event loop, so that wait does
            # not stop every other request of every scope.
            await asyncio.to_thread(server.context.close)
            drop_connection_caches(server.context.business)
            drop_connection_caches(server.context.glob)
            self._closing.pop(id(server), None)
        except BaseException:
            # Ensure `stop` is signalled if cancelled mid-drain; `self._closing` keeps the server
            # tracked so caller cleanup or `lifespan` shutdown still closes it.
            server.stop.set()
            raise

    def _scope_lock(self, key: ScopeKey) -> asyncio.Lock:
        return self._scope_locks.setdefault(key, asyncio.Lock())

    def _matching_server(
        self, key: ScopeKey, scope: Scope, *, acquire: bool
    ) -> _ScopeServer | None:
        found = self._servers.get(key)
        if found is None or found.context.scope != scope:
            return None
        found.last_used = time.monotonic()
        if acquire:
            found.active_requests += 1
            found.idle.clear()
        return found

    async def _get_or_start(self, scope: Scope, *, acquire: bool) -> _ScopeServer:
        key = _scope_key(scope.business, scope.agent, scope.read_only)
        if (found := self._matching_server(key, scope, acquire=acquire)) is not None:
            return found
        lock = self._lock
        if lock is None:
            raise RuntimeError("The HTTP app is not running. Enter `lifespan()` first.")
        stale: _ScopeServer | None = None
        while True:
            scope_lock = self._scope_lock(key)
            async with scope_lock:
                if self._lock is not lock:
                    raise RuntimeError("The HTTP app is not running. Enter `lifespan()` first.")
                if self._scope_locks.get(key) is not scope_lock:
                    continue
                if (found := self._matching_server(key, scope, acquire=acquire)) is not None:
                    return found
                # Start outside `self._lock` so slow DB retries do not stall other businesses
                # or `_evict_stale_scopes`, while `_scope_lock(key)` serializes the same scope.
                new_server = await self._start(scope)
                closed_on_exit = False
                try:
                    async with lock:
                        if self._lock is not lock:
                            closed_on_exit = True
                        else:
                            stale = self._servers.get(key)
                            if acquire:
                                new_server.active_requests += 1
                                new_server.idle.clear()
                            if stale is not None:
                                self._closing[id(stale)] = stale
                            self._servers[key] = new_server
                except BaseException:
                    await self._close_server(new_server, drain=False)
                    raise
                if closed_on_exit:
                    await self._close_server(new_server, drain=False)
                    raise RuntimeError("The HTTP app is not running. Enter `lifespan()` first.")
                break
        if stale is not None:
            # Drain the replaced scope server off the request path so incoming calls never stall.
            self._schedule_close(stale, drain=True)
        return new_server

    async def _server_for(self, scope: Scope) -> _ScopeServer:
        return await self._get_or_start(scope, acquire=False)

    async def _acquire_server(self, scope: Scope) -> _ScopeServer:
        return await self._get_or_start(scope, acquire=True)

    def _release_server(self, server: _ScopeServer) -> None:
        server.last_used = time.monotonic()
        if server.active_requests > 0:
            server.active_requests -= 1
            if server.active_requests == 0:
                server.idle.set()
                if server.closing and id(server) in self._closing and self._lock is not None:
                    server.closing = False
                    self._schedule_close(server, drain=False)

    async def _start(self, scope: Scope) -> _ScopeServer:
        # `check_same_thread=False` + `context.lock` allow tool execution off the event loop.
        # Opening runs the migrations and may wait on a busy file: off the event loop too.
        damaged = False
        try:
            context = await asyncio.to_thread(
                open_context_with_retry,
                scope,
                attempts=self.OPEN_ATTEMPTS,
                delay=self.OPEN_DELAY_SECONDS,
                opener=open_context,
            )
        except (IngatanError, sqlite3.DatabaseError) as exc:
            if not health.is_damage(exc):
                raise
            # Serve all the same, so that the tools can say what is wrong.
            print(f"ingatan: {exc}", file=sys.stderr)
            context, damaged = damaged_context(scope), True
        if not damaged and not scope.read_only and embed_store.is_enabled(scope.embeddings):
            backfill.notify(scope)  # catch up on what an earlier run left queued
        stop = asyncio.Event()
        try:

            def _http_ledger() -> RecallLedger:
                current = _CURRENT_LEDGER.get()
                return current if current is not None else RecallLedger()

            mcp_server = build_server(
                context,
                remote=True,
                ledger_provider=_http_ledger,
                damaged=damaged,
                session_provider=_CURRENT_SESSION.get,
            )
            # Stateless: every request stands alone, which fits per-request token auth and
            # needs no session table. JSON responses: no server-initiated messages exist.
            mcp_server.streamable_http_app(
                stateless_http=True,
                json_response=True,
                max_request_body_size=MAX_BODY_BYTES,
                transport_security=TRANSPORT_SECURITY,
            )
            manager = mcp_server.session_manager
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

            # `manager.run()` holds an anyio task group, which must be entered and left in
            # the same task. So one dedicated task owns it for the life of the server.
            async def run_manager() -> None:
                try:
                    async with manager.run():
                        ready.set_result(None)
                        await stop.wait()
                except Exception as exc:
                    if ready.done():
                        raise
                    ready.set_exception(exc)

            task = asyncio.create_task(run_manager())
            await ready
        except BaseException:
            stop.set()  # a manager task that already started winds down
            context.close()
            raise
        return _ScopeServer(context=context, manager=manager, stop=stop, task=task)

    # ---- requests ----------------------------------------------------------------------

    async def __call__(self, scope: ASGIScope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind == "lifespan":
            await self._lifespan_protocol(receive, send)
        elif kind == "http":
            await self._http(scope, receive, send)
        elif kind == "websocket":
            await send({"type": "websocket.close"})

    def _client_ip(self, scope: ASGIScope) -> str:
        client = scope.get("client")
        if isinstance(client, (list, tuple)) and client:
            return str(client[0])
        if isinstance(client, str):
            return client
        return "unknown"

    def _throttled(self, scope: ASGIScope) -> bool:
        now = time.monotonic()
        ip = self._client_ip(scope)
        attempts = [t for t in self._failed_auth.get(ip, []) if now - t < 60.0]
        if attempts:
            self._failed_auth[ip] = attempts
        else:
            self._failed_auth.pop(ip, None)
        return len(attempts) >= self.MAX_FAILED_AUTH_PER_MINUTE

    def _note_failed_auth(self, scope: ASGIScope) -> None:
        now = time.monotonic()
        ip = self._client_ip(scope)
        with contextlib.suppress(Exception):
            attempts = [t for t in self._failed_auth.pop(ip, []) if now - t < 60.0]
            attempts.append(now)
            self._failed_auth[ip] = attempts
            # The entry just written is last, so the first is the one quiet for longest: drop
            # from there. A scan for expired entries let a sender with many addresses (one
            # IPv6 network has plenty) make every refused request walk all of them.
            while True:
                first = next(iter(self._failed_auth))
                expired = now - self._failed_auth[first][-1] >= 60.0
                if not expired and len(self._failed_auth) <= MAX_THROTTLED_ADDRESSES:
                    break
                del self._failed_auth[first]

    async def _http(self, scope: ASGIScope, receive: Receive, send: Send) -> None:
        path = scope["path"]
        if path == HEALTH_PATH:
            method = scope["method"]
            if method in ("GET", "HEAD"):
                await _respond(send, 200, {"status": "ok"}, head_only=method == "HEAD")
            else:
                await _respond(send, 405, {"error": "method not allowed"}, ((b"allow", b"GET"),))
            return
        if path != MCP_PATH:
            await _respond(send, 404, {"error": "not found"})
            return
        raw = _bearer_token(scope)
        try:
            who = self.tokens.lookup(raw) if raw is not None else None
        except ConfigError as exc:
            # The token is valid; the data folder's config.toml is not. Tell the operator
            # (once per distinct error), and the client only that the service is down.
            self._report_config_error(exc)
            await _respond(send, 503, {"error": "service unavailable"})
            return
        if who is None:
            if self._throttled(scope):
                await _respond(send, 429, {"error": "too many failed attempts"})
                return
            self._note_failed_auth(scope)
            await self._maybe_evict_scopes()
            await _unauthorized(send)
            return
        if self.read_only and not who.read_only:
            from dataclasses import replace as _replace

            who = _replace(who, read_only=True)
        self._last_config_error = None
        if self.tokens.signature != self._last_seen_sig:
            self._last_seen_sig = self.tokens.signature
            if self._sweep_wake is not None:
                self._sweep_wake.set()
        if scope["method"] != "POST":
            # Stateless JSON mode answers POST only. The SDK holds a GET (the optional
            # server-to-client stream) open forever, which would pin the scope server and
            # keep it from ever being evicted; DELETE ends a session that does not exist.
            await _respond(send, 405, {"error": "method not allowed"}, ((b"allow", b"POST"),))
            return
        try:
            server = await self._acquire_server(who)
        except (IngatanError, sqlite3.Error):
            await _respond(send, 503, {"error": "service unavailable"})
            return
        try:
            session_id = _session_header(scope)
            if session_id:
                token_sig = hash_token(raw) if raw is not None else ""
                lkey = (token_sig, session_id)
                ledger = self._session_ledgers.get(lkey)
                if ledger is None:
                    ledger = RecallLedger()
                    self._session_ledgers[lkey] = ledger
                    while len(self._session_ledgers) > MAX_HTTP_LEDGERS:
                        self._session_ledgers.popitem(last=False)
                else:
                    self._session_ledgers.move_to_end(lkey)
            else:
                # Stateless request with no session header gets a fresh empty ledger so
                # distinct clients never share session state.
                ledger = RecallLedger()
            cv_token = _CURRENT_LEDGER.set(ledger)
            session_token = _CURRENT_SESSION.set(
                new_session_tag(session_id) if session_id else None
            )
            response_started = body_done = body_late = False
            body_deadline = time.monotonic() + BODY_TIMEOUT_SECONDS

            async def _tracked_send(message: Message) -> None:
                nonlocal response_started
                if body_late:
                    return  # the SDK's answer to the disconnect below; 408 is sent instead
                if message.get("type") == "http.response.start":
                    response_started = True
                await send(message)

            async def _timed_receive() -> Message:
                """`receive`, but a body that trickles in does not hold a connection for ever."""
                nonlocal body_done, body_late
                if body_done:
                    return await receive()
                left = max(0.0, body_deadline - time.monotonic())
                try:
                    message = await asyncio.wait_for(receive(), left)
                except (asyncio.TimeoutError, TimeoutError):
                    body_done = body_late = True
                    return {"type": "http.disconnect"}
                body_done = message["type"] != "http.request" or not message.get("more_body")
                return message

            try:
                # The SDK refuses bodies above MAX_BODY_BYTES with 413 before parsing them.
                await server.manager.handle_request(scope, _timed_receive, _tracked_send)
                if body_late and not response_started:
                    await _respond(
                        send, 408, {"error": "request timeout"}, ((b"connection", b"close"),)
                    )
            except Exception as exc:
                print(
                    f"ingatan: HTTP request error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                if not response_started:
                    await _respond(send, 500, {"error": "internal server error"})
            finally:
                _CURRENT_SESSION.reset(session_token)
                _CURRENT_LEDGER.reset(cv_token)
        finally:
            self._release_server(server)

    def _report_config_error(self, exc: ConfigError) -> None:
        if exc.message != self._last_config_error:
            self._last_config_error = exc.message
            print(f"ingatan: {exc.message}", file=sys.stderr)

    async def _sweep_loop(self) -> None:
        """Evict stale scope servers every `EVICT_INTERVAL_SECONDS` (and on wake).

        A revoked scope otherwise stays open until an unrelated 401 happens to evict it
        or the process restarts, holding its SQLite handles, WAL locks and memory.
        """
        wake = self._sweep_wake
        # The loop ends on `_sweep_stopping`, not on cancellation alone: on Python 3.10 a
        # `wait_for` whose event is set at the moment the task is cancelled returns (or
        # raises TimeoutError) instead of passing the cancellation on, and the loop would
        # never end, so `lifespan()` would never exit.
        while not self._sweep_stopping:
            if wake is not None:
                with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
                    await asyncio.wait_for(wake.wait(), timeout=self.EVICT_INTERVAL_SECONDS)
                wake.clear()
                if self._sweep_stopping:
                    break
            else:  # pragma: no cover - lifespan always creates the event
                await asyncio.sleep(self.EVICT_INTERVAL_SECONDS)
            try:
                await self._evict_stale_scopes(include_idle=True)
            except Exception as exc:
                print(f"ingatan: scope sweep error: {exc}", file=sys.stderr)

    async def _maybe_evict_scopes(self) -> None:
        """Evict stale scopes, but not on every request: only when `tokens.json`
        changed or `EVICT_INTERVAL_SECONDS` passed since the last check."""
        now = time.monotonic()
        if (
            self.tokens.signature == self._last_seen_sig
            and (now - self._last_evict_at) < self.EVICT_INTERVAL_SECONDS
        ):
            return
        self._last_seen_sig = self.tokens.signature
        self._last_evict_at = now
        await self._evict_stale_scopes(include_idle=True)

    async def _evict_revoked_scopes(self) -> None:
        """Close cached scope servers whose `(business, agent)` no longer has any valid token."""
        await self._evict_stale_scopes(include_idle=False)

    async def _evict_stale_scopes(self, *, include_idle: bool) -> None:
        if not self._servers or self._lock is None:
            return
        evicted: list[_ScopeServer] = []
        evicted_keys: list[ScopeKey] = []
        async with self._lock:
            if not self._servers:
                return
            active_pairs = self.tokens.active_scopes()
            now = time.monotonic()
            # Set first: a sweep that cannot tell the read-only flags must not run again on
            # every request.
            self._last_seen_sig = self.tokens.signature
            self._last_evict_at = now
            try:
                raw_active = self.tokens.active_scope_keys()
            except ConfigError:
                # A broken config.toml hides the server-wide read-only flag, not which tokens
                # are live: still close the scopes whose `(business, agent)` has no token.
                active: set[ScopeKey] | None = None
            else:
                active = {
                    _scope_key(b, a, ro or self.read_only)
                    for b, a, ro in raw_active
                    if (b, a) in active_pairs
                }
            for key in list(self._servers):
                server = self._servers[key]
                revoked = key[:2] not in active_pairs if active is None else key not in active
                if revoked or (
                    include_idle
                    and server.active_requests == 0
                    and (now - server.last_used) >= self.IDLE_TTL_SECONDS
                ):
                    popped = self._servers.pop(key)
                    self._closing[id(popped)] = popped
                    evicted.append(popped)
                    evicted_keys.append(key)
            for key in evicted_keys:
                scope_lock = self._scope_locks.get(key)
                if scope_lock is not None and key not in self._servers and not scope_lock.locked():
                    self._scope_locks.pop(key, None)
        first_exc: Exception | None = None
        try:
            for server in evicted:
                try:
                    await self._close_server(server)
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
        except asyncio.CancelledError:
            for server in evicted:
                if id(server) in self._closing:
                    await self._close_server(server, drain=False)
            raise
        if first_exc is not None:
            raise first_exc


def build_app(home: Path, *, read_only: bool = False) -> HTTPApp:
    """The ASGI app for the data folder `home`. Tokens are read from `home/tokens.json`."""
    return HTTPApp(home, read_only=read_only)


def resolve_limit_concurrency(home: Path | None = None) -> int:
    """Most simultaneous connections: `INGATAN_HTTP_LIMIT_CONCURRENCY`, else `[server]
    http_limit_concurrency` in `<INGATAN_HOME>/config.toml`, else 200. A positive integer."""
    raw: object = (os.environ.get(HTTP_LIMIT_CONCURRENCY_ENV) or "").strip()
    label = HTTP_LIMIT_CONCURRENCY_ENV
    if not raw:
        section = load_home_config(home if home is not None else data_home()).get("server")
        raw = section.get("http_limit_concurrency") if isinstance(section, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        label = "[server] http_limit_concurrency in config.toml"
    if raw is None or raw == "":
        return HTTP_LIMIT_CONCURRENCY
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = int(raw)  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        value = 0
    if value < 1:
        raise ConfigError(f"{label} must be a positive whole number of connections.")
    return value


def connection_guard(limit: int) -> type[asyncio.Protocol]:
    """uvicorn's HTTP protocol, with a cap on connections that are not serving a request.

    uvicorn counts every open connection toward `limit_concurrency` but closes only those
    that go quiet after a response. A client that connects and never sends a whole request
    head keeps its connection for as long as it likes, so `limit` of them, opened without
    any token, made every request answer 503. At most half of the limit may wait at once;
    past that the oldest waiting connection is closed to make room for the new one. A client
    that sends its request when it connects is the newest, so it is served.
    """
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

    base: Any = AutoHTTPProtocol
    most_waiting = max(1, limit // 2)
    connections: dict[Any, asyncio.BaseTransport] = {}  # oldest first

    def waiting(connection: Any) -> bool:
        cycle = getattr(connection, "cycle", None)
        return cycle is None or bool(getattr(cycle, "response_complete", False))

    class GuardedProtocol(base):
        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            idle = [c for c in connections if waiting(c)]
            for connection in idle[: max(0, len(idle) + 1 - most_waiting)]:
                oldest = connections.pop(connection)
                if isinstance(oldest, asyncio.WriteTransport):
                    oldest.abort()
            connections[self] = transport
            super().connection_made(transport)

        def connection_lost(self, exc: Exception | None) -> None:
            connections.pop(self, None)
            super().connection_lost(exc)

    return GuardedProtocol


def run_http(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    forwarded_allow_ips: str | list[str] | None = None,
    *,
    read_only: bool = False,
) -> None:
    """Serve HTTP until interrupted. Refuses to start when no token exists."""
    limit_math_threads()
    home = data_home()
    if TokenStore(home).count() == 0:
        raise ConfigError(
            "No access token exists, so nobody could connect in HTTP mode. "
            "Create one with `ingatan token add --business NAME --agent NAME`."
        )
    if not is_loopback(host):
        print(
            f"ingatan: warning: listening on {host} without encryption. Put a reverse proxy "
            "with TLS or a private network (Tailscale, WireGuard) in front.",
            file=sys.stderr,
        )
    import uvicorn

    env_forwarded = (
        os.environ.get("INGATAN_HTTP_FORWARDED_ALLOW_IPS")
        or os.environ.get("FORWARDED_ALLOW_IPS")
        or ""
    ).strip()
    if isinstance(forwarded_allow_ips, str):
        allow_forwarded: str | list[str] = forwarded_allow_ips.strip()
    elif forwarded_allow_ips is not None:
        allow_forwarded = [ip.strip() for ip in forwarded_allow_ips if ip.strip()]
    else:
        allow_forwarded = env_forwarded
    trust_proxy = bool(allow_forwarded)
    limit = resolve_limit_concurrency(home)
    config = uvicorn.Config(
        build_app(home, read_only=read_only),
        host=host,
        port=port,
        log_level="warning",
        server_header=False,
        proxy_headers=trust_proxy,
        forwarded_allow_ips=allow_forwarded if trust_proxy else None,
        # A bound on open connections and on how long an idle keep-alive one is held, so a
        # client that opens many and sends nothing cannot use up the process.
        limit_concurrency=limit,
        http=connection_guard(limit),
        ws="none",  # MCP over HTTP has no use for WebSockets
        timeout_keep_alive=HTTP_KEEP_ALIVE_SECONDS,
    )
    uvicorn.Server(config).run()
