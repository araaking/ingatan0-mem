"""The MCP server: eight tools over stdio, scoped to one business and one agent.

The scope is fixed when the server starts (`.ingatan.toml` or environment variables). No
tool takes a business or an agent name, and nothing but protocol is written to stdout.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import sqlite3
import sys
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ingatan import brief, db, episodes, facts, search
from ingatan.db import health
from ingatan.errors import ConfigError, IngatanError, StoreDamagedError
from ingatan.facts import backfill
from ingatan.mcp import formatters, schemas
from ingatan.mcp.arguments import CheckedServer
from ingatan.mcp.formatters import (
    _history_text,
    _remember_text,
    _render_recall,
    retry_hint,
)
from ingatan.mcp.schemas import (
    BRIEF_DOC,
    CAPTURE_EPISODE_DOC,
    CONFIRM_DOC,
    CONSOLIDATE_DOC,
    CONSOLIDATE_DONE_DOC,
    FORGET_DOC,
    HISTORY_DOC,
    INSTRUCTIONS,
    RATE_DOC,
    RECALL_DOC,
    REFLECT_DOC,
    REMEMBER_DOC,
    RETRACT_DOC,
    SERVER_NAME,
    SUPERSEDE_DOC,
    AsOfArg,
    AssistantTextArg,
    BetweenArg,
    BusinessArg,
    CategoryArg,
    CategoryFilterArg,
    CheckConflictsArg,
    CompactArg,
    ConfirmReasonArg,
    DedupArg,
    DerivedFromArg,
    DetailsArg,
    EntitiesArg,
    EpisodeArg,
    EpisodeSessionArg,
    FactIdArg,
    ForgetFactIdArg,
    HistoryTargetArg,
    IncludeClosedArg,
    IncludeRelatedArg,
    KeywordsArg,
    KindArg,
    LimitArg,
    MaxTokensArg,
    NewFactIdArg,
    NotesArg,
    OldFactIdArg,
    PartOfArg,
    PassIdArg,
    PinnedArg,
    QueryArg,
    RateOutcomeArg,
    RateReasonArg,
    ReflectQueryArg,
    RelatedToArg,
    RetractReasonArg,
    ReviewAfterArg,
    SkipServedArg,
    SlotArg,
    TextArg,
    TierArg,
    UserTextArg,
    ValidUntilArg,
    _param,
    _ToolSpec,
)
from ingatan.redact.tags import neutralize_context_tags
from ingatan.scope import (
    DEFAULT_EPISODE_SHARE,
    DEFAULT_MAX_PINNED,
    GLOBAL_NAME,
    ConsolidateConfig,
    Context,
    EmbeddingConfig,
    EpisodesConfig,
    LlmConfig,
    Scope,
    db_path,
    open_context,
    open_context_with_retry,
    resolve_allowed_businesses,
    resolve_scope,
)
from ingatan.search import (
    RecallLedger,
    brief_fact_ids,
    fact_fingerprint,
    status_of,
    touch_facts,
)
from ingatan.search import embed as embed_store
from ingatan.search.local import limit_math_threads

__all__ = [
    "background_fill",
    "build_multi_server",
    "build_server",
    "damaged_context",
    "run",
]

# Backward-compatible re-exports of moved schema & formatter helpers.
HISTORY_CHANGE_CHARS = formatters.HISTORY_CHANGE_CHARS
HISTORY_MAX_ENTRIES = formatters.HISTORY_MAX_ENTRIES
NOTE_EXCERPT_CHARS = formatters.NOTE_EXCERPT_CHARS
_file_name = formatters._file_name
_flat = formatters._flat
_format_hit_abstract = formatters._format_hit_abstract
_format_hit_compact = formatters._format_hit_compact
_format_hit_full = formatters._format_hit_full
_format_note = formatters._format_note
_format_notes = formatters._format_notes
_format_related = formatters._format_related
_hide_paths = formatters._hide_paths
_note_excerpt = formatters._note_excerpt
_note_location = formatters._note_location
_recall_text = formatters._recall_text
_replaces_note = formatters._replaces_note
_source_text = formatters._source_text
_BUSINESS_FIELD_DESC = schemas._BUSINESS_FIELD_DESC
MAX_DATE_CHARS = schemas.MAX_DATE_CHARS
MAX_EPISODE_ID = schemas.MAX_EPISODE_ID
MAX_ID_CHARS = schemas.MAX_ID_CHARS
MAX_ID_OR_ENTITY_CHARS = schemas.MAX_ID_OR_ENTITY_CHARS
MAX_REASON_CHARS = schemas.MAX_REASON_CHARS

T = TypeVar("T")

_MIN_SCRUB_HOME_CHARS = 4


def _scrub_home(message: str, home: Any) -> str:
    """Replace the data folder in `message` with `<data-home>`, longest spelling first.

    Both `home` as given and its resolved form (a symlink such as `/var` -> `/private/var`
    shows up either way in an error text) are replaced. A home that is the root or only a
    few characters long is left alone: replacing it would garble every path in the message.
    """
    spellings: set[str] = set()
    try:
        spellings.add(str(home))
        spellings.add(str(Path(home).resolve()))
    except (OSError, RuntimeError, TypeError, ValueError):
        pass
    for spelling in sorted(spellings, key=len, reverse=True):
        if len(spelling.rstrip("/\\")) >= _MIN_SCRUB_HOME_CHARS:
            message = message.replace(spelling, "<data-home>")
    return message


def _error(
    exc: BaseException,
    home: Any = None,
    *,
    remote: bool = False,
    damaged_file: str | None = None,
) -> ToolError:
    if isinstance(exc, StoreDamagedError):
        print(f"ingatan: {exc.message}", file=sys.stderr)
        return ToolError(health.agent_message(exc.file, lost=exc.lost))
    if isinstance(exc, IngatanError):
        remote_msg = getattr(exc, "remote_message", None)
        if remote and isinstance(remote_msg, str) and remote_msg:
            print(f"ingatan: {exc.message}", file=sys.stderr)
            return ToolError(remote_msg)
        # Never leak absolute server paths (username/host layout) to a remote client.
        message = exc.message
        if home is None:
            from ingatan.scope import data_home

            try:
                home = data_home()
            except Exception:
                home = None
        if home is not None:
            message = _scrub_home(message, home)
        return ToolError(message)
    if isinstance(exc, sqlite3.Error) and health.is_damage(exc):
        print(f"ingatan: database error: {exc}", file=sys.stderr)
        return ToolError(health.agent_message(damaged_file))
    if isinstance(exc, sqlite3.Error):
        # SQLite's own text names tables and constraints; only the operator needs it.
        print(f"ingatan: database error: {exc}", file=sys.stderr)
        text = str(exc).lower()
        if isinstance(exc, sqlite3.OperationalError) and ("locked" in text or "busy" in text):
            return ToolError("The memory database is busy. Try again in a moment.")
        return ToolError("The memory database could not complete the request.")
    print(f"ingatan: unexpected tool error: {type(exc).__name__}: {exc}", file=sys.stderr)
    return ToolError("An internal error occurred while handling the request.")


def _note_failure(scope: Scope, exc: BaseException) -> str | None:
    """Record which of the two files of `scope` a damage error came from."""
    paths = [db_path(scope.home, name) for name in (scope.business, GLOBAL_NAME)]
    return health.note_failure(paths, exc)


def damaged_context(scope: Scope) -> Context:
    """A stand-in for a store that cannot be opened: `build_server(..., damaged=True)` opens
    the real files into it at the first call that can."""
    return Context(
        scope,
        sqlite3.connect(":memory:", check_same_thread=False),
        sqlite3.connect(":memory:", check_same_thread=False),
    )


def _reopen(ctx: Context) -> None:
    live = _open_with_retry(ctx.scope)  # raises while the store is still damaged
    old = ctx.connections()
    ctx.close()
    ctx.business, ctx.glob = live.business, live.glob
    for conn in old:
        search.drop_connection_caches(conn)


def _follow_store(ctx: Context) -> None:
    """Open the files again when the ones `ctx` holds are no longer the ones at their paths.

    Without this a server whose store was replaced under it (`mv`, a sync tool, a restore by
    hand) would answer from the old copy and report as saved what nobody can read again.
    """
    replaced = [conn for conn in ctx.connections() if db.was_replaced(conn)]
    if not replaced:
        return
    for conn in replaced:
        db.release_replaced(conn)
    _reopen(ctx)
    print(
        "ingatan: a memory file was moved or replaced while the server had it open. The one "
        "that is there now was opened.",
        file=sys.stderr,
    )


async def _run_ctx(
    ctx: Context, gate: asyncio.Lock, fn: Callable[[], T], *, remote: bool = False
) -> T:
    """Execute sync SQLite/embedding work off the event loop, serialized per `Context`."""

    def _call() -> T:
        with ctx.lock:
            return fn()

    try:
        async with gate:
            return await asyncio.to_thread(_call)
    except Exception as exc:
        damaged_file = None
        if health.is_damage(exc):
            damaged_file = await asyncio.to_thread(_note_failure, ctx.scope, exc)
        raise _error(exc, ctx.scope.home, remote=remote, damaged_file=damaged_file) from exc


# ---- shared tool bodies: one implementation per tool, run in either server ----------


def _record_brief_ledger(ctx: Context, brief_text: str, ledger: RecallLedger | None) -> None:
    if ledger is None or not brief_text:
        return
    ids = list(dict.fromkeys(brief_fact_ids(brief_text)))
    if not ids:
        return
    doubted = search.open_conflict_ids(ctx)
    found: dict[str, sqlite3.Row] = {}
    remaining = ids
    for conn in ctx.connections():
        if not remaining:
            break
        rows = conn.execute(
            "SELECT * FROM facts WHERE id IN (SELECT value FROM json_each(:ids)) "
            f"AND {ctx.visible_sql(conn)}",
            {"ids": json.dumps(remaining), **ctx.params},
        ).fetchall()
        for row in rows:
            fid = str(row["id"])
            if fid not in found:
                found[fid] = row
        remaining = [fid for fid in remaining if fid not in found]
    for fid in ids:
        row = found.get(fid)
        if row is None:
            continue
        keys = row.keys()
        hit = search.FactHit(
            id=str(row["id"]),
            text=str(row["text"]),
            tier=str(row["tier"]),
            source={},
            date=str(row["valid_from"])[:10],
            status=status_of(ctx, row, open_conflicts=doubted),
            entities=[],
            keywords=[],
            score=0.0,
            category=str(row["category"]) if "category" in keys and row["category"] else "fact",
            pinned=bool(row["pinned"]) if "pinned" in keys else False,
            sources_changed=bool(
                "sources_changed_at" in keys and row["sources_changed_at"] is not None
            ),
        )
        ledger.record(fid, fact_fingerprint(hit))


def _exec_brief(ctx: Context, *, ledger: RecallLedger | None = None) -> str:
    text = brief.build(ctx)
    if ledger is not None:
        with contextlib.suppress(sqlite3.Error):
            _record_brief_ledger(ctx, text, ledger)
    return text


def _exec_recall(
    ctx: Context,
    query: str,
    limit: int = 5,
    notes: int | None = None,
    compact: bool = False,
    include_closed: bool = False,
    as_of: str | None = None,
    category: str | None = None,
    include_related: bool = True,
    max_tokens: int | None = None,
    skip_served: bool = False,
    between: list[str] | None = None,
    details: bool = True,
    *,
    remote: bool = False,
    ledger: RecallLedger | None = None,
) -> str:
    effective_notes = notes if notes is not None else (0 if (compact or not details) else 2)
    effective_budget = max_tokens if max_tokens is not None else ctx.scope.recall_token_budget
    # When token budgeting or session deduplication may suppress hits, defer touching so
    # `use_count` only increments for facts actually rendered.
    defer_touch = effective_budget is not None or skip_served
    result = search.recall(
        ctx,
        query,
        limit=limit,
        notes_limit=effective_notes,
        include_closed=include_closed,
        touch=(not ctx.scope.read_only) and (not defer_touch),
        as_of=as_of,
        category=category,
        include_related=include_related,
        between=between,
        # Deferred touching must not hide an empty answer from the miss log.
        record_miss=True,
        gap_words=True,
    )
    text, rendered_ids = _render_recall(
        query,
        result,
        include_closed,
        compact=compact,
        details=details,
        remote=remote,
        max_tokens=effective_budget,
        ledger=ledger,
        skip_served=skip_served,
    )
    if ledger is not None and not ctx.scope.read_only and as_of is None:
        top = result.facts[0] if result.facts else None
        found = (top.text, top.keywords) if top is not None and top.status == "valid" else None
        words = ledger.misses.after_search(query, result.unmatched, found)
        if top is not None and words:
            text += "\n\n" + retry_hint(top.id, words)
    if defer_touch and not ctx.scope.read_only and as_of is None and rendered_ids:
        touch_facts(ctx, rendered_ids)
    return text


def _exec_remember(
    ctx: Context,
    text: str,
    keywords: list[str] | None,
    entities: list[str] | None,
    tier: str,
    kind: str | None,
    category: str,
    pinned: bool,
    review_after: str | None,
    episode: int | None,
    check_conflicts: bool,
    related_to: list[str] | None,
    dedup: bool,
    part_of: list[str] | None = None,
    derived_from: list[str] | None = None,
    slot: str | None = None,
    valid_until: str | None = None,
    *,
    session: str | None = None,
    ledger: RecallLedger | None = None,
) -> str:
    result = facts.remember(
        ctx,
        text,
        keywords=keywords,
        entities=entities,
        tier=tier,
        kind=kind,
        category=category,
        pinned=pinned,
        review_after=review_after,
        episode=episode,
        check_conflicts=check_conflicts,
        related_to=related_to,
        dedup=dedup,
        part_of=part_of,
        derived_from=derived_from,
        slot=slot,
        valid_until=valid_until,
        source={"session": session} if session else None,
    )
    reply = _remember_text(result)
    if ledger is not None and result.fact_id:
        words = ledger.misses.offer(text, [*(keywords or []), *(entities or [])])
        if words:
            reply += "\n\n" + retry_hint(result.fact_id, words)
    return reply


def _exec_supersede(ctx: Context, old: str, new: str) -> str:
    return facts.supersede(ctx, old, new).message


def _exec_confirm(ctx: Context, id: str, reason: str) -> str:
    return facts.confirm(ctx, id, reason).message


def _exec_retract(ctx: Context, id: str, reason: str) -> str:
    return facts.retract(ctx, id, reason).message


def _exec_forget(ctx: Context, id: str) -> str:
    result = facts.forget(ctx, id)
    message = f"Forgot {id}. Its text is deleted for good; a log entry without content remains."
    if result.same_text_facts:
        message += (
            f" The same statement is still stored as {', '.join(result.same_text_facts)} "
            "(not removed): forget those too if it must be gone."
        )
    if result.derived_facts:
        message += (
            f" Derived fact(s) marked 'check first' (may still restate it): "
            f"{', '.join(result.derived_facts)}."
        )
    return message


def _exec_rate(
    ctx: Context,
    id: str,
    outcome: str,
    reason: str = "",
    *,
    session: str | None = None,
) -> str:
    return facts.rate(ctx, id, outcome, reason=reason, session=session).message


def _exec_consolidate(ctx: Context) -> str:
    from ingatan.facts.consolidate import start_pass

    return start_pass(ctx).text


def _exec_consolidate_done(ctx: Context, pass_id: int) -> str:
    from ingatan.facts.consolidate import finish_pass

    return finish_pass(ctx, pass_id).message


def _exec_capture_episode(
    ctx: Context,
    user_text: str,
    assistant_text: str,
    session_id: str | None = None,
) -> str:
    captured, episode_id, signal = episodes.capture_turn(
        ctx, user_text=user_text, assistant_text=assistant_text, session=session_id
    )
    if not captured:
        return "Nothing captured (empty turn)."
    suffix = f" (signal: {signal})" if signal else ""
    return f"Captured episode e_{episode_id}{suffix}."


def _exec_history(ctx: Context, id_or_entity: str, *, remote: bool = False) -> str:
    return _history_text(id_or_entity, facts.history(ctx, id_or_entity), remote=remote)


def _exec_reflect(ctx: Context, query: str) -> str:
    from ingatan.reflect import reflect

    return reflect(ctx, query)


# ---- the eight tools, declared once ------------------------------------------------


TOOL_SPECS: tuple[_ToolSpec, ...] = (
    _ToolSpec("brief", BRIEF_DOC, _exec_brief, writes=False, uses_ledger=True, idempotent=True),
    _ToolSpec(
        "recall",
        RECALL_DOC,
        _exec_recall,
        (
            _param("query", QueryArg),
            _param("limit", LimitArg, 5),
            _param("notes", NotesArg, None),
            _param("compact", CompactArg, False),
            _param("include_closed", IncludeClosedArg, False),
            _param("as_of", AsOfArg, None),
            _param("category", CategoryFilterArg, None),
            _param("include_related", IncludeRelatedArg, True),
            _param("max_tokens", MaxTokensArg, None),
            _param("skip_served", SkipServedArg, False),
            _param("between", BetweenArg, None),
            _param("details", DetailsArg, True),
        ),
        remote=True,
        writes=False,
        uses_ledger=True,
        idempotent=True,
    ),
    _ToolSpec(
        "remember",
        REMEMBER_DOC,
        _exec_remember,
        (
            _param("text", TextArg),
            _param("keywords", KeywordsArg, None),
            _param("entities", EntitiesArg, None),
            _param("tier", TierArg, "agent"),
            _param("kind", KindArg, None),
            _param("category", CategoryArg, "fact"),
            _param("pinned", PinnedArg, False),
            _param("review_after", ReviewAfterArg, None),
            _param("episode", EpisodeArg, None),
            _param("check_conflicts", CheckConflictsArg, True),
            _param("related_to", RelatedToArg, None),
            _param("part_of", PartOfArg, None),
            _param("derived_from", DerivedFromArg, None),
            _param("slot", SlotArg, None),
            _param("valid_until", ValidUntilArg, None),
            _param("dedup", DedupArg, True),
        ),
        writes=True,
        uses_session=True,
        uses_ledger=True,
    ),
    _ToolSpec(
        "supersede",
        SUPERSEDE_DOC,
        _exec_supersede,
        (_param("old", OldFactIdArg), _param("new", NewFactIdArg)),
        writes=True,
    ),
    _ToolSpec(
        "confirm",
        CONFIRM_DOC,
        _exec_confirm,
        (_param("id", FactIdArg), _param("reason", ConfirmReasonArg)),
        writes=True,
    ),
    _ToolSpec(
        "retract",
        RETRACT_DOC,
        _exec_retract,
        (_param("id", FactIdArg), _param("reason", RetractReasonArg)),
        writes=True,
    ),
    _ToolSpec(
        "forget",
        FORGET_DOC,
        _exec_forget,
        (_param("id", ForgetFactIdArg),),
        writes=True,
        destructive=True,
    ),
    _ToolSpec(
        "history",
        HISTORY_DOC,
        _exec_history,
        (_param("id_or_entity", HistoryTargetArg),),
        remote=True,
        writes=False,
        idempotent=True,
    ),
)

_RATE_SPEC = _ToolSpec(
    "rate",
    RATE_DOC,
    _exec_rate,
    (
        _param("id", FactIdArg),
        _param("outcome", RateOutcomeArg),
        _param("reason", RateReasonArg, ""),
    ),
    writes=True,
)
_CONSOLIDATE_SPECS: tuple[_ToolSpec, ...] = (
    _ToolSpec("consolidate", CONSOLIDATE_DOC, _exec_consolidate, (), writes=True),
    _ToolSpec(
        "consolidate_done",
        CONSOLIDATE_DONE_DOC,
        _exec_consolidate_done,
        (_param("pass_id", PassIdArg),),
        writes=True,
    ),
)
_CAPTURE_EPISODE_SPEC = _ToolSpec(
    "capture_episode",
    CAPTURE_EPISODE_DOC,
    _exec_capture_episode,
    (
        _param("user_text", UserTextArg),
        _param("assistant_text", AssistantTextArg),
        _param("session_id", EpisodeSessionArg, None),
    ),
    writes=True,
)
_REFLECT_SPEC = _ToolSpec(
    "reflect",
    REFLECT_DOC,
    _exec_reflect,
    (_param("query", ReflectQueryArg),),
    writes=False,
    idempotent=True,
)

# Runs a tool body for the business named by the call (None on the single-business server).
_Invoke = Callable[[str | None, Callable[[Context], str]], Awaitable[str]]


def _register(
    server: CheckedServer,
    spec: _ToolSpec,
    invoke: _Invoke,
    *,
    business: bool,
    remote: bool,
    ledger_provider: Callable[[str | None], RecallLedger] | None = None,
    session_provider: Callable[[], str | None] | None = None,
) -> None:
    """Add `spec` to `server` with a signature the SDK turns into the tool's schema."""
    params = [_param("business", BusinessArg), *spec.params] if business else list(spec.params)
    signature = inspect.Signature(params, return_annotation=str)

    async def tool(**arguments: Any) -> str:
        bound = signature.bind(**arguments)
        bound.apply_defaults()
        values = dict(bound.arguments)
        target = values.pop("business", None) if business else None
        if spec.remote:
            values["remote"] = remote
        if spec.uses_ledger and ledger_provider is not None:
            values["ledger"] = ledger_provider(target)
        if spec.uses_session and session_provider is not None:
            values["session"] = session_provider()
        reply = await invoke(target, lambda ctx: spec.run(ctx, **values))
        return neutralize_context_tags(reply)  # stored text must not imitate the host

    tool.__signature__ = signature  # pyright: ignore[reportFunctionMemberAccess]
    tool.__name__ = f"{spec.name}_tool"
    tool.__qualname__ = tool.__name__
    annotations = ToolAnnotations(
        read_only_hint=not spec.writes,
        destructive_hint=spec.destructive,
        idempotent_hint=spec.idempotent,
        open_world_hint=False,
    )
    server.tool(
        name=spec.name,
        description=spec.description,
        annotations=annotations,
        structured_output=False,
    )(tool)
    server.declare(spec.name, signature.parameters)


def new_session_tag(client_session: str | None = None) -> str:
    """The session recorded for what one MCP connection saves (`db.is_server_session`).

    A new random tag, or, for a client that names its own session (the HTTP session
    header), a tag derived from that name: the header itself is never stored.
    """
    if client_session:
        digest = hashlib.sha256(client_session.encode("utf-8", "replace")).hexdigest()
    else:
        digest = uuid.uuid4().hex
    return f"mcp-{digest[:10]}"


def _collect_tool_specs(
    *,
    feedback_enabled: bool,
    consolidate_enabled: bool,
    mcp_capture: bool,
    llm_provider: str,
    session_tag: str,
) -> list[_ToolSpec]:
    specs: list[_ToolSpec] = list(TOOL_SPECS)
    if feedback_enabled:
        specs.append(
            _ToolSpec(
                _RATE_SPEC.name,
                _RATE_SPEC.description,
                lambda c, id, outcome, reason="": _exec_rate(
                    c, id, outcome, reason, session=session_tag
                ),
                _RATE_SPEC.params,
                writes=True,
            )
        )
    if consolidate_enabled:
        specs.extend(_CONSOLIDATE_SPECS)
    if mcp_capture:
        specs.append(_CAPTURE_EPISODE_SPEC)
    if llm_provider != "none":
        specs.append(_REFLECT_SPEC)
    return specs


def build_server(
    ctx: Context,
    *,
    remote: bool = False,
    ledger_provider: Callable[[], RecallLedger] | None = None,
    damaged: bool = False,
    session_provider: Callable[[], str | None] | None = None,
) -> MCPServer:
    """Build the server for an open context. Eight tools by default, three in read-only mode.

    With `damaged=True`, `ctx` is a `damaged_context`: each call tries to open the store and
    answers with what is wrong until that works, for instance after `ingatan repair`.
    """
    server = CheckedServer(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        fixed={"business": ctx.scope.business, "agent": ctx.scope.agent},
    )
    gate = asyncio.Lock()
    own_ledger = RecallLedger()
    session_tag = new_session_tag()

    def get_session() -> str | None:
        return session_provider() if session_provider is not None else session_tag

    def get_ledger(_target: str | None) -> RecallLedger:
        return ledger_provider() if ledger_provider is not None else own_ledger

    pending = [damaged]

    def call(fn: Callable[[Context], str]) -> str:
        if pending[0]:
            _reopen(ctx)
            pending[0] = False
        else:
            _follow_store(ctx)
        return fn(ctx)

    async def invoke(_business: str | None, fn: Callable[[Context], str]) -> str:
        return await _run_ctx(ctx, gate, lambda: call(fn), remote=remote)

    specs = _collect_tool_specs(
        feedback_enabled=ctx.scope.feedback_enabled,
        consolidate_enabled=ctx.scope.consolidate.enabled,
        mcp_capture=ctx.scope.episodes.mcp_capture,
        llm_provider=ctx.scope.llm.provider,
        session_tag=session_tag,
    )
    for spec in specs:
        if ctx.scope.read_only and spec.writes:
            continue
        _register(
            server,
            spec,
            invoke,
            business=False,
            remote=remote,
            ledger_provider=get_ledger,
            session_provider=get_session,
        )
    return server


def build_multi_server(
    businesses: list[str],
    *,
    agent: str,
    home: Any,
    token_budget: int = 1000,
    require_approval: bool = False,
    embeddings: EmbeddingConfig | None = None,
    episode_share: float = DEFAULT_EPISODE_SHARE,
    read_only: bool = False,
    max_pinned: int = DEFAULT_MAX_PINNED,
    recall_token_budget: int | None = None,
    timezone: str = "",
    feedback_enabled: bool = False,
    consolidate: ConsolidateConfig | None = None,
    episodes: EpisodesConfig | None = None,
    record_misses: bool = False,
    llm: LlmConfig | None = None,
    project_dir: str = "",
) -> tuple[MCPServer, dict[str, Context]]:
    """Build one MCP server serving an allowlist of businesses (no cross-business search)."""
    resolved_embeddings = embeddings if embeddings is not None else EmbeddingConfig()
    resolved_consolidate = consolidate if consolidate is not None else ConsolidateConfig()
    resolved_episodes = episodes if episodes is not None else EpisodesConfig()
    resolved_llm = llm if llm is not None else LlmConfig()
    allowed = tuple(businesses)
    allowed_set = frozenset(allowed)
    opened: dict[str, Context] = {}
    open_locks = {name: threading.Lock() for name in allowed}
    gates = {name: asyncio.Lock() for name in allowed}

    def get_ctx(business: str) -> Context:
        name = (business or "").strip()
        if name not in allowed_set:
            raise ConfigError(
                f"Business {business!r} is not allowed on this server. "
                f"Allowed: {', '.join(allowed)}."
            )
        with open_locks[name]:
            ctx = opened.get(name)
            if ctx is None:
                scope = Scope(
                    business=name,
                    agent=agent,
                    home=home,
                    token_budget=token_budget,
                    require_approval=require_approval,
                    embeddings=resolved_embeddings,
                    episode_share=episode_share,
                    read_only=read_only,
                    max_pinned=max_pinned,
                    recall_token_budget=recall_token_budget,
                    timezone=timezone,
                    feedback_enabled=feedback_enabled,
                    consolidate=resolved_consolidate,
                    episodes=resolved_episodes,
                    record_misses=record_misses,
                    llm=resolved_llm,
                    project_dir=project_dir,
                )
                ctx = opened[name] = _open_with_retry(scope)
                if not read_only and embed_store.is_enabled(scope.embeddings):
                    backfill.notify(scope)
            return ctx

    async def _run_business(business: str, fn: Callable[[Context], T]) -> T:
        def _call() -> T:
            ctx = get_ctx(business)
            with ctx.lock:
                _follow_store(ctx)
                return fn(ctx)

        try:
            gate = gates.get((business or "").strip())
            if gate is None:
                return await asyncio.to_thread(_call)
            async with gate:
                return await asyncio.to_thread(_call)
        except Exception as exc:
            damaged_file = None
            failed = opened.get((business or "").strip())
            if failed is not None and health.is_damage(exc):
                damaged_file = await asyncio.to_thread(_note_failure, failed.scope, exc)
            raise _error(exc, home, damaged_file=damaged_file) from exc

    server = CheckedServer(
        SERVER_NAME,
        instructions=(
            INSTRUCTIONS + f" Pass `business` on every call. Allowed: {', '.join(allowed)}."
        ),
        fixed={"agent": agent},
    )

    async def invoke(business: str | None, fn: Callable[[Context], str]) -> str:
        return await _run_business(business or "", fn)

    ledgers: dict[str, RecallLedger] = {}

    def multi_ledger(target: str | None) -> RecallLedger:
        key = (target or "").strip()
        if key not in allowed_set:
            return RecallLedger()
        return ledgers.setdefault(key, RecallLedger())

    multi_session_tag = new_session_tag()
    specs = _collect_tool_specs(
        feedback_enabled=feedback_enabled,
        consolidate_enabled=resolved_consolidate.enabled,
        mcp_capture=resolved_episodes.mcp_capture,
        llm_provider=resolved_llm.provider,
        session_tag=multi_session_tag,
    )
    for spec in specs:
        if read_only and spec.writes:
            continue
        _register(
            server,
            spec,
            invoke,
            business=True,
            remote=False,
            ledger_provider=multi_ledger,
            session_provider=lambda: multi_session_tag,
        )

    return server, opened


def _backfill_worker_alive() -> bool:
    return any(t.name == backfill.WORKER_NAME and t.is_alive() for t in threading.enumerate())


@contextlib.contextmanager
def background_fill(scopes: Iterable[Scope] = ()) -> Iterator[None]:
    """Run the worker that fills queued vectors for as long as a server serves."""
    backfill.start_worker()
    try:
        for scope in scopes:
            if embed_store.is_enabled(scope.embeddings):
                backfill.notify(scope)
        yield
    finally:
        backfill.stop_worker(timeout=5.0)


def _open_with_retry(scope: Scope, attempts: int = 40, delay: float = 0.25) -> Context:
    """`open_context`, retried while another process is creating the same database files."""
    return open_context_with_retry(scope, attempts=attempts, delay=delay, opener=open_context)


def run(*, read_only: bool = False) -> None:
    """Resolve the scope from the working folder and environment, then serve stdio."""
    limit_math_threads()
    try:
        multi = resolve_allowed_businesses(report_project_choice=False)
    except IngatanError as exc:
        print(f"ingatan: {exc.message}", file=sys.stderr)
        raise SystemExit(1) from exc

    if multi is not None:
        businesses, agent, home, budget, require_approval = multi
        try:
            template = resolve_scope(
                env={
                    **os.environ,
                    "INGATAN_BUSINESS": businesses[0],
                    "INGATAN_AGENT": agent,
                },
                report_project_choice=False,
            )
            effective_read_only = read_only or template.read_only
        except IngatanError as exc:
            print(f"ingatan: {exc.message}", file=sys.stderr)
            raise SystemExit(1) from exc
        server, opened = build_multi_server(
            businesses,
            agent=agent,
            home=home,
            token_budget=budget,
            require_approval=require_approval,
            embeddings=template.embeddings,
            episode_share=template.episode_share,
            read_only=effective_read_only,
            max_pinned=template.max_pinned,
            recall_token_budget=template.recall_token_budget,
            timezone=template.timezone,
            feedback_enabled=template.feedback_enabled,
            consolidate=template.consolidate,
            episodes=template.episodes,
            record_misses=template.record_misses,
            llm=template.llm,
            project_dir=template.project_dir,
        )
        try:
            if effective_read_only:
                server.run("stdio")
            else:
                with background_fill():
                    server.run("stdio")
        except KeyboardInterrupt:
            pass
        finally:
            for ctx in opened.values():
                ctx.close()
            search.clear_caches()
            if not _backfill_worker_alive():
                search.unload_local_models()
        return

    try:
        scope = resolve_scope(report_project_choice=False)
        if read_only and not scope.read_only:
            scope = replace(scope, read_only=True)
        damaged = False
        try:
            ctx = _open_with_retry(scope)
        except (IngatanError, sqlite3.DatabaseError) as exc:
            if not health.is_damage(exc):
                raise
            # Stay up: a server that exits only shows as "failed" in the client, and the
            # user never learns that their memory needs repair.
            print(f"ingatan: {exc}", file=sys.stderr)
            ctx, damaged = damaged_context(scope), True
    except (IngatanError, sqlite3.Error) as exc:
        message = exc.message if isinstance(exc, IngatanError) else f"database error: {exc}"
        print(f"ingatan: {message}", file=sys.stderr)
        raise SystemExit(1) from exc
    try:
        if ctx.scope.read_only:
            build_server(ctx, damaged=damaged).run("stdio")
        else:
            with background_fill([] if damaged else [ctx.scope]):
                build_server(ctx, damaged=damaged).run("stdio")
    except KeyboardInterrupt:
        pass
    finally:
        ctx.close()
        search.clear_caches()
        if not _backfill_worker_alive():
            search.unload_local_models()


if __name__ == "__main__":
    run()
