"""Turn prompts that no hook came back for into episodes.

A prompt waits in `<home>/pending/` until Stop pairs it with the reply. It stays there when
Stop was killed, the session crashed or the database could not be written. A later
session start or stop picks such a file up here: with the reply when Stop had already stored
it or the transcript still has it, else with the prompt alone.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from ingatan import episodes, timeutil
from ingatan.errors import IngatanError, ValidationError
from ingatan.integrations._hooks import _extract_generic_text  # pyright: ignore[reportPrivateUsage]
from ingatan.redact import redact
from ingatan.redact.tags import strip_blocks
from ingatan.scope import (
    Context,
    EmbeddingConfig,
    Scope,
    open_context,
    validate_agent,
    validate_business,
)

__all__ = [
    "CLAIMED_SUFFIX",
    "NO_REPLY",
    "PENDING_DIR",
    "RESCUED_SUFFIX",
    "clean_message",
    "complete_rescued",
    "last_turn",
    "mtime",
    "rescue",
    "safe_name",
    "write_private",
]

PENDING_DIR = "pending"
CLAIMED_SUFFIX = ".claimed"
# Left where a `.json` prompt file was rescued, so that a Stop that still comes completes that
# episode instead of adding a second one.
RESCUED_SUFFIX = ".rescued"
# The reply of an episode whose reply nobody has.
NO_REPLY = "[reply not captured]"
# A session silent for this long (its pending files and its transcript) is taken as over.
IDLE_SECONDS = 3600
# A claimed file belongs to a running Stop for at most its deadline (10 s at most).
CLAIMED_GRACE_SECONDS = 60
MAX_FILES = 5
_MAX_LOOKED_AT = 100
_TRANSCRIPT_TAIL = 4 * 1024 * 1024
_REDACT_MARGIN = 512
_BUSY_MS = 200


def safe_name(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", session_id)[:128]


def clean_message(text: str) -> str:
    """A prompt or reply as a pending file keeps it: stripped of private blocks, redacted, cut."""
    stripped, _ = strip_blocks(text)
    return redact(stripped[: episodes.TRUNCATE_AT + _REDACT_MARGIN])[: episodes.TRUNCATE_AT]


def write_private(path: Path, body: str) -> None:
    """Replace `path` with `body` atomically, readable by the user only."""
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
        with contextlib.suppress(OSError):
            os.chmod(temp_name, 0o600)
        os.replace(temp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def _read_body(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def _text(body: dict[str, Any], key: str) -> str:
    value = body.get(key)
    return value if isinstance(value, str) else ""


def mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def reply_from_transcript(path: str, prompt: str, prompt_id: str, since: str) -> str:
    """The last reply of the turn that `prompt` opened, or "" when the transcript cannot say.

    The turn is found by `promptId`, else by its text; of several turns with the same words,
    the first one written at or after `since` (when the prompt was stored).
    """
    try:
        with open(path, "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _TRANSCRIPT_TAIL))
            data = handle.read(_TRANSCRIPT_TAIL)
    except OSError:
        return ""
    wanted = prompt.strip()
    found = collecting = False
    reply = ""
    for line in data.split(b"\n"):
        try:
            entry = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("isMeta"):  # pyright: ignore[reportUnknownMemberType]
            continue
        role, text = _extract_generic_text(entry)  # pyright: ignore[reportUnknownArgumentType]
        if role == "assistant" and collecting and text:
            reply = text
        elif role == "user" and text:
            their_id = entry.get("promptId")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            if prompt_id and their_id:
                mine = their_id == prompt_id
            else:
                stamp = str(entry.get("timestamp") or "")  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                recent = not stamp or stamp[:19] >= since[:19]
                mine = recent and not found and clean_message(text).strip() == wanted
            collecting = mine
            found = found or mine
    return reply


def _idle(path: Path, body: dict[str, Any], session: str, now: float) -> bool:
    """Whether nothing of this session has been written for `IDLE_SECONDS`."""
    newest = max((mtime(p) for p in path.parent.glob(f"{session}.*")), default=0.0)
    if transcript := _text(body, "transcript"):
        newest = max(newest, mtime(Path(transcript)))
    return now - newest >= IDLE_SECONDS


def last_turn(ctx: Context, session: str) -> tuple[int, str] | None:
    """`(id, reply)` of the newest turn of this session that still waits for its digest."""
    row = ctx.business.execute(
        "SELECT id, assistant_text FROM episodes WHERE agent = ? AND session = ? "
        f"AND status = 'pending' AND NOT {episodes.receipts_sql(ctx.business)} "
        "ORDER BY id DESC LIMIT 1",
        (ctx.scope.agent, session[: episodes.SESSION_MAX]),
    ).fetchone()
    return None if row is None else (int(row[0]), str(row[1]))


def _owner(scope: Scope, session: str) -> str | None:
    """For a file of an older version, which names no agent: the one agent whose episodes of
    this session are in this business, else None (then it is left alone)."""
    ctx = open_context(scope, borrowed=True)
    try:
        ctx.business.execute(f"PRAGMA busy_timeout = {_BUSY_MS}")
        rows = ctx.business.execute(
            "SELECT DISTINCT agent FROM episodes WHERE session = ? LIMIT 2", (session,)
        ).fetchall()
    finally:
        ctx.close()
    return str(rows[0][0]) if len(rows) == 1 else None


def _save(scope: Scope, agent: str, session: str, body: dict[str, Any]) -> int | None:
    """Record the turn of one pending file, or find the episode that already holds it."""
    prompt = _text(body, "prompt")
    since = _text(body, "ts") or timeutil.iso(timeutil.now())
    reply = _text(body, "reply")
    checkpoint = body.get("checkpoint")
    if not reply and (transcript := _text(body, "transcript")):
        reply = reply_from_transcript(transcript, prompt, _text(body, "prompt_id"), since)
    owner = replace(scope, agent=agent, embeddings=EmbeddingConfig(provider="none"))
    ctx = open_context(owner, borrowed=True)
    try:
        # A locked file fails at once: the prompt stays and a later run tries again.
        ctx.business.execute(f"PRAGMA busy_timeout = {_BUSY_MS}")
        if isinstance(checkpoint, int):  # PreCompact saved it
            episodes.update_reply(ctx, checkpoint, reply)
            return checkpoint
        saved = episodes.find_turn(ctx, session, prompt, since=since)
        if saved is not None:  # Stop saved it and died before removing the file
            if not saved[1].strip() or saved[1] == NO_REPLY:
                episodes.update_reply(ctx, saved[0], reply)
            return saved[0]
        reply = strip_blocks(reply)[0]
        return episodes.record(
            ctx, prompt, reply if reply.strip() else NO_REPLY, session=session, created_at=since
        )
    finally:
        ctx.close()


def complete_rescued(scope: Scope, marker: Path, reply: str) -> None:
    """A Stop arrived after its prompt had been rescued: give that episode the reply."""
    body = _read_body(marker)
    if body is None or not isinstance(body.get("checkpoint"), int):
        return
    owner = replace(
        scope,
        agent=validate_agent(_text(body, "agent")),
        business=validate_business(_text(body, "business") or scope.business),
    )
    ctx = open_context(owner, borrowed=True)
    try:
        episodes.update_reply(ctx, body["checkpoint"], reply)
    finally:
        ctx.close()
    marker.unlink(missing_ok=True)


def rescue(
    scope: Scope,
    *,
    current_session: str,
    fresh_start: bool,
    stop_at: float,
    log: Callable[[BaseException], None],
) -> int:
    """Save up to `MAX_FILES` orphaned prompts of this business; returns how many.

    `fresh_start` says the current session has just started, so what waits under its id was
    left by an earlier run of it. No file is started after `stop_at` (`time.monotonic`).
    A file of another business waits for a session of that business.
    """
    folder = scope.home / PENDING_DIR
    if scope.read_only or not folder.is_dir():
        return 0
    now = time.time()
    current = safe_name(current_session)
    waiting = [*folder.glob("*.json"), *folder.glob(f"*{CLAIMED_SUFFIX}")]
    waiting.sort(key=mtime)
    done = 0
    for path in waiting[:_MAX_LOOKED_AT]:
        if done >= MAX_FILES or time.monotonic() >= stop_at:
            break
        session = path.name.split(".", 1)[0]
        claimed = path.name.endswith(CLAIMED_SUFFIX)
        if claimed:
            if now - mtime(path) < CLAIMED_GRACE_SECONDS:
                continue
        elif session == current and not fresh_start:
            continue
        body = _read_body(path)
        if body is None or not _text(body, "prompt").strip():
            continue
        if not claimed and session != current and not _idle(path, body, session, now):
            continue
        business = _text(body, "business")
        if business and business != scope.business:
            continue
        real_session = _text(body, "session") or session
        try:
            agent = _text(body, "agent") if business else _owner(scope, real_session)
            if not agent:
                continue
            validate_agent(agent)
        except (IngatanError, sqlite3.Error, OSError) as exc:
            log(exc)
            continue
        taken = folder / f"{session}.{uuid.uuid4().hex}{CLAIMED_SUFFIX}"
        try:
            os.utime(path)  # before the rename: another run must see a fresh claim
            os.replace(path, taken)
        except FileNotFoundError:
            continue
        if body.get("read_only"):  # a read-only session saves nothing
            taken.unlink(missing_ok=True)
            continue
        try:
            episode = _save(scope, agent, real_session, body)
        except ValidationError:  # nothing storable in it: it can never be saved
            episode = None
        except (IngatanError, sqlite3.Error, OSError) as exc:
            log(exc)
            break
        if not claimed and episode is not None and "checkpoint" not in body:
            marker = path.with_suffix(RESCUED_SUFFIX)
            owner = {"checkpoint": episode, "agent": agent, "business": scope.business}
            write_private(marker, json.dumps(owner))
        taken.unlink(missing_ok=True)
        done += 1
    return done
