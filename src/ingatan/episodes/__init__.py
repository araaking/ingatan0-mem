"""Episodes: raw conversation turns kept so an agent can digest them into facts later."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from ingatan import audit, timeutil
from ingatan.db import scrub, transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.redact import is_poisoning, redact
from ingatan.redact.tags import strip_blocks
from ingatan.scope import Context, Scope, data_home, open_context, resolve_scope

__all__ = [
    "CORRECTION_SIGNAL",
    "MAX_OFFER",
    "MAX_OFFERS_PER_EPISODE",
    "MAX_PENDING_EPISODES",
    "MAX_PENDING_RECEIPTS",
    "POISON_SIGNAL",
    "REDACT_MARGIN",
    "RETENTION_DAYS",
    "SESSION_MAX",
    "TRUNCATE_AT",
    "VERIFICATION_KEYWORDS",
    "Episode",
    "capture",
    "capture_receipt",
    "capture_turn",
    "count_failure",
    "detect_signal",
    "find",
    "find_turn",
    "forget",
    "left_out",
    "mark_processed",
    "offer",
    "parse_episode_id",
    "pending",
    "purge",
    "receipts_sql",
    "record",
    "update_reply",
]

TRUNCATE_AT = 2000  # characters per message (OQ-13)
# Redaction reads this much past the cut, so a secret that straddles it is still recognised,
# and never more: a hook can hand over a turn of any size.
REDACT_MARGIN = 512
# A session id is a short name; a longer value is cut like a message.
SESSION_MAX = 200
RETENTION_DAYS = 30
MAX_OFFER = 3
# The most pending episodes one agent keeps. A loop that captures without end (the opt-in
# `capture_episode` tool) must not fill the disk: past this, the oldest pending ones go.
MAX_PENDING_EPISODES = 1000
# Tool receipts have a cap of their own, so a busy shell never pushes conversation turns out.
MAX_PENDING_RECEIPTS = 200
# Pruning goes this far below the cap, so a full store does not prune on every capture.
PRUNE_SLACK = 50
MAX_OFFERS_PER_EPISODE = 3

ERROR_LOG_NAME = "capture-errors.log"
CORRECTION_SIGNAL = "correction"
# G5: a captured turn that matches the poisoning detector is kept as evidence
# but never offered for digest — `offer`/`pending` skip it (see below).
POISON_SIGNAL = "poisoned"
VERIFICATION_KEYWORDS = (
    "test",
    "lint",
    "build",
    "check",
    "pytest",
    "ruff",
    "pyright",
    "mypy",
    "cargo",
    "npm",
    "vitest",
    "jest",
)

# Anchored Indonesian & English user-correction patterns (F9). Favours missing a correction
# over inventing one: phrases like "salah satu", "tidak salah", and "kalau tidak salah"
# cannot match.
_CORRECTION_RE = re.compile(
    r"(?:^|[.!?\n]\s*)"
    r"(?:(?:tidak|enggak|nggak|gak|no|nope|wait|eh|maaf|sorry)[,!]?\s+)?"
    r"("
    r"bukan\s+begitu\b|bukan\s+gitu\b|bukan\s+itu\b|"
    r"itu\s+salah\b|salah\s+itu\b|"
    r"keliru\b|ralat\b|"
    r"maksud\s+saya\b|maksudku\b|"
    r"yang\s+benar\b|yang\s+bener\b|"
    r"that(?:'s|’s|\s+is)\s+wrong\b|you(?:'re|’re|\s+are)\s+wrong\b|"
    r"no,\s+i\s+meant\b|i\s+meant\b|"
    r"actually(?:,\s*|\s+)it(?:'s|’s|\s+is)\b|"
    r"correction\s*:"
    r")",
    re.IGNORECASE,
)
_FALSE_CORRECTION_RE = re.compile(
    r"\b(?:tidak\s+keliru|bukan\s+keliru|tak\s+keliru|kalau\s+tidak\s+salah|jika\s+tidak\s+salah)\b",
    re.IGNORECASE,
)


def detect_signal(user_text: str) -> str | None:
    """`'poisoned'` for injection turns, else `'correction'`, else None."""
    if is_poisoning(user_text or "") is not None:
        return POISON_SIGNAL
    text = (user_text or "").strip()
    if not text:
        return None
    if _FALSE_CORRECTION_RE.search(text):
        return None
    if _CORRECTION_RE.search(text):
        return CORRECTION_SIGNAL
    return None


@dataclass(frozen=True)
class Episode:
    id: int
    agent: str
    session: str | None
    user_text: str
    assistant_text: str
    created_at: str
    status: str
    offered: int
    processed_at: str | None
    signal: str | None = None
    actor_role: str = "user"
    verified: bool = False
    receipt: str | None = None


def _episode(row: sqlite3.Row) -> Episode:
    keys = row.keys()
    return Episode(
        id=row["id"],
        agent=row["agent"],
        session=row["session"],
        user_text=row["user_text"],
        assistant_text=row["assistant_text"],
        created_at=row["created_at"],
        status=row["status"],
        offered=row["offered"],
        processed_at=row["processed_at"],
        signal=row["signal"] if "signal" in keys else None,
        actor_role=str(row["actor_role"]) if "actor_role" in keys and row["actor_role"] else "user",
        verified=bool(row["verified"]) if "verified" in keys else False,
        receipt=str(row["receipt"]) if "receipt" in keys and row["receipt"] else None,
    )


_CONTROLS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_LINE_BREAKS = re.compile("\r\n?")


def _strip_controls(text: str) -> str:
    """`text` without control or bidi override chars; CRLF/CR become LF. Letters come out
    composed (NFC), as in facts: `forget` looks for turns that quote a fact word for word."""
    return unicodedata.normalize("NFC", _CONTROLS.sub("", _LINE_BREAKS.sub("\n", text)))


def _clean(text: str, limit: int = TRUNCATE_AT) -> str:
    # Strip private/injected blocks and control chars first, then redact before cutting:
    # a cut or control char in the middle of a key would hide it from the patterns.
    stripped, _ = strip_blocks(text)
    cleaned = _strip_controls(stripped)
    return redact(cleaned[: limit + REDACT_MARGIN])[:limit]


def record(
    ctx: Context,
    user_text: str,
    assistant_text: str,
    *,
    session: str | None = None,
    created_at: str | None = None,
) -> int:
    """Store one turn for the calling agent and return its id. Raises on any failure.

    `created_at` is for a turn saved later than it happened.

    The agent keeps at most `MAX_PENDING_EPISODES` pending turns: when this one goes over
    it, the oldest pending turns are deleted (a normal delete, with `secure_delete` on, and
    the write-ahead log is checkpointed like `purge` does).
    """
    stripped_user, user_had_blocks = strip_blocks(user_text)
    stripped_assistant, _ = strip_blocks(assistant_text)
    clean_user = _strip_controls(stripped_user)
    clean_assistant = _strip_controls(stripped_assistant)
    if user_had_blocks and not clean_user.strip():
        raise ValidationError("The user message is empty after removing private or context blocks.")
    if not clean_user.strip() and not clean_assistant.strip():
        raise ValidationError("Both messages are empty; there is nothing to record.")
    signal = detect_signal(clean_user)
    with transaction(ctx.business):
        cursor = ctx.business.execute(
            "INSERT INTO episodes "
            "(agent, session, user_text, assistant_text, created_at, status, signal) "
            "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
            (
                ctx.scope.agent,
                None if session is None else _clean(session, SESSION_MAX),
                redact(clean_user[: TRUNCATE_AT + REDACT_MARGIN])[:TRUNCATE_AT],
                redact(clean_assistant[: TRUNCATE_AT + REDACT_MARGIN])[:TRUNCATE_AT],
                created_at or timeutil.iso(timeutil.now()),
                signal,
            ),
        )
        pruned = _prune_pending(ctx)
    if pruned:
        _checkpoint_once(ctx)
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def find_turn(ctx: Context, session: str, user_text: str, *, since: str) -> tuple[int, str] | None:
    """`(id, reply)` of the calling agent's episode of this prompt in this session, captured
    at or after `since`, or None. Both texts are compared as `record` stores them."""
    row = ctx.business.execute(
        "SELECT id, assistant_text FROM episodes WHERE agent = ? AND session = ? "
        "AND user_text = ? AND created_at >= ? ORDER BY id LIMIT 1",
        (ctx.scope.agent, _clean(session, SESSION_MAX), _clean(user_text), since),
    ).fetchone()
    return None if row is None else (int(row["id"]), str(row["assistant_text"]))


def receipts_sql(conn: sqlite3.Connection) -> str:
    """The SQL test for a tool receipt; false for a database still without `actor_role` (a
    borrowed one that a hook did not migrate)."""
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(episodes)")}
    return "actor_role IN ('tool', 'tool_error')" if "actor_role" in columns else "0"


def _prune_pending(ctx: Context) -> int:
    """Delete the calling agent's oldest pending episodes beyond the cap. In a transaction.

    Conversation turns and tool receipts are counted and pruned apart.
    """
    pruned = 0
    receipts = receipts_sql(ctx.business)
    for where, cap in (
        (f"NOT {receipts}", MAX_PENDING_EPISODES),
        (receipts, MAX_PENDING_RECEIPTS),
    ):
        mine = f"FROM episodes WHERE agent = ? AND status = 'pending' AND {where}"
        count = int(
            ctx.business.execute(f"SELECT count(*) {mine}", (ctx.scope.agent,)).fetchone()[0]
        )
        if count <= cap:
            continue
        pruned += ctx.business.execute(
            f"DELETE FROM episodes WHERE id IN (SELECT id {mine} ORDER BY id ASC LIMIT ?)",
            (ctx.scope.agent, count - max(cap - PRUNE_SLACK, 1)),
        ).rowcount
    return pruned


def update_reply(ctx: Context, episode_id: int, assistant_text: str) -> None:
    """Replace the reply of one of the calling agent's pending episodes (a turn saved before
    compaction, then finished). An episode that is gone, forgotten included, stays gone."""
    clean = _clean(assistant_text)
    if not clean.strip():
        return
    with transaction(ctx.business):
        ctx.business.execute(
            "UPDATE episodes SET assistant_text = ?, signal = COALESCE(?, signal) "
            "WHERE id = ? AND agent = ? AND status = 'pending'",
            (
                clean,
                POISON_SIGNAL if is_poisoning(clean) is not None else None,
                episode_id,
                ctx.scope.agent,
            ),
        )


def capture_turn(
    ctx: Context,
    *,
    user_text: str,
    assistant_text: str,
    session: str | None = None,
) -> tuple[bool, int | None, str | None]:
    """Strip private/context blocks and record one turn into `episodes` for an open context.

    Returns `(captured, episode_id, signal)`. Empty turns after stripping `<private>` or
    `<ingatan-context>` blocks are silently skipped and return `(False, None, None)`.
    """
    stripped_user, user_had_blocks = strip_blocks(user_text)
    stripped_assistant, _ = strip_blocks(assistant_text)
    if user_had_blocks and not stripped_user.strip():
        return False, None, None
    if not stripped_user.strip() and not stripped_assistant.strip():
        return False, None, None
    signal = detect_signal(stripped_user)
    episode_id = record(ctx, stripped_user, stripped_assistant, session=session)
    return True, episode_id, signal


def capture_receipt(
    ctx: Context,
    *,
    command: str,
    exit_code: int,
    error: str = "",
    session: str | None = None,
) -> int | None:
    """Store one verified tool receipt as an episode (G4). Never raises.

    Only verification commands (`test|lint|build|check`) or failures
    (`exit_code != 0`) are stored; anything else returns None. The stored
    text is `command` + the first 160 chars of `error` (redacted, private
    blocks and control characters stripped); stdout/stderr beyond that is
    never kept.
    """
    if getattr(ctx.scope, "read_only", False):
        return None
    try:
        raw_cmd, _ = strip_blocks(command or "")
        cmd_clean = _strip_controls(raw_cmd).strip()
        if not cmd_clean:
            return None
        lowered = cmd_clean.casefold()
        if not any(k in lowered for k in VERIFICATION_KEYWORDS) and exit_code == 0:
            return None
        raw_err, _ = strip_blocks(error or "")
        err_clean = _strip_controls(raw_err).strip()
        signal = (
            POISON_SIGNAL
            if (is_poisoning(cmd_clean) is not None or is_poisoning(err_clean) is not None)
            else None
        )
        cmd = redact(cmd_clean[: 500 + REDACT_MARGIN])[:500]
        err = redact(err_clean[: 160 + REDACT_MARGIN])[:160]
        receipt = json.dumps({"command": cmd, "exit_code": exit_code, "error": err})
        role = "tool" if exit_code == 0 else "tool_error"
        user_text = f"{cmd} (exit {exit_code})"
        assistant_text = err[:TRUNCATE_AT] if err else f"exit {exit_code}"
        with transaction(ctx.business):
            cursor = ctx.business.execute(
                "INSERT INTO episodes "
                "(agent, session, user_text, assistant_text, created_at, status, signal, "
                "actor_role, verified, receipt) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, 1, ?)",
                (
                    ctx.scope.agent,
                    None if session is None else _clean(session, SESSION_MAX),
                    redact(user_text[: TRUNCATE_AT + REDACT_MARGIN])[:TRUNCATE_AT],
                    redact(assistant_text[: TRUNCATE_AT + REDACT_MARGIN])[:TRUNCATE_AT],
                    timeutil.iso(timeutil.now()),
                    signal,
                    role,
                    receipt,
                ),
            )
            pruned = _prune_pending(ctx)
        if pruned:
            _checkpoint_once(ctx)
        assert cursor.lastrowid is not None
        return cursor.lastrowid
    except Exception as exc:
        _log_failure(ctx.scope.home, exc)
        return None


def _log_failure(home: Path | None, exc: BaseException) -> None:
    try:
        folder = home if home is not None else data_home()
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            folder.chmod(0o700)
        message = redact(f"{type(exc).__name__}: {exc}").replace("\r", " ").replace("\n", " ")
        line = f"{timeutil.iso(timeutil.now())}\t{message}\n"
        with (folder / ERROR_LOG_NAME).open("a", encoding="utf-8") as handle:
            handle.write(line)
        with contextlib.suppress(OSError):
            (folder / ERROR_LOG_NAME).chmod(0o600)
    except Exception:  # the caller must never see a capture failure
        pass


def capture(
    scope_or_none: Scope | None,
    user_text: str,
    assistant_text: str,
    *,
    session: str | None = None,
    borrowed: bool = False,
) -> bool:
    """Record a turn without ever raising. Returns False (and logs) on any failure."""
    stripped_user, user_had_blocks = strip_blocks(user_text)
    stripped_assistant, _ = strip_blocks(assistant_text)
    # A turn whose user text is empty after stripping private/context blocks is silently skipped
    # without touching the database or logging an error.
    if user_had_blocks and not stripped_user.strip():
        return False
    home: Path | None = None
    try:
        scope = (
            scope_or_none
            if scope_or_none is not None
            else resolve_scope(report_project_choice=False)
        )
        home = scope.home
        if getattr(scope, "read_only", False):
            return False
        ctx = open_context(scope, borrowed=borrowed)
        try:
            record(ctx, stripped_user, stripped_assistant, session=session)
        finally:
            ctx.close()
        return True
    except Exception as exc:  # NFR-14: a hook failure must not reach the agent
        _log_failure(home, exc)
        return False


def offer(ctx: Context, limit: int = MAX_OFFER) -> list[Episode]:
    """The calling agent's oldest pending episodes, each with its `offered` count raised.

    An episode offered `MAX_OFFERS_PER_EPISODE` times is marked processed in the same
    call (it is returned this last time): the agent judged it not worth a fact.
    """
    now = timeutil.iso(timeutil.now())
    with transaction(ctx.business):
        rows = ctx.business.execute(
            "SELECT * FROM episodes WHERE agent = ? AND status = 'pending' "
            f"AND NOT {receipts_sql(ctx.business)} AND (signal IS NULL OR signal != 'poisoned') "
            "ORDER BY CASE WHEN signal = 'correction' THEN 0 ELSE 1 END, id ASC LIMIT ?",
            (ctx.scope.agent, max(limit, 0)),
        ).fetchall()
        offered: list[Episode] = []
        for row in rows:
            count = row["offered"] + 1
            done = count >= MAX_OFFERS_PER_EPISODE
            ctx.business.execute(
                "UPDATE episodes SET offered = ?, status = ?, processed_at = ? WHERE id = ?",
                (count, "processed" if done else "pending", now if done else None, row["id"]),
            )
            offered.append(
                _episode(
                    ctx.business.execute(
                        "SELECT * FROM episodes WHERE id = ?", (row["id"],)
                    ).fetchone()
                )
            )
    return offered


def pending(ctx: Context, limit: int, *, max_failures: int | None = None) -> list[Episode]:
    """The calling agent's oldest pending episodes, read without counting as an offer.

    `offer` is for showing an episode to an agent, and retires it after a few showings. A
    program that reads episodes (the optional fact extraction) uses this instead and marks
    each one processed itself. With `max_failures`, an episode that program failed on that
    often (`count_failure`) is left out, so it cannot keep newer ones from being read.
    """
    rows = ctx.business.execute(
        "SELECT * FROM episodes WHERE agent = :agent AND status = 'pending' "
        f"AND NOT {receipts_sql(ctx.business)} AND (signal IS NULL OR signal != 'poisoned') "
        "AND (:max IS NULL OR extract_failures < :max) "
        "ORDER BY CASE WHEN signal = 'correction' THEN 0 ELSE 1 END, id ASC LIMIT :limit",
        {"agent": ctx.scope.agent, "max": max_failures, "limit": max(limit, 0)},
    ).fetchall()
    return [_episode(row) for row in rows]


def count_failure(ctx: Context, episode_id: int) -> None:
    """Note that a program could not read one of the calling agent's episodes."""
    with transaction(ctx.business):
        ctx.business.execute(
            "UPDATE episodes SET extract_failures = extract_failures + 1 "
            "WHERE id = ? AND agent = ?",
            (episode_id, ctx.scope.agent),
        )


def left_out(ctx: Context, max_failures: int) -> int:
    """How many of the calling agent's pending episodes `pending` leaves out at that limit."""
    row = ctx.business.execute(
        "SELECT count(*) FROM episodes WHERE agent = ? AND status = 'pending' "
        "AND extract_failures >= ?",
        (ctx.scope.agent, max_failures),
    ).fetchone()
    return int(row[0])


def mark_processed(ctx: Context, episode_id: int) -> None:
    """Mark one of the calling agent's episodes processed. Idempotent."""
    with transaction(ctx.business):
        row = ctx.business.execute(
            "SELECT status FROM episodes WHERE id = ? AND agent = ?",
            (episode_id, ctx.scope.agent),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"No episode {episode_id}.")
        if row["status"] != "processed":
            ctx.business.execute(
                "UPDATE episodes SET status = 'processed', processed_at = ? WHERE id = ?",
                (timeutil.iso(timeutil.now()), episode_id),
            )


def purge(ctx: Context) -> int:
    """Delete the calling agent's episodes past `RETENTION_DAYS`.

    A processed episode goes `RETENTION_DAYS` after it was processed. One that is still
    pending goes `RETENTION_DAYS` after it was captured: a turn nobody digested in that time
    is not kept for ever, whether or not it was ever shown.
    """
    cutoff = timeutil.iso(timeutil.now() - timedelta(days=RETENTION_DAYS))
    with transaction(ctx.business):
        cursor = ctx.business.execute(
            "DELETE FROM episodes WHERE agent = :agent AND ("
            "(status = 'processed' AND processed_at < :cutoff) "
            "OR (status = 'pending' AND created_at < :cutoff))",
            {"agent": ctx.scope.agent, "cutoff": cutoff},
        )
    if cursor.rowcount > 0:
        _checkpoint_once(ctx)
    return cursor.rowcount


def _checkpoint_once(ctx: Context) -> None:
    """Move the deleted turns' page images out of the write-ahead log, if the file is free.

    `secure_delete` already zeroes the rows in the database file, but the WAL keeps the old
    page images until a checkpoint. Retention is not `forget` (that one retries and reports a
    busy file), and it runs on the brief's path: one try, and a busy file is left for the
    next checkpoint.
    """
    conn = ctx.business
    # The connection waits for a busy file (`busy_timeout`); "one try" means not at all.
    with contextlib.suppress(sqlite3.Error):
        previous = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        conn.execute("PRAGMA busy_timeout = 0")
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            conn.execute(f"PRAGMA busy_timeout = {previous}")


# ---- forgetting one episode (the user, through the CLI) ------------------------------------

_EPISODE_ID = re.compile(r"e_([1-9][0-9]{0,18})")


def parse_episode_id(value: str) -> int | None:
    """The number in an episode id such as `e_17`, or None when `value` is not one."""
    match = _EPISODE_ID.fullmatch(value.strip())
    return int(match.group(1)) if match else None


def find(ctx: Context, episode_id: int) -> Episode | None:
    """One episode of this business, whichever agent captured it (for the user)."""
    row = ctx.business.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
    return None if row is None else _episode(row)


# The shortest fact text whose quotation marks a turn for deletion, as in `facts.forget`.
QUOTE_MIN_CHARS = 12


def forget_quoting(ctx: Context, text: str) -> list[int]:
    """Delete every captured turn of this business that quotes `text` word for word.

    What `facts.forget` does in the business it runs for, here for the user only (the CLI's
    `--also-episode-in`): a forgotten global fact may also be quoted by turns of the business
    it came from. The same rule: the whole text as an exact substring, at least
    `QUOTE_MIN_CHARS` long. Each turn deleted gets a content-free `forget` entry, and the
    freed bytes are purged. Returns the ids deleted.
    """
    from ingatan.facts.forget import purge_freed_bytes

    if len(text.strip()) < QUOTE_MIN_CHARS:
        return []
    quotes, params = scrub.quotes_sql(text)
    with transaction(ctx.business):
        rows = ctx.business.execute(
            f"SELECT id, agent FROM episodes WHERE {quotes} ORDER BY id", params
        ).fetchall()
        for row in rows:
            ctx.business.execute("DELETE FROM episodes WHERE id = ?", (row["id"],))
            audit.write(
                ctx.business,
                agent=ctx.scope.agent,
                op="forget",
                fact_id=f"e_{row['id']}",
                tier="business",
                owner=str(row["agent"]),
                before=None,
                after=None,
            )
        if rows:
            scrub.mark(ctx.business)
    if rows:
        purge_freed_bytes(ctx.business, "The episodes")
    return [int(row["id"]) for row in rows]


def forget(ctx: Context, episode_id: int) -> Episode | None:
    """Delete one captured turn of this business for good, whichever agent captured it.

    For the user only (the CLI): an agent's own turns are retired by `offer` and `purge`.
    The row is deleted with `secure_delete` on, one content-free `forget` entry is written
    (an episode's text is never copied into the log or a search index), and the write-ahead
    log is checkpointed so no page image of the text stays on disk. Returns the episode that
    was deleted, or None when there was none with that id.
    """
    # Imported here, not at the top: the capture hook imports this module on every turn and
    # has no use for `facts` (which sits below this module, so the import is allowed).
    from ingatan.facts.forget import purge_freed_bytes

    episode = find(ctx, episode_id)
    if episode is None:
        return None
    with transaction(ctx.business):
        ctx.business.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))
        audit.write(
            ctx.business,
            agent=ctx.scope.agent,
            op="forget",
            fact_id=f"e_{episode_id}",
            tier="business",
            owner=episode.agent,
            before=None,
            after=None,
        )
        scrub.mark(ctx.business)
    purge_freed_bytes(ctx.business, "The episode")
    return episode
