"""`forget`: remove a fact for good, down to the bytes on disk (FR-41 to FR-43, FR-61).

What makes the bytes go away:

- `PRAGMA secure_delete=ON` (set by `db.connect`) zeroes deleted rows and freed pages.
- The FTS5 `secure-delete` option (set in migration 0001) removes deleted terms from the
  index pages instead of leaving tombstones.
- `optimize` rewrites the index segments so no old segment keeps the terms.
- `wal_checkpoint(TRUNCATE)` copies the zeroed pages into the database file and empties the
  write-ahead log, which otherwise still holds the old page images.

No VACUUM is needed: free pages are zeroed on the spot and nothing readable stays in them.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ingatan import audit, timeutil
from ingatan.db import (
    fact_text_key,
    normalize_fact_text,
    scrub,
    sweep_leftovers,
    transaction,
    transaction_group,
)
from ingatan.errors import IngatanError, NotFoundError, ScopeError
from ingatan.facts._util import mark_derived_sources_changed, now_iso
from ingatan.scope import Context, find_fact
from ingatan.search import is_valid_sql
from ingatan.search._fence import DELETE_FENCE, conn_fence_key

__all__ = ["ForgetResult", "forget", "purge_freed_bytes"]


@dataclass(frozen=True)
class ForgetResult:
    """What a forget leaves to tell the caller.

    `same_text_facts`: ids of open facts the caller can see that say the same thing as the
    forgotten one (for example the private original of a promoted copy). The statement
    still exists under those ids; forget removes one fact, not every copy of its words.
    `derived_facts`: ids of visible open facts derived from this one (marked 'check first').
    """

    same_text_facts: tuple[str, ...] = ()
    derived_facts: tuple[str, ...] = ()


def forget(ctx: Context, fact_id: str, *, by_user: bool = False) -> ForgetResult:
    """Delete a fact and every trace of its content.

    Proposals that say the same thing are emptied too (all of them for the user, the
    agent's own for an agent), so the text is not left in a rejected twin. An approved twin
    whose fact is still stored is kept: that fact holds the text and undo needs the payload.

    Returns a `ForgetResult`, so a caller can tell the user when the same statement still
    exists under another id (`same_text_facts`) and the forget did not remove all of it.

    A `business` or `global` fact needs `by_user=True` (the CLI); an agent gets `ScopeError`.
    Facts that pointed at this one through `superseded_by` stay closed (OQ-17).

    A `global` fact can be forgotten here but linked elsewhere: its `edges`/`conflicts`
    references in OTHER businesses' files are deliberately not touched (strict single-
    business isolation — see docs/ARCHITECTURE.md: only fact ids, no content, so no leak).
    """

    found = find_fact(ctx, fact_id)
    if found is None:
        raise NotFoundError(f"No fact {fact_id}.")
    conn, row = found
    if row["tier"] != "agent" and not by_user:
        raise ScopeError(
            f"{fact_id} is a {row['tier']} fact. Only the user can forget it, with the "
            "ingatan CLI. Nothing was changed."
        )

    text = str(row["text"])
    normalized = normalize_fact_text(text)
    # A user's forget clears every agent's same-text proposals; an agent only its own.
    twin_agent = None if by_user else ctx.scope.agent
    dirty: list[sqlite3.Connection] = []
    visible_derived: list[str] = []
    rules_files = (
        list(ctx.scope.home.glob("*.AGENTS.md"))
        if row["tier"] == "global"
        else [ctx.scope.home / f"{ctx.scope.business}.AGENTS.md"]
    )
    rules_files.append(ctx.scope.home / "AGENTS.md")
    # Before the delete, so a process that dies in it leaves no rendered copy behind, and
    # again after it, in case one was rendered in between.
    _remove(rules_files)
    # One unit over both files, business first (the repo's lock order): a lock timeout
    # anywhere rolls everything back. The file that holds the fact commits last, so a
    # process that dies between the two commits leaves a fact that can be forgotten again.
    # The purge below must run after the commit: a checkpoint cannot run in a transaction.
    with transaction_group((ctx.business, ctx.glob), last=conn):
        for other in ctx.connections():
            if other is not conn and _scrub_proposals(other, fact_id, normalized, twin_agent):
                dirty.append(other)
        visible_derived = mark_derived_sources_changed(ctx, fact_id, now_iso()).visible
        ctx.business.execute(
            "DELETE FROM conflicts WHERE fact_a = ? OR fact_b = ?", (fact_id, fact_id)
        )
        ctx.business.execute("DELETE FROM edges WHERE src_id = ? OR dst_id = ?", (fact_id, fact_id))
        _delete_episodes(ctx, row, by_user)
        _delete_episodes_by_text(ctx, row, by_user)
        if len(str(row["text"]).strip()) >= 12:  # the same floor as for quoting episodes
            scrub.drop_waiting_turns(
                ctx.scope.home, str(row["text"]), agent=None if by_user else ctx.scope.agent
            )
        _scrub_proposals(conn, fact_id, normalized, twin_agent)
        audit.scrub(conn, fact_id)
        conn.execute("DELETE FROM fact_dates WHERE fact_seq = ?", (int(row["seq"]),))
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("DELETE FROM fact_entities WHERE fact_seq = ?", (int(row["seq"]),))
        conn.execute("DELETE FROM fact_feedback WHERE fact_id = ?", (fact_id,))
        DELETE_FENCE.mark_deleted(conn_fence_key(conn), fact_id)
        conn.execute("DELETE FROM fact_embeddings WHERE fact_id = ?", (fact_id,))
        conn.execute("DELETE FROM embed_queue WHERE fact_id = ?", (fact_id,))
        conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        audit.write(
            conn,
            agent=ctx.scope.agent,
            op="forget",
            fact_id=fact_id,
            tier=row["tier"],
            owner=row["agent"],
            before=None,
            after=None,
        )
        for target in (ctx.business, conn, *dirty):
            scrub.mark(target)
    remaining = _same_text_facts(ctx, text, fact_id)
    if conn not in dirty:
        dirty.append(conn)
    # The business file was always touched above (conflicts/edges), so purge it too.
    if ctx.business not in dirty:
        dirty.append(ctx.business)
    _remove(rules_files)
    sweep_leftovers(ctx.scope.home)  # copies a killed process left, with the text in them
    # Last: a busy file must not stop the rendered copies above from being removed.
    _purge_all(dirty)
    return ForgetResult(same_text_facts=remaining, derived_facts=tuple(visible_derived))


def _remove(paths: list[Path]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink()


def _same_text_facts(ctx: Context, text: str, fact_id: str) -> tuple[str, ...]:
    """Ids of open facts the caller can see that say the same as `text`, after a forget.

    A promoted copy leaves its private original behind (and the other way round): the
    statement then still exists under another id, which the caller should be told.
    """
    now = timeutil.iso(timeutil.now())
    key = fact_text_key(text)
    found: list[str] = []
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT id FROM facts INDEXED BY facts_text_key "
            f"WHERE text_key = :key AND id != :fact AND {is_valid_sql()} "
            f"AND {ctx.visible_sql(conn)} ORDER BY seq",
            {"key": key, "fact": fact_id, "now": now, **ctx.params},
        ).fetchall()
        found.extend(str(r["id"]) for r in rows)
    return tuple(found)


def _purge_all(targets: list[sqlite3.Connection]) -> None:
    """Purge every file the forget touched, even when one of them stays busy.

    Stopping at the first busy file would leave the others (the business file holds the
    deleted episodes, conflicts and edges) not optimised and not checkpointed. The first
    error is raised once all of them were tried.
    """
    failure: IngatanError | None = None
    deadline = time.monotonic() + scrub.BUDGET_SECONDS  # one wait for all files together
    for target in targets:
        try:
            _purge(target, deadline)
        except IngatanError as exc:
            failure = failure or exc
    if failure is not None:
        raise failure


def _delete_episodes(ctx: Context, row: sqlite3.Row, by_user: bool) -> bool:
    """Delete every episode this fact was digested from (`source.episode` and `source.episodes`).

    An episode id numbers the rows of one business file. It is only looked up in the file
    of the business it came from (`source.episode_business`): a global fact forgotten from
    another business must not delete that business's episode with the same number.
    """
    try:
        source = json.loads(row["source"])
    except (TypeError, ValueError):
        return False
    if not isinstance(source, dict):
        return False
    ep_ids: list[int] = []
    episode = source.get("episode")  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(episode, bool) and isinstance(episode, int):
        ep_ids.append(episode)
    raw_episodes = source.get("episodes")  # pyright: ignore[reportUnknownMemberType]
    if isinstance(raw_episodes, list):
        for item in raw_episodes:  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(item, bool) and isinstance(item, int) and item not in ep_ids:
                ep_ids.append(item)
    if not ep_ids:
        return False
    origin = source.get("episode_business")  # pyright: ignore[reportUnknownMemberType]
    if origin is None:
        # Saved before the business was kept with the id. An agent or business fact lives
        # in this business's file and so did its episode; a global fact can come from any.
        if row["tier"] == "global":
            return False
    elif origin != ctx.scope.business:
        return False
    deleted = 0
    for ep_id in ep_ids:
        if by_user:
            cursor = ctx.business.execute("DELETE FROM episodes WHERE id = ?", (ep_id,))
        else:
            cursor = ctx.business.execute(
                "DELETE FROM episodes WHERE id = ? AND agent = ?", (ep_id, ctx.scope.agent)
            )
        deleted += cursor.rowcount
    return deleted > 0


def _delete_episodes_by_text(ctx: Context, row: sqlite3.Row, by_user: bool) -> bool:
    """Delete episodes that quote this fact's text verbatim.

    A captured turn can quote the same secret/fact without carrying
    `source.episode`. Only an exact substring match on the full fact text is
    used, and only for agent-tier visibility: by_user (CLI) clears all agents,
    an agent only its own turns.
    """
    try:
        text = str(row["text"])
    except Exception:
        return False
    if len(text.strip()) < 12:
        return False
    deleted = False
    with transaction(ctx.business):
        if by_user:
            cur = ctx.business.execute(
                "DELETE FROM episodes "
                "WHERE instr(user_text, ?) > 0 OR instr(assistant_text, ?) > 0",
                (text, text),
            )
        else:
            cur = ctx.business.execute(
                "DELETE FROM episodes "
                "WHERE agent = ? AND "
                "(instr(user_text, ?) > 0 OR instr(assistant_text, ?) > 0)",
                (ctx.scope.agent, text, text),
            )
        deleted = cur.rowcount > 0
    return deleted


def _same_text_proposals(conn: sqlite3.Connection, normalized: str, agent: str | None) -> set[str]:
    """Ids of proposals whose payload text is the same statement as `normalized`.

    "The same" is `normalize_fact_text`, as for dedup. Payloads are JSON, so no index can
    find them: the table is scanned (it is small: decided proposals are emptied over time).
    Their log entries need no scan: a proposal's entries are keyed by the proposal id.
    `agent` limits the match to that agent's own proposals (None: every agent's).

    An approved proposal whose own fact is still stored is left alone: that fact holds the
    text anyway (emptying the proposal gains nothing), and undoing its approval needs the
    payload to put the proposal back to pending.
    """
    sql = (
        "SELECT id, status, fact_id, json_extract(payload, '$.text') AS text "
        "FROM proposals WHERE payload != '{}'"
    )
    params: tuple[str, ...] = ()
    if agent is not None:
        sql += " AND agent = ?"
        params = (agent,)
    found: set[str] = set()
    for p in conn.execute(sql, params).fetchall():
        if not isinstance(p["text"], str) or normalize_fact_text(p["text"]) != normalized:
            continue
        if (
            p["status"] == "approved"
            and p["fact_id"]
            and conn.execute("SELECT 1 FROM facts WHERE id = ?", (p["fact_id"],)).fetchone()
        ):
            continue
        found.add(p["id"])
    return found


def _scrub_proposals(
    conn: sqlite3.Connection, fact_id: str, normalized: str, agent: str | None
) -> bool:
    """Remove the fact's content from proposals and their log entries. True if any changed.

    Besides the proposals linked to the fact by id, this empties those that hold the same
    text without a link (a twin proposed twice, one approved and one rejected): the
    rejected one keeps its payload, and the text would stay in the file.
    """
    rows = conn.execute(
        "SELECT id, status, supersedes, fact_id, "
        "json_extract(payload, '$.origin_fact') AS origin, "
        "json_extract(payload, '$.retire_to') AS retire_to, "
        "json_extract(payload, '$.retract') AS retract "
        "FROM proposals WHERE fact_id = :id OR origin = :id OR retire_to = :id "
        "OR retract = :id OR supersedes = :id",
        {"id": fact_id},
    ).fetchall()
    twins = _same_text_proposals(conn, normalized, agent)
    seen = {p["id"] for p in rows}
    if twins - seen:
        rows += conn.execute(
            "SELECT id, status, supersedes, fact_id, NULL AS origin, NULL AS retire_to, "
            f"NULL AS retract FROM proposals WHERE id IN ({','.join('?' * len(twins - seen))})",
            sorted(twins - seen),
        ).fetchall()
    touched = False
    for p in rows:
        is_retire_for_fact = p["supersedes"] == fact_id and bool(p["retire_to"])
        if (
            p["id"] in twins
            or fact_id in (p["fact_id"], p["origin"], p["retire_to"], p["retract"])
            or is_retire_for_fact
        ):
            # This proposal holds a copy of the text (it created the fact, or it was copied
            # from it, or it says the same), it would retire this or another fact in favour
            # of one that is gone, or it would retract this fact and holds the reason why.
            # Empty the payload, close it if pending and let go of its target.
            conn.execute(
                "UPDATE proposals SET payload = '{}', "
                "supersedes = CASE WHEN supersedes = ? THEN NULL ELSE supersedes END, "
                "status = CASE WHEN status = 'pending' THEN 'rejected' ELSE status END, "
                "decided_at = CASE WHEN status = 'pending' THEN ? ELSE decided_at END "
                "WHERE id = ?",
                (fact_id, now_iso(), p["id"]),
            )
            audit.scrub(conn, p["id"])
            if p["supersedes"]:
                conn.execute(
                    "UPDATE facts SET pending_proposal = NULL "
                    "WHERE id = ? AND pending_proposal = ?",
                    (p["supersedes"], p["id"]),
                )
            touched = True
        elif p["supersedes"] == fact_id:
            # A pending proposal that wanted to replace this fact keeps no dangling link.
            conn.execute("UPDATE proposals SET supersedes = NULL WHERE id = ?", (p["id"],))
            touched = True
    return touched


def _purge(conn: sqlite3.Connection, deadline: float | None = None) -> None:
    purge_freed_bytes(conn, deadline=deadline)


def purge_freed_bytes(
    conn: sqlite3.Connection, what: str = "The fact", *, deadline: float | None = None
) -> None:
    """Make deleted bytes unrecoverable in the database file and the WAL file.

    Called after the transaction that deleted or overwrote the content has committed.
    `what` names the deleted thing in the `ScrubPendingError` raised when the WAL cannot be
    emptied within a few seconds; the scrub is then completed later.
    """
    if deadline is None:
        deadline = time.monotonic() + scrub.BUDGET_SECONDS
    if not scrub.scrub(conn, ("facts_fts", "facts_tri"), deadline=deadline):
        raise scrub.pending_error(what)
