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

import json
import sqlite3
import time

from ingatan import audit
from ingatan.db import transaction
from ingatan.errors import IngatanError, NotFoundError, ScopeError
from ingatan.facts._util import now_iso
from ingatan.scope import Context, find_fact

__all__ = ["forget", "purge_freed_bytes"]

_CHECKPOINT_TRIES = 5


def forget(ctx: Context, fact_id: str, *, by_user: bool = False) -> None:
    """Delete a fact and every trace of its content.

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

    dirty: list[sqlite3.Connection] = []
    # Work in the other file first: if something fails, the fact is still there and a
    # second forget can finish the job. Always track the business file too: its
    # conflicts/edges (and any re-scanned proposals) changed even when the fact
    # itself lived in global.db, so its WAL must be checkpointed as well.
    for other in ctx.connections():
        if other is conn:
            continue
        with transaction(other):
            if _scrub_proposals(other, fact_id):
                dirty.append(other)
    with transaction(ctx.business):
        ctx.business.execute(
            "DELETE FROM conflicts WHERE fact_a = ? OR fact_b = ?", (fact_id, fact_id)
        )
        ctx.business.execute("DELETE FROM edges WHERE src_id = ? OR dst_id = ?", (fact_id, fact_id))
        episodes_gone = _delete_episodes(ctx, row, by_user)
        episodes_gone = _delete_episodes_by_text(ctx, row, by_user) or episodes_gone
    with transaction(conn):
        _scrub_proposals(conn, fact_id)
        audit.scrub(conn, fact_id)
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
    if conn not in dirty:
        dirty.append(conn)
    # The business file was always touched above (conflicts/edges), so purge it too.
    if ctx.business not in dirty:
        dirty.append(ctx.business)
    _purge_all(dirty)


def _purge_all(targets: list[sqlite3.Connection]) -> None:
    """Purge every file the forget touched, even when one of them stays busy.

    Stopping at the first busy file would leave the others (the business file holds the
    deleted episodes, conflicts and edges) not optimised and not checkpointed. The first
    error is raised once all of them were tried.
    """
    failure: IngatanError | None = None
    for target in targets:
        try:
            _purge(target)
        except IngatanError as exc:
            failure = failure or exc
    if failure is not None:
        raise failure


def _delete_episodes(ctx: Context, row: sqlite3.Row, by_user: bool) -> bool:
    """Delete the episode this fact was digested from (its `source.episode`). True if any.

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
    episode = source.get("episode")  # pyright: ignore[reportUnknownMemberType]
    if isinstance(episode, bool) or not isinstance(episode, int):
        return False
    origin = source.get("episode_business")  # pyright: ignore[reportUnknownMemberType]
    if origin is None:
        # Saved before the business was kept with the id. An agent or business fact lives
        # in this business's file and so did its episode; a global fact can come from any.
        if row["tier"] == "global":
            return False
    elif origin != ctx.scope.business:
        return False
    if by_user:
        cursor = ctx.business.execute("DELETE FROM episodes WHERE id = ?", (episode,))
    else:
        cursor = ctx.business.execute(
            "DELETE FROM episodes WHERE id = ? AND agent = ?", (episode, ctx.scope.agent)
        )
    return cursor.rowcount > 0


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


def _scrub_proposals(conn: sqlite3.Connection, fact_id: str) -> bool:
    """Remove the fact's content from proposals and their log entries. True if any changed."""
    rows = conn.execute(
        "SELECT id, status, supersedes, fact_id, "
        "json_extract(payload, '$.origin_fact') AS origin, "
        "json_extract(payload, '$.retire_to') AS retire_to, "
        "json_extract(payload, '$.retract') AS retract "
        "FROM proposals WHERE fact_id = :id OR origin = :id OR retire_to = :id "
        "OR retract = :id OR supersedes = :id",
        {"id": fact_id},
    ).fetchall()
    touched = False
    for p in rows:
        if fact_id in (p["fact_id"], p["origin"], p["retire_to"], p["retract"]):
            # This proposal holds a copy of the text (it created the fact, or it was copied
            # from it), it would retire another fact in favour of this one, which is gone,
            # or it would retract this fact and holds the reason why.
            # Empty the payload, close it if pending and let go of its target.
            conn.execute(
                "UPDATE proposals SET payload = '{}', "
                "status = CASE WHEN status = 'pending' THEN 'rejected' ELSE status END, "
                "decided_at = CASE WHEN status = 'pending' THEN ? ELSE decided_at END "
                "WHERE id = ?",
                (now_iso(), p["id"]),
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
    return touched


def _purge(conn: sqlite3.Connection) -> None:
    purge_freed_bytes(conn)


def purge_freed_bytes(conn: sqlite3.Connection, what: str = "The fact") -> None:
    """Make deleted bytes unrecoverable in the database file and the WAL file.

    Called after the transaction that deleted or overwrote the content has committed.
    `what` names the deleted thing in the error raised when the WAL cannot be emptied.
    """
    for table in ("facts_fts", "facts_tri"):
        conn.execute(f"INSERT INTO {table} ({table}) VALUES ('optimize')")
    for attempt in range(_CHECKPOINT_TRIES):
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if not busy:
            return
        time.sleep(0.2 * (attempt + 1))
    raise IngatanError(
        f"{what} was deleted, but another process kept the database busy, so the old "
        "bytes may still be in its write-ahead log until that process finishes. "
        "Close the other Ingatan processes and run a forget of any other fact, or restart."
    )
