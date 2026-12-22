"""One-shot sleep consolidation (G8, from eling).

Ephemeral, detached-friendly worker: try_acquire_lease (PID+TTL),
run_once does one bounded cleanup cycle (decay + folding are called
by the caller via facts.consolidate on purpose — this module never
imports facts at write time beyond the lease). No daemon, no model:
a failure here must never stop a session.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from dataclasses import dataclass
from datetime import timedelta

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.db.lock import process_alive
from ingatan.scope import Context

__all__ = ["LEASE_TTL_SECS", "SleepReport", "is_lease_live", "run_once", "try_acquire_lease"]

LEASE_TTL_SECS = 180


@dataclass(frozen=True)
class SleepReport:
    acquired_lease: bool
    decayed: int = 0
    folded: int = 0
    distilled: int = 0


def lease_key(ctx: Context) -> str:
    return f"sleep:{ctx.scope.business}"


def is_lease_live(conn: sqlite3.Connection, key: str, *, now: str | None = None) -> bool:
    stamp = now or timeutil.iso(timeutil.now())
    cur = conn.execute(
        "SELECT owner_pid, expires_at FROM sleep_leases WHERE lease_key = ?", (key,)
    ).fetchone()
    if cur is None:
        return False
    if str(cur["expires_at"]) <= stamp:
        return False
    return process_alive(int(cur["owner_pid"]))


def try_acquire_lease(ctx: Context) -> bool:
    """Take the lease if free or stale. Returns True when this process holds it."""
    now = timeutil.now()
    stamp = timeutil.iso(now)
    expires_at = timeutil.iso(now + timedelta(seconds=LEASE_TTL_SECS))
    pid = os.getpid()
    key = lease_key(ctx)
    with transaction(ctx.business):
        row = ctx.business.execute(
            "SELECT owner_pid, expires_at FROM sleep_leases WHERE lease_key = ?", (key,)
        ).fetchone()
        if (
            row is not None
            and str(row["expires_at"]) > stamp
            and process_alive(int(row["owner_pid"]))
            and int(row["owner_pid"]) != pid
        ):
            return False
        ctx.business.execute(
            "INSERT INTO sleep_leases (lease_key, owner_pid, acquired_at, expires_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(lease_key) DO UPDATE SET "
            "owner_pid = excluded.owner_pid, acquired_at = excluded.acquired_at, "
            "expires_at = excluded.expires_at",
            (key, pid, stamp, expires_at),
        )
    return True


def release_lease(ctx: Context) -> None:
    with transaction(ctx.business):
        ctx.business.execute(
            "DELETE FROM sleep_leases WHERE lease_key = ? AND owner_pid = ?",
            (lease_key(ctx), os.getpid()),
        )


def run_once(ctx: Context) -> SleepReport:
    """One bounded cycle: lease guard, then decay + day-folding via facts.

    Delegates the actual SQL to `facts.consolidate` lazily so this module
    stays import-light; any error is fail-open (returns no-lease).
    """
    if ctx.scope.read_only:
        return SleepReport(acquired_lease=False)
    if not try_acquire_lease(ctx):
        return SleepReport(acquired_lease=False)
    decayed = 0
    folded = 0
    distilled = 0
    try:
        from ingatan.facts.consolidate import apply_decay, distill_tool_failures, fold_day_notes

        date = timeutil.now().strftime("%Y-%m-%d")
        decayed = apply_decay(ctx)
        folded = fold_day_notes(ctx, date)
        distilled = distill_tool_failures(ctx)
    except Exception:
        return SleepReport(acquired_lease=True, decayed=decayed, folded=folded, distilled=distilled)
    finally:
        with contextlib.suppress(Exception):
            release_lease(ctx)
    return SleepReport(acquired_lease=True, decayed=decayed, folded=folded, distilled=distilled)
