"""Deterministic, read-only time-decayed lessons report over live SQLite state.

Ported from `graphify/graphify/reflect.py`: aggregates live visible evidence,
helpful/misleading feedback, open conflicts, recurring `recall_misses`, and
retracted tombstones into a byte-stable Markdown report with five sections:

  - **Preferred sources** — corroborated `helpful` ratings or `user_confirmed` /
    `tool_verified` facts with no negative signals or open conflicts.
  - **Tentative** — positive-only facts below `min_corroboration`.
  - **Contested** — open conflicts, mixed positive/negative feedback, or
    negative-only rated facts; recency-decayed score decides the verdict.
  - **Known dead ends** — top recurring `recall_misses` queries.
  - **Corrections** — retracted facts (visible to caller) with their reason.

Strictly read-only and byte-level `forget` compatible: no DB writes and no
on-disk cache/sidecar. Every query over facts, feedback, conflicts, and
retractions respects `ctx.connections()` and `ctx.visible_sql(conn)`.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from ingatan import timeutil
from ingatan.errors import ValidationError
from ingatan.scope import Context
from ingatan.search import is_valid_sql

__all__ = [
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_MAX_DEAD_ENDS",
    "DEFAULT_MIN_CORROBORATION",
    "ContestedLesson",
    "CorrectionLesson",
    "DeadEndLesson",
    "LessonsReport",
    "SourceLesson",
    "Verdict",
    "build_lessons",
    "render_lessons_markdown",
]

DEFAULT_HALF_LIFE_DAYS = 30.0
DEFAULT_MIN_CORROBORATION = 2
DEFAULT_MAX_DEAD_ENDS = 10

_SCORE_NDIGITS = 9
_TRUSTED_EVIDENCE = frozenset({"user_confirmed", "tool_verified"})

Verdict = Literal["useful", "dead end", "even"]


@dataclass(frozen=True)
class SourceLesson:
    """A positive-only fact lesson (preferred or tentative)."""

    fact_id: str
    text: str
    evidence: str
    pos: int
    score: float
    last: str


@dataclass(frozen=True)
class ContestedLesson:
    """A fact with open conflicts, mixed feedback, or misleading ratings."""

    fact_id: str
    text: str
    pos: int
    neg: int
    score: float
    verdict: Verdict
    last: str
    conflict_with: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeadEndLesson:
    """A recurring query recorded in `recall_misses`."""

    key: str
    words: str
    count: int
    first_at: str
    last_at: str


@dataclass(frozen=True)
class CorrectionLesson:
    """A retracted fact visible to the caller."""

    fact_id: str
    text: str
    reason: str
    retracted_at: str


@dataclass(frozen=True)
class LessonsReport:
    """Deterministic reflection snapshot anchored at `reference`."""

    reference: str
    half_life_days: float
    min_corroboration: int
    preferred: tuple[SourceLesson, ...]
    tentative: tuple[SourceLesson, ...]
    contested: tuple[ContestedLesson, ...]
    dead_ends: tuple[DeadEndLesson, ...]
    corrections: tuple[CorrectionLesson, ...]
    counts: dict[str, int]


def _flatten(text: str) -> str:
    return " ".join(text.split())


def _decay(ts: str, reference: datetime, half_life_days: float) -> float:
    if not ts or half_life_days <= 0.0:
        return 1.0
    try:
        dt = timeutil.parse(ts)
    except ValidationError:
        return 1.0
    age_days = max(0.0, (reference - dt).total_seconds() / 86400.0)
    return 0.5 ** (age_days / half_life_days)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.OperationalError:
        return set()
    return {str(r["name"]) for r in rows}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _session_vote_key(agent: str, session: str | None) -> str:
    sess = (session or "").strip()
    return f"s:{sess}" if sess else f"a:{agent}"


def _load_visible_facts(
    ctx: Context,
    now_iso: str,
) -> dict[str, tuple[str, str, str]]:
    """Map visible valid `fact_id -> (text, evidence, valid_from)` across scope DBs."""
    facts: dict[str, tuple[str, str, str]] = {}
    for conn in ctx.connections():
        cols = _table_columns(conn, "facts")
        ev_expr = "f.evidence" if "evidence" in cols else "'unverified'"
        rows = conn.execute(
            f"SELECT f.id, f.text, {ev_expr} AS evidence, f.valid_from FROM facts f "
            f"WHERE {is_valid_sql(alias='f')} AND {ctx.visible_sql(conn, alias='f')}",
            {"now": now_iso, **ctx.params},
        ).fetchall()
        for row in rows:
            facts[str(row["id"])] = (
                str(row["text"]),
                str(row["evidence"] or "unverified"),
                str(row["valid_from"] or ""),
            )
    return facts


def _load_visible_feedback(
    ctx: Context,
    now_iso: str,
) -> dict[str, dict[tuple[str, str], str]]:
    """Latest timestamp per `(fact_id, outcome, vote_key)` for valid visible facts."""
    grouped: dict[str, dict[tuple[str, str], str]] = {}
    for conn in ctx.connections():
        if not _has_table(conn, "fact_feedback"):
            continue
        rows = conn.execute(
            "SELECT ff.fact_id, ff.outcome, ff.agent, ff.session, ff.ts "
            "FROM fact_feedback ff "
            "JOIN facts f ON f.id = ff.fact_id "
            f"WHERE {is_valid_sql(alias='f')} AND {ctx.visible_sql(conn, alias='f')} "
            "ORDER BY ff.ts ASC, ff.id ASC",
            {"now": now_iso, **ctx.params},
        ).fetchall()
        for row in rows:
            outcome = str(row["outcome"])
            if outcome not in ("helpful", "misleading"):
                continue
            fid = str(row["fact_id"])
            vote_key = _session_vote_key(str(row["agent"]), row["session"])
            ts = str(row["ts"] or "")
            per_fact = grouped.setdefault(fid, {})
            slot = (outcome, vote_key)
            if ts >= per_fact.get(slot, ""):
                per_fact[slot] = ts
    return grouped


def _load_open_conflicts(
    ctx: Context,
    valid_facts: dict[str, tuple[str, str, str]],
) -> dict[str, set[str]]:
    """Open conflict partner IDs where both facts are valid and visible to `ctx`."""
    partners: dict[str, set[str]] = {}
    if not _has_table(ctx.business, "conflicts"):
        return partners
    rows = ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL ORDER BY id ASC"
    ).fetchall()
    for row in rows:
        a = str(row["fact_a"])
        b = str(row["fact_b"])
        if a in valid_facts and b in valid_facts:
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
    return partners


def _load_dead_ends(ctx: Context, max_dead_ends: int) -> list[DeadEndLesson]:
    """Load top recurring `recall_misses` (business-shared: table has no `agent` column)."""
    if max_dead_ends <= 0:
        return []
    merged: dict[str, tuple[str, int, str, str]] = {}
    for conn in ctx.connections():
        if not _has_table(conn, "recall_misses"):
            continue
        rows = conn.execute("SELECT key, words, n, first_at, last_at FROM recall_misses").fetchall()
        for row in rows:
            key = str(row["key"])
            words = str(row["words"] or key)
            count = int(row["n"] or 0)
            first_at = str(row["first_at"] or "")
            last_at = str(row["last_at"] or "")
            prev = merged.get(key)
            if prev is None:
                merged[key] = (words, count, first_at, last_at)
            else:
                p_words, p_count, p_first, p_last = prev
                new_first = (
                    min(p_first, first_at) if (p_first and first_at) else (p_first or first_at)
                )
                new_last = max(p_last, last_at)
                chosen_words = words if last_at >= p_last else p_words
                merged[key] = (chosen_words, p_count + count, new_first, new_last)

    items = [
        DeadEndLesson(key=k, words=v[0], count=v[1], first_at=v[2], last_at=v[3])
        for k, v in merged.items()
        if v[1] > 0
    ]
    # Deterministic multi-pass sort: count desc, last_at desc, key asc.
    items.sort(key=lambda e: e.key)
    items.sort(key=lambda e: e.last_at, reverse=True)
    items.sort(key=lambda e: e.count, reverse=True)
    return items[:max_dead_ends]


def _load_corrections(ctx: Context) -> list[CorrectionLesson]:
    corrections: list[CorrectionLesson] = []
    for conn in ctx.connections():
        cols = _table_columns(conn, "facts")
        if "retracted_at" not in cols or "retract_reason" not in cols:
            continue
        rows = conn.execute(
            "SELECT f.id, f.text, f.retracted_at, f.retract_reason FROM facts f "
            "WHERE f.retracted_at IS NOT NULL "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            dict(ctx.params),
        ).fetchall()
        for row in rows:
            corrections.append(
                CorrectionLesson(
                    fact_id=str(row["id"]),
                    text=str(row["text"]),
                    reason=str(row["retract_reason"] or ""),
                    retracted_at=str(row["retracted_at"] or ""),
                )
            )
    corrections.sort(key=lambda c: (c.retracted_at, c.fact_id))
    return corrections


def build_lessons(
    ctx: Context,
    *,
    reference: datetime | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    min_corroboration: int = DEFAULT_MIN_CORROBORATION,
    max_dead_ends: int = DEFAULT_MAX_DEAD_ENDS,
) -> LessonsReport:
    """Build a deterministic, read-only `LessonsReport` for `ctx`'s visible scope."""
    ref = timeutil.now() if reference is None else reference
    ref_iso = timeutil.iso(ref)
    ref_utc = timeutil.parse(ref_iso)
    min_corr = max(1, int(min_corroboration))

    valid_facts = _load_visible_facts(ctx, ref_iso)
    feedback = _load_visible_feedback(ctx, ref_iso)
    conflicts = _load_open_conflicts(ctx, valid_facts)

    preferred: list[SourceLesson] = []
    tentative: list[SourceLesson] = []
    contested: list[ContestedLesson] = []

    for fid in sorted(valid_facts):
        text, evidence, valid_from = valid_facts[fid]
        votes = feedback.get(fid, {})
        partners = conflicts.get(fid)
        is_verified = evidence in _TRUSTED_EVIDENCE

        if not votes and not partners and not is_verified:
            continue

        pos = 0
        neg = 0
        raw_score = 0.0
        last = ""

        if is_verified:
            pos += 1
            raw_score += _decay(valid_from, ref_utc, half_life_days)
            if valid_from > last:
                last = valid_from

        for (outcome, _vote_key), ts in votes.items():
            weight = _decay(ts, ref_utc, half_life_days)
            if outcome == "helpful":
                pos += 1
                raw_score += weight
            else:
                neg += 1
                raw_score -= weight
            if ts > last:
                last = ts

        score = round(raw_score, _SCORE_NDIGITS)

        if partners or neg > 0:
            verdict: Verdict = "useful" if score > 0 else "dead end" if score < 0 else "even"
            contested.append(
                ContestedLesson(
                    fact_id=fid,
                    text=text,
                    pos=pos,
                    neg=neg,
                    score=score,
                    verdict=verdict,
                    last=last,
                    conflict_with=tuple(sorted(partners)) if partners else (),
                )
            )
        elif is_verified or pos >= min_corr:
            preferred.append(
                SourceLesson(
                    fact_id=fid,
                    text=text,
                    evidence=evidence,
                    pos=pos,
                    score=score,
                    last=last,
                )
            )
        elif pos > 0:
            tentative.append(
                SourceLesson(
                    fact_id=fid,
                    text=text,
                    evidence=evidence,
                    pos=pos,
                    score=score,
                    last=last,
                )
            )

    preferred.sort(key=lambda e: (-e.score, e.fact_id))
    tentative.sort(key=lambda e: (-e.score, e.fact_id))
    contested.sort(key=lambda e: (-e.score, e.fact_id))

    dead_ends = _load_dead_ends(ctx, max(0, int(max_dead_ends)))
    corrections = _load_corrections(ctx)

    counts = {
        "preferred": len(preferred),
        "tentative": len(tentative),
        "contested": len(contested),
        "dead_ends": len(dead_ends),
        "corrections": len(corrections),
    }
    return LessonsReport(
        reference=ref_iso,
        half_life_days=float(half_life_days),
        min_corroboration=min_corr,
        preferred=tuple(preferred),
        tentative=tuple(tentative),
        contested=tuple(contested),
        dead_ends=tuple(dead_ends),
        corrections=tuple(corrections),
        counts=counts,
    )


def _format_source_meta(entry: SourceLesson) -> str:
    parts: list[str] = []
    if entry.evidence in _TRUSTED_EVIDENCE:
        parts.append(entry.evidence)
    if entry.pos > 0:
        parts.append(f"{entry.pos}× useful")
    return ", ".join(parts) if parts else "useful"


def _format_dead_end_words(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return " ".join(str(item) for item in parsed)
        except ValueError:
            pass
    return _flatten(stripped)


def render_lessons_markdown(report: LessonsReport) -> str:
    """Render `report` as byte-stable Markdown with all five lessons sections."""
    c = report.counts
    k = report.min_corroboration
    out: list[str] = [
        "# Lessons",
        "",
        f"_Generated deterministically from live visible state at {report.reference} "
        f"(half-life: {report.half_life_days:g}d, min corroboration: {k}). "
        "No LLM. Read-only snapshot; verify before relying._",
        "",
        "## Summary",
        "",
        f"- {c['preferred']} preferred · {c['tentative']} tentative · "
        f"{c['contested']} contested · {c['dead_ends']} dead ends · "
        f"{c['corrections']} corrections",
        "",
        "## Preferred sources",
        "",
    ]

    if report.preferred:
        for entry in report.preferred:
            meta = _format_source_meta(entry)
            out.append(f"- [{entry.fact_id}] {_flatten(entry.text)} ({meta})")
    else:
        out.append("_None._")
    out += ["", "## Tentative", ""]

    if report.tentative:
        for entry in report.tentative:
            out.append(f"- [{entry.fact_id}] {_flatten(entry.text)} ({entry.pos}× useful)")
    else:
        out.append("_None._")
    out += ["", "## Contested", ""]

    if report.contested:
        for entry in report.contested:
            details: list[str] = []
            if entry.pos or entry.neg:
                details.append(f"{entry.pos}× useful, {entry.neg}× misleading")
            if entry.conflict_with:
                partners = ", ".join(entry.conflict_with)
                details.append(f"open conflict with {partners}")
            verdict_text = (
                "evenly split" if entry.verdict == "even" else f"recency leans **{entry.verdict}**"
            )
            details.append(verdict_text)
            if entry.last:
                details.append(f"latest {entry.last[:10]}")
            out.append(f"- [{entry.fact_id}] {_flatten(entry.text)} — {'; '.join(details)}")
    else:
        out.append("_None._")
    out += ["", "## Known dead ends", ""]

    if report.dead_ends:
        for dead in report.dead_ends:
            words = _format_dead_end_words(dead.words)
            out.append(f'- "{words}" ({dead.count}× miss; last {dead.last_at[:10]})')
    else:
        out.append("_None._")
    out += ["", "## Corrections", ""]

    if report.corrections:
        for corr in report.corrections:
            reason = _flatten(corr.reason) or "retracted"
            day = corr.retracted_at[:10]
            out.append(
                f"- [{corr.fact_id}] {_flatten(corr.text)} → {reason}"
                + (f" ({day})" if day else "")
            )
    else:
        out.append("_None._")

    return "\n".join(out).rstrip("\n") + "\n"
