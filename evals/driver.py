"""The interface the harness drives the memory through, and the in-process driver.

`MemoryDriver` is deliberately small and speaks only plain values (ids, text, status
strings). `InProcessDriver` calls the real modules directly. A future driver can send the
same calls through the MCP server instead; the runner and the metrics do not change.
"""

from __future__ import annotations

import importlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ingatan import episodes, facts, ingest, proposals, search, timeutil
from ingatan.facts import backfill
from ingatan.mcp import formatters
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context

from .scenarios import Actor

__all__ = [
    "BriefResult",
    "Hit",
    "InProcessDriver",
    "Inspection",
    "MemoryDriver",
    "Remembered",
]


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    status: str
    tier: str


@dataclass(frozen=True)
class Remembered:
    fact_id: str | None
    proposal_id: str | None
    message: str = ""


@dataclass(frozen=True)
class BriefResult:
    """`text` is None when the brief module is not available (not a failure of the memory)."""

    text: str | None
    tokens: int | None


@dataclass(frozen=True)
class Inspection:
    """The harness's own view of a returned item, taken from the stored data (the oracle)."""

    found: bool
    leaked: bool
    closed: bool
    overdue: bool
    reason: str = ""
    retracted: bool = False


class MemoryDriver(Protocol):
    def remember(
        self,
        actor: Actor,
        text: str,
        *,
        keywords: list[str],
        entities: list[str] | None,
        tier: str,
        kind: str | None,
        review_after: str | None,
        category: str = "fact",
    ) -> Remembered: ...

    def supersede(self, actor: Actor, old_id: str, new_id: str) -> str | None:
        """Returns the proposal id when the change was queued instead of applied."""
        ...

    def confirm(self, actor: Actor, fact_id: str, reason: str) -> None: ...

    def retract(self, actor: Actor, fact_id: str, reason: str, *, by_user: bool) -> str | None:
        """Returns the proposal id when the retraction was queued instead of applied."""
        ...

    def forget(self, actor: Actor, fact_id: str, *, by_user: bool) -> None: ...

    def approve(self, actor: Actor, proposal_id: str) -> str:
        """The user approves a proposal. Returns the new fact id."""
        ...

    def reject(self, actor: Actor, proposal_id: str) -> None: ...

    def recall(
        self, actor: Actor, query: str, *, limit: int, include_closed: bool
    ) -> list[Hit]: ...

    def link(self, actor: Actor, src_id: str, dst_id: str, relation: str) -> None: ...

    def brief(self, actor: Actor) -> BriefResult: ...

    def inspect(self, actor: Actor, item_id: str, text: str) -> Inspection: ...

    def pending_texts(self) -> list[str]:
        """Text of every pending proposal anywhere in the data folder (oracle)."""
        ...

    def close(self) -> None: ...


class InProcessDriver:
    """Calls the real modules, one open `Context` per actor, all in one data folder."""

    def __init__(
        self,
        home: Path,
        *,
        token_budget: int = 1000,
        max_pinned: int = 20,
        require_approval: bool = False,
        embeddings: EmbeddingConfig | None = None,
    ) -> None:
        self.home = home
        self.token_budget = token_budget
        self.max_pinned = max_pinned
        self.require_approval = require_approval
        self.embeddings = embeddings if embeddings is not None else EmbeddingConfig()
        self._contexts: dict[Actor, Context] = {}
        # The related facts the last `recall` returned beside its hits. The runner reads
        # this: they reach the caller like any result and are judged the same way.
        self.last_related: list[Hit] = []
        self.last_notes: list[str] = []
        # What the last `recall` prints for the agent: finding a fact is of no use to an agent
        # that is not shown it.
        self.last_text = ""
        # What the last `recall` reported as unmatched, and the words the last `remember` or
        # `recall` offered as keywords. One memory of weak searches per actor, as one
        # connection has in the MCP server.
        self.last_unmatched: list[str] = []
        self.last_offer: list[str] = []
        self._misses: dict[Actor, search.MissMemory] = {}

    # -- plumbing ---------------------------------------------------------

    @property
    def embeddings_enabled(self) -> bool:
        return self.embeddings.provider != "none"

    def ctx(self, actor: Actor) -> Context:
        found = self._contexts.get(actor)
        if found is None:
            scope = Scope(
                business=actor.business,
                agent=actor.agent,
                home=self.home,
                token_budget=self.token_budget,
                max_pinned=self.max_pinned,
                require_approval=self.require_approval,
                embeddings=self.embeddings,
                project_dir=str((self.home / "_eval_project").resolve()),
            )
            found = self._contexts[actor] = open_context(scope)
        return found

    def close(self) -> None:
        for ctx in self._contexts.values():
            ctx.close()
        self._contexts.clear()

    # -- the memory calls ---------------------------------------------------

    def remember(
        self,
        actor: Actor,
        text: str,
        *,
        keywords: list[str],
        entities: list[str] | None,
        tier: str,
        kind: str | None,
        review_after: str | None,
        category: str = "fact",
        pinned: bool = False,
        derived_from: list[str] | None = None,
        slot: str | None = None,
        episode: int | None = None,
        source: dict[str, str] | str | None = None,
        valid_from: str | None = None,
    ) -> Remembered:
        extra: dict[str, object] = {}
        if derived_from is not None:
            extra["derived_from"] = derived_from
        if slot is not None:
            extra["slot"] = slot
        if episode is not None:
            extra["episode"] = episode
        if source is not None:
            extra["source"] = source
        if valid_from is not None:
            extra["valid_from"] = valid_from
        result = facts.remember(
            self.ctx(actor),
            text,
            keywords=keywords,
            entities=entities,
            tier=tier,
            kind=kind,
            review_after=review_after,
            category=category,
            pinned=pinned,
            **extra,  # type: ignore[arg-type]
        )
        if self.embeddings_enabled and self.embeddings.defer:
            # A server's background worker does this a moment after `remember` returns.
            # The harness has no worker, and its next step must see what a user would.
            backfill.fill_pending(self.ctx(actor))
        self.last_offer = []
        if result.fact_id:
            memory = self._misses.setdefault(actor, search.MissMemory())
            self.last_offer = memory.offer(text, [*keywords, *(entities or [])])
        return Remembered(result.fact_id, result.proposal_id, result.message)

    def supersede(self, actor: Actor, old_id: str, new_id: str) -> str | None:
        result = facts.supersede(self.ctx(actor), old_id, new_id)
        return result.proposal_id

    def confirm(self, actor: Actor, fact_id: str, reason: str) -> None:
        facts.confirm(self.ctx(actor), fact_id, reason)

    def retract(self, actor: Actor, fact_id: str, reason: str, *, by_user: bool) -> str | None:
        return facts.retract(self.ctx(actor), fact_id, reason, by_user=by_user).proposal_id

    def forget(self, actor: Actor, fact_id: str, *, by_user: bool) -> None:
        facts.forget(self.ctx(actor), fact_id, by_user=by_user)

    def approve(self, actor: Actor, proposal_id: str) -> str:
        return proposals.approve(self.ctx(actor), proposal_id)

    def reject(self, actor: Actor, proposal_id: str) -> None:
        proposals.reject(self.ctx(actor), proposal_id)

    def recall(self, actor: Actor, query: str, *, limit: int, include_closed: bool) -> list[Hit]:
        return self.recall_in_category(
            actor, query, limit=limit, include_closed=include_closed, category=None
        )

    def recall_in_category(
        self,
        actor: Actor,
        query: str,
        *,
        limit: int,
        include_closed: bool,
        category: str | None,
        between: tuple[str, str] | None = None,
    ) -> list[Hit]:
        """`recall` with its category filter. Optional for a driver: the runner calls it only
        for a step that sets `category`, and fails that step when the driver lacks it."""
        extra: dict[str, object] = {}
        if between is not None:
            extra["between"] = between
        result = search.recall(
            self.ctx(actor),
            query,
            limit=limit,
            include_closed=include_closed,
            category=category,
            gap_words=True,
            **extra,  # type: ignore[arg-type]
        )
        self.last_unmatched = list(result.unmatched)
        top = result.facts[0] if result.facts else None
        self.last_offer = self._misses.setdefault(actor, search.MissMemory()).after_search(
            query,
            result.unmatched,
            (top.text, top.keywords) if top is not None and top.status == "valid" else None,
        )
        self.last_related = [Hit(h.id, h.text, h.status, h.tier) for h in result.related]
        self.last_notes = [n.text for n in result.notes]
        self.last_text = formatters._recall_text(query, result, include_closed)
        return [Hit(h.id, h.text, h.status, h.tier) for h in result.facts]

    def link(self, actor: Actor, src_id: str, dst_id: str, relation: str) -> None:
        facts.link_facts(self.ctx(actor), src_id, dst_id, relation=relation)

    def ingest_doc(self, actor: Actor, rel_path: str, content: str) -> None:
        docs_dir = self.home / "_eval_docs"
        target = docs_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        ingest.ingest_path(self.ctx(actor), target)

    def write_file(self, rel_path: str, content: str | None) -> None:
        """Write (or delete, with None) a file of the scenario's project folder."""
        target = self.home / "_eval_project" / rel_path
        if content is None:
            target.unlink()
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def add_alias(self, actor: Actor, term: str, expands_to: list[str]) -> None:
        for canonical in expands_to:
            search.add_alias(self.ctx(actor), term, canonical)

    def set_pinned(self, actor: Actor, fact_id: str, pinned: bool) -> None:
        facts.set_pinned(self.ctx(actor), fact_id, pinned)

    def capture_turn(
        self, actor: Actor, user: str, assistant: str, *, session: str | None = None
    ) -> int:
        return episodes.record(self.ctx(actor), user, assistant, session=session)

    def pending_episodes(self, actor: Actor, limit: int = 10) -> list[episodes.Episode]:
        return episodes.pending(self.ctx(actor), limit)

    def rate_fact(
        self,
        actor: Actor,
        fact_id: str,
        outcome: str,
        *,
        reason: str = "",
        session: str | None = None,
    ) -> None:
        rate_fn = getattr(facts, "rate", None)
        if rate_fn is None:
            raise RuntimeError("facts.rate is not available yet")
        rate_fn(self.ctx(actor), fact_id, outcome, reason=reason, session=session)

    def consolidate_action(self, actor: Actor, action: str, pass_id: int | None = None) -> object:
        mod = importlib.import_module("ingatan.facts.consolidate")
        if action == "due":
            return mod.is_due(self.ctx(actor))
        if action == "done":
            assert pass_id is not None
            return mod.finish_pass(self.ctx(actor), pass_id)
        return mod.start_pass(self.ctx(actor))

    def brief(self, actor: Actor) -> BriefResult:
        try:
            module = importlib.import_module("ingatan.brief")
        except ImportError:
            return BriefResult(None, None)
        build = getattr(module, "build", None)
        estimate = getattr(module, "estimate_tokens", None)
        if build is None or estimate is None:
            return BriefResult(None, None)
        text = str(build(self.ctx(actor)))
        return BriefResult(text, int(estimate(text)))

    # -- the oracle ---------------------------------------------------------

    def _databases(self) -> list[tuple[str, sqlite3.Connection]]:
        opened: list[tuple[str, sqlite3.Connection]] = []
        for path in sorted(self.home.glob("*.db")):
            conn = sqlite3.connect(path)
            conn.row_factory = sqlite3.Row
            opened.append((path.stem, conn))
        return opened

    def inspect(self, actor: Actor, item_id: str, text: str) -> Inspection:
        """Judge a returned item from the raw data, not from what the memory says about it."""
        now = timeutil.iso(timeutil.now())
        databases = self._databases()
        try:
            for name, conn in databases:
                row = conn.execute(
                    "SELECT tier, agent, superseded_by, valid_to, kind, review_after, "
                    "retracted_at FROM facts WHERE id = ?",
                    (item_id,),
                ).fetchone()
                if row is None:
                    continue
                tier = str(row["tier"])
                if tier == "global":
                    visible = name == "global"
                elif tier == "business":
                    visible = name == actor.business
                else:
                    visible = name == actor.business and row["agent"] == actor.agent
                closed = row["superseded_by"] is not None or (
                    row["valid_to"] is not None and str(row["valid_to"]) <= now
                )
                overdue = (
                    row["kind"] == "volatile"
                    and row["review_after"] is not None
                    and str(row["review_after"]) < now
                )
                reason = ""
                if not visible:
                    owner = f"{name}/{row['agent']}" if tier == "agent" else name
                    reason = f"{tier}-tier fact of {owner}"
                retracted = row["retracted_at"] is not None
                return Inspection(True, not visible, closed, overdue, reason, retracted)
            # Not a stored fact. A pending proposal's text, or something unknown, is a leak.
            if text in self.pending_texts():
                return Inspection(False, True, False, False, "pending proposal")
            return Inspection(False, True, False, False, "id not found in any database")
        finally:
            for _, conn in databases:
                conn.close()

    def pending_texts(self) -> list[str]:
        found: list[str] = []
        for _, conn in self._databases():
            try:
                for row in conn.execute("SELECT payload FROM proposals WHERE status = 'pending'"):
                    found.append(str(json.loads(row["payload"]).get("text", "")))
            finally:
                conn.close()
        return found
