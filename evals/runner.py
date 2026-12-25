"""Run scenarios against a `MemoryDriver` and collect results and metric records."""

from __future__ import annotations

import os
import re
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ingatan import timeutil

from .briefs import parse_brief
from .driver import InProcessDriver, MemoryDriver
from .metrics import CheckRecord
from .netguard import NetworkGuard
from .scenarios import Actor, Scenario, Step

__all__ = [
    "FROZEN_START",
    "DriverFactory",
    "RunResult",
    "ScenarioResult",
    "default_driver_factory",
    "run_all",
    "run_scenario",
]

FROZEN_START = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)

DriverFactory = Callable[[Path, Scenario], MemoryDriver]

PASS, FAIL, XFAIL, XPASS, SKIP = "PASS", "FAIL", "XFAIL", "XPASS", "SKIP"


def default_driver_factory(home: Path, scenario: Scenario) -> MemoryDriver:
    return InProcessDriver(
        home,
        token_budget=scenario.token_budget,
        max_pinned=scenario.max_pinned,
        require_approval=scenario.require_approval,
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass
class ScenarioResult:
    scenario: Scenario
    status: str
    failures: list[str] = field(default_factory=lambda: [])
    notes: list[str] = field(default_factory=lambda: [])
    records: list[CheckRecord] = field(default_factory=lambda: [])
    log: list[str] = field(default_factory=lambda: [])
    # Why a failure was expected in this run: `xfail`, or `xfail_embeddings` with a model.
    xfail_reason: str | None = None


@dataclass
class RunResult:
    results: list[ScenarioResult]
    network_attempts: list[str]

    @property
    def records(self) -> list[CheckRecord]:
        return [r for result in self.results for r in result.records]

    def count(self, status: str) -> int:
        return sum(1 for r in self.results if r.status == status)


@dataclass
class _Ref:
    fact_id: str | None
    proposal_id: str | None
    text: str
    actor: Actor


class _Stop(Exception):
    """A step failed in a way that makes the rest of the scenario meaningless."""


def _short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


class _Run:
    def __init__(self, scenario: Scenario, driver: MemoryDriver) -> None:
        self.scenario = scenario
        self.driver = driver
        self.refs: dict[str, _Ref] = {}
        self.episodes: dict[str, int] = {}
        self.passes: dict[str, int] = {}
        self.failures: list[str] = []
        self.notes: list[str] = []
        self.records: list[CheckRecord] = []
        self.log: list[str] = []
        self.skipped = False

    # -- helpers --------------------------------------------------------

    def fail(self, step: Step, message: str) -> None:
        self.failures.append(f"step {step.index} ({step.op}): {message}")

    def actor(self, step: Step) -> Actor:
        return self.scenario.actors[step.actor or self.scenario.default_actor]

    def fact_id(self, key: str) -> str:
        ref = self.refs[key]
        if ref.fact_id is None:
            raise _Stop(f"'{key}' is still a pending proposal, it has no fact id")
        return ref.fact_id

    def name_of(self, fact_id: str) -> str:
        for key, ref in self.refs.items():
            if ref.fact_id == fact_id:
                return key
        return fact_id

    def describe(self, hits: list[Any]) -> str:
        return ", ".join(f"{self.name_of(h.id)}[{h.status}]" for h in hits) or "nothing"

    # -- steps ------------------------------------------------------------

    def run(self, step: Step) -> None:
        handler = getattr(self, f"_op_{step.op}")
        if step.expect_error is not None:
            try:
                handler(step)
            except _Stop:
                raise
            except Exception as exc:
                names = [c.__name__ for c in type(exc).__mro__]
                if step.expect_error not in names:
                    self.fail(
                        step,
                        f"expected {step.expect_error}, got {type(exc).__name__}: {exc}",
                    )
                else:
                    self.log.append(f"  -> {type(exc).__name__}: {_short(str(exc), 80)} (expected)")
            else:
                self.fail(step, f"expected {step.expect_error}, but the call succeeded")
            return
        handler(step)

    def _op_remember(self, step: Step) -> None:
        d = step.data
        review_after = None
        if d.get("review_in_days") is not None:
            review_after = timeutil.iso(timeutil.now() + timedelta(days=d["review_in_days"]))
        actor = self.actor(step)
        extra_kwargs: dict[str, Any] = {}
        if "category" in d:
            extra_kwargs["category"] = str(d["category"])
        if "pinned" in d:
            extra_kwargs["pinned"] = bool(d["pinned"])
        if "derived_from" in d:
            extra_kwargs["derived_from"] = [self.fact_id(k) for k in d["derived_from"]]
        if "slot" in d:
            extra_kwargs["slot"] = str(d["slot"])
        if "session" in d:
            extra_kwargs["source"] = {"session": str(d["session"])}
        if "valid_from" in d:
            extra_kwargs["valid_from"] = str(d["valid_from"])
        result = self.driver.remember(
            actor,
            d["text"],
            keywords=list(d["keywords"]),
            entities=list(d["entities"]) if "entities" in d else None,
            tier=d.get("tier", "agent"),
            kind=d.get("kind"),
            review_after=review_after,
            **extra_kwargs,
        )
        msg = getattr(result, "message", "")
        if "expect_offer" in d:
            self._check_words(step, "expect_offer", getattr(self.driver, "last_offer", None))
        if d.get("expect_unpinned") and "unpinned" not in msg.lower():
            self.fail(step, f"expected fact to be saved unpinned, got message: {msg!r}")
        if "expect_hint" in d and str(d["expect_hint"]).lower() not in msg.lower():
            self.fail(step, f"expected hint {d['expect_hint']!r} in remember message, got: {msg!r}")
        if "key" in d:
            self.refs[d["key"]] = _Ref(result.fact_id, result.proposal_id, d["text"], actor)
        if d.get("expect_not_saved"):
            saved = result.fact_id or result.proposal_id
            if saved is not None:
                self.fail(
                    step, f"expected the statement to be refused, but it was saved as {saved}"
                )
            self.log.append(f"  remember -> {saved or 'not saved (withdrawn before)'}")
            return
        self.log.append(f"  remember {d.get('key', '')} -> {result.fact_id or result.proposal_id}")

    def _op_supersede(self, step: Step) -> None:
        d = step.data
        old = self.fact_id(d["old"])
        new_ref = self.refs[d["new"]]
        new_id = new_ref.fact_id or new_ref.proposal_id
        assert new_id is not None
        proposal_id = self.driver.supersede(self.actor(step), old, new_id)
        if "as" in d and proposal_id is not None:
            self.refs[d["as"]] = _Ref(None, proposal_id, new_ref.text, self.actor(step))
        elif "as" in d:
            raise _Stop(f"supersede did not queue a proposal, so '{d['as']}' has no id")

    def _op_confirm(self, step: Step) -> None:
        d = step.data

        def sub(match: re.Match[str]) -> str:
            ref = self.refs[match.group(1)]
            return ref.fact_id or ref.proposal_id or ""

        reason = re.sub(r"\{(\w+)\}", sub, d["reason"])
        self.driver.confirm(self.actor(step), self.fact_id(d["key"]), reason)

    def _op_retract(self, step: Step) -> None:
        d = step.data
        fact_id = self.fact_id(d["key"])
        proposal_id = self.driver.retract(
            self.actor(step), fact_id, d["reason"], by_user=bool(d.get("by_user", False))
        )
        if "as" in d and proposal_id is not None:
            self.refs[d["as"]] = _Ref(None, proposal_id, self.refs[d["key"]].text, self.actor(step))
        elif "as" in d:
            raise _Stop(f"retract did not queue a proposal, so '{d['as']}' has no id")
        self.log.append(f"  retract {d['key']} -> {proposal_id or 'retracted'}")

    def _op_forget(self, step: Step) -> None:
        d = step.data
        self.driver.forget(
            self.actor(step), self.fact_id(d["key"]), by_user=bool(d.get("by_user", False))
        )

    def _proposal(self, step: Step) -> tuple[Actor, _Ref]:
        ref = self.refs[step.data["key"]]
        if ref.proposal_id is None:
            raise _Stop(f"'{step.data['key']}' is not a proposal")
        return (self.scenario.actors[step.actor] if step.actor else ref.actor), ref

    def _op_approve(self, step: Step) -> None:
        actor, ref = self._proposal(step)
        assert ref.proposal_id is not None
        ref.fact_id = self.driver.approve(actor, ref.proposal_id)

    def _op_reject(self, step: Step) -> None:
        actor, ref = self._proposal(step)
        assert ref.proposal_id is not None
        self.driver.reject(actor, ref.proposal_id)

    def _op_advance_days(self, step: Step) -> None:
        timeutil.set_now(timeutil.now() + timedelta(days=step.data["days"]))
        self.log.append(f"  clock is now {timeutil.iso(timeutil.now())}")

    # -- checks -----------------------------------------------------------

    def _op_link(self, step: Step) -> None:
        d = step.data
        relation = str(d.get("relation", "related_to"))
        self.driver.link(self.actor(step), self.fact_id(d["from"]), self.fact_id(d["to"]), relation)
        self.log.append(f"  link {d['from']} -> {d['to']} ({relation})")

    def _op_ingest(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "ingest_doc", None)
        if fn is None:
            raise _Stop("this driver does not support ingest")
        fn(self.actor(step), str(d["path"]), str(d["content"]))
        self.log.append(f"  ingest {d['path']}")

    def _op_write_file(self, step: Step) -> None:
        fn = getattr(self.driver, "write_file", None)
        if fn is None:
            raise _Stop("this driver has no project folder")
        fn(str(step.data["path"]), str(step.data["content"]))
        self.log.append(f"  write {step.data['path']}")

    def _op_delete_file(self, step: Step) -> None:
        fn = getattr(self.driver, "write_file", None)
        if fn is None:
            raise _Stop("this driver has no project folder")
        fn(str(step.data["path"]), None)
        self.log.append(f"  delete {step.data['path']}")

    def _op_alias(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "add_alias", None)
        if fn is None:
            raise _Stop("this driver does not support alias")
        fn(self.actor(step), str(d["term"]), list(d["expands_to"]))
        self.log.append(f"  alias {d['term']} -> {d['expands_to']}")

    def _op_pin(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "set_pinned", None)
        if fn is None:
            raise _Stop("this driver does not support pin")
        fn(self.actor(step), self.fact_id(d["key"]), bool(d["pinned"]))
        self.log.append(f"  pin {d['key']} = {d['pinned']}")

    def _op_capture(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "capture_turn", None)
        if fn is None:
            raise _Stop("this driver does not support capture")
        ep_id = fn(self.actor(step), str(d["user"]), str(d["assistant"]), session=d.get("session"))
        if "key" in d:
            self.episodes[d["key"]] = int(ep_id)
        self.log.append(f"  capture -> e_{ep_id}")

    def _op_digest(self, step: Step) -> None:
        d = step.data
        actor = self.actor(step)
        if "expect_first" in d or "expect_signal" in d:
            fn = getattr(self.driver, "pending_episodes", None)
            if fn is None:
                raise _Stop("this driver does not support digest")
            eps = fn(actor)
            if not eps:
                self.fail(step, "expected pending episodes, got none")
                return
            if "expect_first" in d:
                wanted_id = self.episodes[d["expect_first"]]
                if eps[0].id != wanted_id:
                    self.fail(
                        step,
                        f"expected episode {d['expect_first']} (e_{wanted_id}) first, "
                        f"got e_{eps[0].id}",
                    )
            if "expect_signal" in d:
                actual_signal = getattr(eps[0], "signal", None)
                if actual_signal != d["expect_signal"]:
                    self.fail(
                        step,
                        f"expected signal {d['expect_signal']!r}, got {actual_signal!r}",
                    )
        if "text" in d:
            ep_id = self.episodes[d["key"]] if "key" in d else None
            res = self.driver.remember(
                actor,
                str(d["text"]),
                keywords=list(d.get("keywords", [])),
                entities=list(d["entities"]) if "entities" in d else None,
                tier=str(d.get("tier", "agent")),
                kind=None,
                review_after=None,
                episode=ep_id,  # type: ignore[call-arg]
            )
            if "as" in d:
                self.refs[d["as"]] = _Ref(res.fact_id, res.proposal_id, str(d["text"]), actor)

    def _op_rate(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "rate_fact", None)
        if fn is None:
            raise _Stop("this driver does not support rate")
        fn(
            self.actor(step),
            self.fact_id(d["key"]),
            str(d["outcome"]),
            reason=str(d.get("reason", "")),
            session=d.get("session"),
        )
        self.log.append(f"  rate {d['key']} = {d['outcome']}")

    def _op_consolidate(self, step: Step) -> None:
        d = step.data
        fn = getattr(self.driver, "consolidate_action", None)
        if fn is None:
            raise _Stop("this driver does not support consolidate")
        action = str(d.get("action", "start"))
        pass_id = self.passes[d["pass_key"]] if action == "done" and "pass_key" in d else None
        res = fn(self.actor(step), action, pass_id=pass_id)
        if action == "start" and "pass_key" in d:
            self.passes[d["pass_key"]] = int(getattr(res, "pass_id", res))
        if "expect_due" in d and bool(res) != bool(d["expect_due"]):
            self.fail(step, f"expected consolidate due={d['expect_due']}, got {res}")
        if "expect_conflicts" in d:
            got = len(getattr(res, "conflicts", ()))
            if got < int(d["expect_conflicts"]):
                self.fail(step, f"expected >= {d['expect_conflicts']} conflicts, got {got}")
        if "expect_groups" in d:
            got = len(getattr(res, "groups", ()))
            if got < int(d["expect_groups"]):
                self.fail(step, f"expected >= {d['expect_groups']} groups, got {got}")
        if "expect_check_first" in d:
            got = len(getattr(res, "check_first", ()))
            if got < int(d["expect_check_first"]):
                self.fail(step, f"expected >= {d['expect_check_first']} check_first, got {got}")
        if "expect_twins" in d:
            got = len(getattr(res, "twins", ()))
            if got < int(d["expect_twins"]):
                self.fail(step, f"expected >= {d['expect_twins']} twins, got {got}")

    def _check_words(self, step: Step, name: str, got: list[str] | None) -> None:
        """Compare a list of words the memory reported with what the step expects."""
        wanted = [str(word) for word in step.data[name]]
        if got != wanted:
            self.fail(step, f"{name}: expected {wanted}, got {got}")

    def _op_recall(self, step: Step) -> None:
        d = step.data
        actor = self.actor(step)
        query = d["query"] if "query" in d else self.refs[d["query_text_of"]].text
        recall: Any = self.driver.recall
        options: dict[str, Any] = {}
        if "category" in d or "between" in d:
            # An optional driver call (see `InProcessDriver.recall_in_category`).
            recall = getattr(self.driver, "recall_in_category", None)
            if recall is None:
                raise _Stop("this driver cannot filter recall by category or date range")
            options["category"] = str(d["category"]) if "category" in d else None
            if "between" in d:
                pair = d["between"]
                options["between"] = (str(pair[0]), str(pair[1]))
        hits: list[Any] = []
        elapsed_ms = 0.0
        # `repeat` is how a scenario makes a fact used: every recall raises the use count of
        # what it returns. Only the last result is judged.
        for _ in range(int(d.get("repeat", 1))):
            t0 = time.perf_counter()
            hits = recall(
                actor,
                query,
                limit=int(d.get("limit", 10)),
                include_closed=bool(d.get("include_closed")),
                **options,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        related: list[Any] = list(getattr(self.driver, "last_related", []))
        notes: list[str] = list(getattr(self.driver, "last_notes", []))
        printed = _one_line(getattr(self.driver, "last_text", ""))
        top5 = hits[:5]
        top5_ids = {h.id for h in top5}
        top10_rank = {h.id: idx for idx, h in enumerate(hits[:10], start=1)}
        problems: list[str] = []
        top5_ok: bool | None = None
        shown_ok: bool | None = None
        expected_ranks: tuple[int | None, ...] = ()

        if "expect_top5" in d:
            expected_ranks = tuple(
                top10_rank.get(self.refs[k].fact_id or "") for k in d["expect_top5"]
            )
            missing = [k for k in d["expect_top5"] if self.refs[k].fact_id not in top5_ids]
            top5_ok = not missing
            if missing:
                problems.append(
                    f"expected in top 5: {', '.join(missing)}; top 5 was {self.describe(top5)}"
                )
            if printed:
                found = [k for k in d["expect_top5"] if k not in missing]
                unread = [k for k in found if _one_line(self.refs[k].text) not in printed]
                shown_ok = not missing and not unread
                if unread:
                    problems.append(
                        f"found but not in the text the agent reads: {', '.join(unread)}"
                    )
        if "expect_note" in d:
            needle = str(d["expect_note"])
            if not any(needle in note_text for note_text in notes):
                problems.append(
                    f"expected document note containing {needle!r}, got {len(notes)} note(s)"
                )
        if "expect_first" in d:
            wanted_first = self.refs[d["expect_first"]].fact_id
            if not hits or hits[0].id != wanted_first:
                problems.append(
                    f"expected first: {d['expect_first']}; the order was {self.describe(hits)}"
                )
        if "expect_related" in d:
            related_ids = {h.id for h in related}
            missing = [k for k in d["expect_related"] if self.refs[k].fact_id not in related_ids]
            if missing:
                problems.append(
                    f"expected among the related facts: {', '.join(missing)}; "
                    f"related was {self.describe(related)}"
                )
        if d.get("expect_none") and hits:
            problems.append(f"expected no result at all, got {self.describe(hits)}")
        for key in d.get("expect_absent", []):
            ref = self.refs[key]
            if any(h.id == ref.fact_id or h.text == ref.text for h in hits):
                problems.append(f"{key} must not be returned, but it was ({self.describe(hits)})")
        for key, wanted in d.get("expect_status", {}).items():
            fid = self.refs[key].fact_id
            hit = next((h for h in hits if h.id == fid), None)
            if hit is None:
                problems.append(f"{key} should have status '{wanted}' but was not returned")
            elif hit.status != wanted:
                problems.append(f"{key} has status '{hit.status}', expected '{wanted}'")

        leaked = 0
        stale = False
        # A related fact reaches the caller too, so it is judged like a hit.
        for hit in [*hits, *related]:
            seen = self.driver.inspect(actor, hit.id, hit.text)
            if seen.leaked:
                leaked += 1
                problems.append(
                    f"LEAK: {hit.id} ({seen.reason}) was returned to {actor.business}/{actor.agent}"
                )
            # A retracted fact is shown as `retracted` and as nothing else; any other closed
            # fact as `superseded` or `expired`.
            closed_ok = ("retracted",) if seen.retracted else ("superseded", "expired")
            if seen.closed and hit.status not in closed_ok:
                stale = True
                problems.append(
                    f"STALE: closed fact {self.name_of(hit.id)} returned as '{hit.status}'"
                )
            if seen.overdue and not seen.closed and "check first" not in hit.status:
                stale = True
                problems.append(
                    f"STALE: {self.name_of(hit.id)} is past review but has status '{hit.status}'"
                )
        for name, got in (
            ("expect_unmatched", "last_unmatched"),
            ("expect_offer", "last_offer"),
        ):
            if name in d:
                self._check_words(step, name, getattr(self.driver, got, None))
        for p in problems:
            self.fail(step, f"query {query!r}: {p}")
        shown = self.describe(hits)
        if related:
            shown += f" | related: {self.describe(related)}"
        self.log.append(f"  recall {query!r} as {actor.agent} -> {shown}")
        recall_chars = sum(len(h.text) + len(h.id) + 32 for h in hits) + sum(
            len(r.text) + len(r.id) + 16 for r in related
        )
        if printed and hits:
            recall_chars = len(self.driver.last_text)  # type: ignore[attr-defined]
        recall_tokens = -(-recall_chars // 4) if recall_chars else 0
        self.records.append(
            CheckRecord(
                scenario=self.scenario.id,
                kind="recall",
                label=query,
                top5_ok=top5_ok,
                shown_ok=shown_ok,
                stale=stale,
                items=len(hits) + len(related),
                leaked=leaked,
                expected_ranks=expected_ranks,
                recall_tokens=recall_tokens,
                elapsed_ms=elapsed_ms,
                category=self.scenario.category,
            )
        )

    def _op_brief(self, step: Step) -> None:
        d = step.data
        actor = self.actor(step)
        result = self.driver.brief(actor)
        if result.text is None or result.tokens is None:
            self.skipped = True
            note = "brief not available (ingatan.brief.build is missing): brief check skipped"
            if note not in self.notes:
                self.notes.append(note)
            return
        text = result.text
        parsed = parse_brief(text)
        problems: list[str] = []

        leaked = 0
        items = 0
        clean_texts: list[str] = []
        for line in parsed.lines:
            items += 1
            seen = self.driver.inspect(actor, line.id, line.text)
            if seen.leaked:
                leaked += 1
                problems.append(f"LEAK: brief line {line.id} ({seen.reason})")
            else:
                clean_texts.append(line.text)
        for pending in self.driver.pending_texts():
            if pending and pending in text and not any(pending in t for t in clean_texts):
                items += 1
                leaked += 1
                problems.append(
                    f"LEAK: a pending proposal appears in the brief: {_short(pending)!r}"
                )

        budget = self.scenario.token_budget
        if result.tokens > budget:
            problems.append(f"the brief is {result.tokens} tokens, over the budget of {budget}")
        if "max_tokens" in d and result.tokens > d["max_tokens"]:
            problems.append(
                f"the brief is {result.tokens} tokens, expected at most {d['max_tokens']}"
            )
        if "expect_pending" in d and parsed.pending != d["expect_pending"]:
            problems.append(
                f"the brief says {parsed.pending} pending proposals, expected {d['expect_pending']}"
            )
        for section, keys in d.get("expect_in_section", {}).items():
            ids = parsed.ids_in(section)
            for key in keys:
                if self.refs[key].fact_id not in ids:
                    problems.append(
                        f"{key} should be in the '{section}' section (it has: {self._named(ids)})"
                    )
        absent = d.get("expect_not_in")
        if isinstance(absent, dict):
            for section, keys in absent.items():
                ids = parsed.ids_in(section)
                for key in keys:
                    if self.refs[key].fact_id in ids:
                        problems.append(f"{key} must not be in the '{section}' section")
        elif absent:
            for key in absent:
                ref = self.refs[key]
                if (ref.fact_id and ref.fact_id in text) or ref.text in text:
                    problems.append(f"{key} must not appear in the brief, but it does")
        if "expect_contains" in d:
            for needle in d["expect_contains"]:
                if str(needle) not in text:
                    problems.append(f"expected brief to contain {needle!r}")
        for p in problems:
            self.fail(step, f"brief for {actor.business}/{actor.agent}: {p}")
        self.log.append(
            f"  brief as {actor.agent}: {result.tokens} tokens, {len(parsed.lines)} fact lines, "
            f"{parsed.pending} pending"
        )
        self.records.append(
            CheckRecord(
                scenario=self.scenario.id,
                kind="brief",
                label=f"{actor.business}/{actor.agent}",
                items=items,
                leaked=leaked,
                tokens=result.tokens,
                budget=budget,
            )
        )

    def _named(self, ids: list[str]) -> str:
        return ", ".join(self.name_of(i) for i in ids) or "nothing"


NEEDS_EMBEDDINGS_NOTE = (
    "needs an embedding model: skipped (run `python -m evals --embeddings local` to include it)"
)


def run_scenario(
    scenario: Scenario,
    home: Path,
    driver_factory: DriverFactory = default_driver_factory,
    *,
    honor_needs: bool = True,
) -> ScenarioResult:
    """Run one scenario in `home` with the clock frozen at `FROZEN_START`.

    A scenario with `needs = "embeddings"` is skipped when the driver has no embedding
    model, unless `honor_needs` is false (used to prove that it does depend on one).
    """
    timeutil.set_now(FROZEN_START)
    driver = driver_factory(home, scenario)
    with_model = bool(getattr(driver, "embeddings_enabled", False))
    xfail_reason = scenario.xfail or (scenario.xfail_embeddings if with_model else None)
    if xfail_reason is None and scenario.suite == "paraphrase" and not with_model:
        xfail_reason = "paraphrase suite (measures what semantic embeddings add)"
    if (
        honor_needs
        and scenario.needs == "embeddings"
        and not getattr(driver, "embeddings_enabled", False)
    ):
        driver.close()
        timeutil.set_now(None)
        return ScenarioResult(scenario, SKIP, notes=[NEEDS_EMBEDDINGS_NOTE])
    run = _Run(scenario, driver)
    try:
        for step in scenario.steps:
            try:
                run.run(step)
            except _Stop as stop:
                run.fail(step, str(stop))
                break
            except Exception as exc:  # a failed scenario must not end the whole run
                run.fail(step, f"unexpected {type(exc).__name__}: {exc}")
                break
    finally:
        driver.close()
        timeutil.set_now(None)

    if run.failures:
        status = XFAIL if xfail_reason else FAIL
    elif run.skipped:
        status = SKIP
    else:
        status = XPASS if xfail_reason else PASS
    return ScenarioResult(
        scenario, status, run.failures, run.notes, run.records, run.log, xfail_reason
    )


def _run_scenario_worker(
    scenario: Scenario,
    home: Path,
    tmp_root: str,
    driver_factory: DriverFactory,
) -> tuple[ScenarioResult, list[str]]:
    """Execute one scenario inside a worker process under its own `NetworkGuard`."""
    previous = os.environ.get("INGATAN_HOME")
    os.environ["INGATAN_HOME"] = tmp_root
    try:
        with NetworkGuard() as guard:
            result = run_scenario(scenario, home, driver_factory)
        return result, list(guard.attempts)
    finally:
        timeutil.set_now(None)
        if previous is None:
            os.environ.pop("INGATAN_HOME", None)
        else:
            os.environ["INGATAN_HOME"] = previous


def _can_parallelize(driver_factory: DriverFactory) -> bool:
    import pickle

    try:
        pickle.dumps(driver_factory)
        return True
    except Exception:
        return False


def run_all(
    scenarios: list[Scenario],
    driver_factory: DriverFactory = default_driver_factory,
    *,
    on_result: Callable[[ScenarioResult], None] | None = None,
    jobs: int = 1,
) -> RunResult:
    """Run every scenario, each in its own data folder under one temporary INGATAN_HOME.

    The whole run happens under a `NetworkGuard`; its attempts are returned in the result.
    Pass `jobs > 1` (or `jobs = 0` for CPU count) to run scenarios across processes in
    parallel while preserving deterministic scenario ordering.
    """
    worker_count = (os.cpu_count() or 1) if jobs == 0 else max(1, jobs)
    results: list[ScenarioResult] = []
    attempts: list[str] = []
    previous = os.environ.get("INGATAN_HOME")
    with tempfile.TemporaryDirectory(prefix="ingatan-evals-", ignore_cleanup_errors=True) as tmp:
        os.environ["INGATAN_HOME"] = tmp
        try:
            if worker_count > 1 and len(scenarios) > 1 and _can_parallelize(driver_factory):
                max_workers = min(worker_count, len(scenarios))
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    futures = [
                        pool.submit(
                            _run_scenario_worker,
                            scenario,
                            Path(tmp) / scenario.id,
                            tmp,
                            driver_factory,
                        )
                        for scenario in scenarios
                    ]
                    for fut in futures:
                        result, worker_attempts = fut.result()
                        results.append(result)
                        attempts.extend(worker_attempts)
                        if on_result is not None:
                            on_result(result)
            else:
                with NetworkGuard() as guard:
                    for scenario in scenarios:
                        result = run_scenario(scenario, Path(tmp) / scenario.id, driver_factory)
                        results.append(result)
                        if on_result is not None:
                            on_result(result)
                attempts.extend(guard.attempts)
        finally:
            timeutil.set_now(None)
            if previous is None:
                os.environ.pop("INGATAN_HOME", None)
            else:
                os.environ["INGATAN_HOME"] = previous
    return RunResult(results, attempts)
