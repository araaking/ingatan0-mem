from __future__ import annotations

import itertools
import json
import sqlite3
import sys
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import ingatan.scope
from ingatan import timeutil
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context

DEFAULT_BUSINESS = "tokoku"
DEFAULT_AGENT = "claude-code"
FROZEN_START = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)

MakeContext = Callable[..., Context]

_find_config = ingatan.scope.find_config


@pytest.fixture(scope="session", autouse=True)
def _no_project_file_of_this_machine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """The search for `.ingatan.toml` goes up to the root of the disk. A developer who keeps
    one in their home folder, and temp files below it, must not see tests fail for it."""
    base = tmp_path_factory.getbasetemp().resolve()

    def find_config(start: Path | None = None) -> Path | None:
        found = _find_config(start)
        inside = (
            found is None or found.is_relative_to(base) or not base.is_relative_to(found.parent)
        )
        return found if inside else None

    with pytest.MonkeyPatch.context() as patch:
        for module in [m for name, m in sys.modules.items() if name.startswith("ingatan")]:
            if getattr(module, "find_config", None) is _find_config:
                patch.setattr(module, "find_config", find_config)
        yield


@pytest.fixture(autouse=True)
def ingatan_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own data folder; the real ~/.ingatan is never touched."""
    home = tmp_path / "ingatan-home"
    monkeypatch.setenv("INGATAN_HOME", str(home))
    monkeypatch.delenv("INGATAN_BUSINESS", raising=False)
    monkeypatch.delenv("INGATAN_AGENT", raising=False)
    # Keep tests fast, offline, and deterministic unless a test explicitly enables embeddings.
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "none")
    # A hook run in this process that passes its deadline ends the process, test worker
    # included. On a slow machine that must not happen by chance.
    monkeypatch.setenv("INGATAN_HOOK_DEADLINE_MS", "10000")
    # Belt and braces: even a bug that falls back to `~` stays inside tmp_path.
    fake_user = tmp_path / "user-home"
    fake_user.mkdir()
    monkeypatch.setenv("HOME", str(fake_user))
    monkeypatch.setenv("USERPROFILE", str(fake_user))
    # And no stray .ingatan.toml is found from the working folder.
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return home


@pytest.fixture(autouse=True)
def _reset_clock() -> Iterator[None]:
    """Never leak a frozen clock across tests (especially under parallel xdist workers)."""
    try:
        yield
    finally:
        timeutil.set_now(None)


@pytest.fixture
def make_ctx(ingatan_home: Path) -> Iterator[MakeContext]:
    """Open a context in the shared test home for any agent and business.

    Contexts opened for the same business share one file, so two agents (or two
    businesses) can be exercised side by side. All are closed after the test.
    """
    opened: list[Context] = []

    def factory(
        agent: str = DEFAULT_AGENT,
        business: str = DEFAULT_BUSINESS,
        token_budget: int = 1000,
        require_approval: bool = False,
        embeddings: EmbeddingConfig | None = None,
    ) -> Context:
        ctx = open_context(
            Scope(
                business=business,
                agent=agent,
                home=ingatan_home,
                token_budget=token_budget,
                require_approval=require_approval,
                embeddings=embeddings
                if embeddings is not None
                else EmbeddingConfig(provider="none"),
            )
        )
        opened.append(ctx)
        return ctx

    yield factory
    for ctx in opened:
        ctx.close()


@pytest.fixture
def ctx(make_ctx: MakeContext) -> Context:
    """Business "tokoku", agent "claude-code"."""
    return make_ctx()


@pytest.fixture
def approval_ctx(make_ctx: MakeContext) -> Context:
    """Business "tokoku", agent "claude-code", with opt-in proposal approval mode enabled."""
    return make_ctx(require_approval=True)


class FrozenClock:
    def set(self, when: datetime) -> None:
        timeutil.set_now(when)

    def advance(self, **delta: float) -> None:
        timeutil.set_now(timeutil.now() + timedelta(**delta))


@pytest.fixture
def frozen_clock() -> Iterator[FrozenClock]:
    """Clock frozen at 2026-11-11T09:00:00Z. Always unfrozen afterwards."""
    timeutil.set_now(FROZEN_START)
    try:
        yield FrozenClock()
    finally:
        timeutil.set_now(None)


InsertFact = Callable[..., str]


@pytest.fixture
def insert_fact() -> InsertFact:
    """Insert a fact row with plain SQL (no facts module yet). Returns its id."""
    counter = itertools.count(1)

    def insert(conn: sqlite3.Connection, **fields: object) -> str:
        n = next(counter)
        row: dict[str, object] = {
            "id": f"f_{n:012x}",
            "text": f"fact number {n}",
            "entities": [],
            "keywords": [],
            "tier": "agent",
            "agent": DEFAULT_AGENT,
            "kind": "stable",
            "valid_from": "2026-11-11T09:00:00Z",
            "source": {"agent": DEFAULT_AGENT, "date": "2026-11-11"},
            "created_at": "2026-11-11T09:00:00Z",
        }
        row.update(fields)
        for key in ("entities", "keywords", "source"):
            if not isinstance(row[key], str):
                row[key] = json.dumps(row[key], ensure_ascii=False)
        names = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        conn.execute(f"INSERT INTO facts ({names}) VALUES ({marks})", row)
        return str(row["id"])

    return insert
