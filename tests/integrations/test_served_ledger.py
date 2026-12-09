"""The per-session ledger of facts already shown keeps the most recently shown ids."""

from __future__ import annotations

import json
from pathlib import Path

from ingatan.integrations.claude_code import hooks
from ingatan.scope import Scope

SESSION = "sess-ledger"


def test_cap_drops_the_oldest_ids_not_the_alphabetically_last(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    first = [f"f_{i:04d}" for i in range(hooks.SERVED_MAX)]
    hooks._save_served(scope, SESSION, first)  # pyright: ignore[reportPrivateUsage]
    # Shown last, and last in sort order too: a sorted cap would drop it at once.
    hooks._save_served(scope, SESSION, ["f_zzzz"])  # pyright: ignore[reportPrivateUsage]

    served = hooks._load_served(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    assert len(served) == hooks.SERVED_MAX
    assert served[-1] == "f_zzzz"
    assert "f_0000" not in served  # the one shown longest ago went
    assert served[0] == "f_0001"


def test_showing_an_id_again_makes_it_recent(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    hooks._save_served(scope, SESSION, ["f_a", "f_b", "f_c"])  # pyright: ignore[reportPrivateUsage]
    hooks._save_served(scope, SESSION, ["f_a"])  # pyright: ignore[reportPrivateUsage]
    assert hooks._load_served(scope, SESSION) == ["f_b", "f_c", "f_a"]  # pyright: ignore[reportPrivateUsage]
    hooks._save_served(scope, SESSION, [])  # pyright: ignore[reportPrivateUsage]
    assert hooks._load_served(scope, SESSION) == ["f_b", "f_c", "f_a"]  # pyright: ignore[reportPrivateUsage]


def test_an_old_sorted_ledger_still_loads_and_grows(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    path = hooks._served_path(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    path.parent.mkdir(parents=True, exist_ok=True)
    old = sorted(f"f_{i:04d}" for i in range(hooks.SERVED_MAX))
    path.write_text(json.dumps(old), encoding="utf-8")

    assert hooks._load_served(scope, SESSION) == old  # pyright: ignore[reportPrivateUsage]
    hooks._save_served(scope, SESSION, ["f_zzzz"])  # pyright: ignore[reportPrivateUsage]
    served = hooks._load_served(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    assert served == [*old[1:], "f_zzzz"]


def test_a_broken_ledger_loads_as_empty(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    path = hooks._served_path(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"not": "a list"}', encoding="utf-8")
    assert hooks._load_served(scope, SESSION) == []  # pyright: ignore[reportPrivateUsage]
    path.write_text('["f_1", 7, null, "f_1", "f_2"]', encoding="utf-8")
    assert hooks._load_served(scope, SESSION) == ["f_1", "f_2"]  # pyright: ignore[reportPrivateUsage]
