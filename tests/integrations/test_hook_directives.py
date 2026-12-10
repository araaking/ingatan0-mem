"""Chat directives in the UserPromptSubmit hook: an explicit "remember: ..." becomes a fact."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ingatan import audit, facts, search
from ingatan.integrations.claude_code import hooks
from ingatan.scope import Context, Scope, open_context, remember_project_choice

SESSION = "sess-directive"
DIRECTIVE = "Ingat ya, ongkir toko-a ke Bandung Rp 15.000 per paket"
STORED = "ongkir toko-a ke Bandung Rp 15.000 per paket"


@pytest.fixture
def project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    config = folder / ".ingatan.toml"
    config.write_text('business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    remember_project_choice(ingatan_home, config, business="tokoku", agent="claude-code")
    return folder


def run_hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    payload: dict[str, Any],
    **kwargs: str,
) -> str:
    data = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
    assert hooks.run(event, **kwargs) == 0
    return capsys.readouterr().out


def fact_rows(home: Path, agent: str = "claude-code") -> list[sqlite3.Row]:
    with open_context(Scope("tokoku", agent, home)) as ctx:
        return ctx.business.execute("SELECT * FROM facts ORDER BY seq").fetchall()


def proposal_rows(home: Path) -> list[sqlite3.Row]:
    with open_context(Scope("tokoku", "claude-code", home)) as ctx:
        return ctx.business.execute("SELECT * FROM proposals").fetchall()


def context_of(out: str) -> str:
    return json.loads(out)["hookSpecificOutput"]["additionalContext"]


def test_directive_prompt_saves_a_stable_business_fact_and_tells_the_agent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)

    [row] = fact_rows(ingatan_home)
    assert row["text"] == STORED
    assert (row["tier"], row["kind"], row["agent"]) == ("business", "stable", "claude-code")
    assert json.loads(row["source"])["agent"] == "claude-code"
    # The prompt itself is still kept for Stop, as before.
    assert (ingatan_home / "pending" / f"{SESSION}.json").is_file()

    parsed = json.loads(out)
    assert parsed["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    note = context_of(out)
    assert note.startswith("<ingatan-context>\n") and note.endswith("\n</ingatan-context>")
    assert f"business fact ({row['id']})" in note
    assert "ingatan undo " in note
    assert STORED not in note  # ids and commands only
    assert not (ingatan_home / hooks.ERROR_LOG_NAME).exists()

    # The same directive again is a repeat, not a second fact.
    out_again = run_hook(monkeypatch, capsys, "user-prompt", payload)
    assert len(fact_rows(ingatan_home)) == 1
    assert "already had this" in context_of(out_again)


def test_directive_write_is_audited_and_undo_removes_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    [row] = fact_rows(ingatan_home)
    fact_id = str(row["id"])
    with open_context(Scope("tokoku", "claude-code", ingatan_home)) as ctx:
        [entry] = [e for e in audit.entries(ctx, fact_id=fact_id) if e.op == "create"]
        assert f"ingatan undo {entry.id}" in context_of(out)
        assert {h.id for h in search.recall(ctx, "ongkir Bandung", touch=False).facts} == {fact_id}
        audit.undo(ctx, entry.id)
        assert search.recall(ctx, "ongkir Bandung", touch=False).facts == []
        assert ctx.business.execute(
            "SELECT valid_to FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()[0]


@pytest.mark.parametrize(
    "prompt",
    [
        "ingat gak ongkir toko-a ke Bandung berapa?",
        "remember: what is the fee for toko-a?",
        "lupakan ongkir toko-a ke Bandung Rp 15.000",
        "remember: forget the old fee for toko-a, it changed",
        "jangan lupa cek ongkir toko-a ke Bandung hari ini",
    ],
)
def test_questions_and_forget_phrases_save_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
    ctx: Context,
    prompt: str,
) -> None:
    facts.remember(ctx, "Ongkir toko-a ke Bandung Rp 15.000 per paket.", tier="business")
    before = fact_rows(ingatan_home)
    out = run_hook(
        monkeypatch,
        capsys,
        "user-prompt",
        {"session_id": SESSION, "cwd": str(project), "prompt": prompt},
    )
    assert out == ""
    after = fact_rows(ingatan_home)
    assert [tuple(r) for r in after] == [tuple(r) for r in before]  # nothing new, nothing closed
    assert proposal_rows(ingatan_home) == []


def test_setting_off_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    monkeypatch.setenv("INGATAN_HOOK_DIRECTIVES", "0")
    assert run_hook(monkeypatch, capsys, "user-prompt", payload) == ""
    monkeypatch.delenv("INGATAN_HOOK_DIRECTIVES")
    (ingatan_home / "config.toml").write_text("[hooks]\ndirectives = false\n", encoding="utf-8")
    assert run_hook(monkeypatch, capsys, "user-prompt", payload) == ""
    assert fact_rows(ingatan_home) == []
    # The prompt is still stored for Stop.
    assert (ingatan_home / "pending" / f"{SESSION}.json").is_file()


def test_read_only_scope_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    fact_rows(ingatan_home)  # the database exists, as it would for a read-only user
    monkeypatch.setenv("INGATAN_READ_ONLY", "1")
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    assert run_hook(monkeypatch, capsys, "user-prompt", payload) == ""
    monkeypatch.delenv("INGATAN_READ_ONLY")
    assert fact_rows(ingatan_home) == []
    assert not (ingatan_home / hooks.ERROR_LOG_NAME).exists()

    scope = Scope("tokoku", "claude-code", ingatan_home, read_only=True)
    assert hooks._user_prompt({"session_id": SESSION, "prompt": DIRECTIVE}, scope) is None  # pyright: ignore[reportPrivateUsage]
    assert fact_rows(ingatan_home) == []


def test_require_approval_queues_a_proposal_and_saves_no_fact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    assert fact_rows(ingatan_home) == []
    [proposal] = proposal_rows(ingatan_home)
    assert proposal["status"] == "pending" and proposal["tier"] == "business"
    assert json.loads(proposal["payload"])["text"] == STORED
    note = context_of(out)
    assert f"proposed this as a business fact ({proposal['id']})" in note
    assert f"ingatan proposals approve {proposal['id']}" in note
    with open_context(Scope("tokoku", "claude-code", ingatan_home)) as ctx:
        assert [e.op for e in audit.entries(ctx, fact_id=str(proposal["id"]))] == ["propose"]

    # Asked again while it waits: nothing new is queued.
    out_again = run_hook(monkeypatch, capsys, "user-prompt", payload)
    assert len(proposal_rows(ingatan_home)) == 1
    assert "already waiting" in context_of(out_again)


def test_rule_style_directive_is_stored_in_category_rule(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    prompt = "From now on reply to Budi in Indonesian."
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": prompt}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    [row] = fact_rows(ingatan_home)
    assert row["text"] == "From now on reply to Budi in Indonesian"
    assert (row["category"], row["tier"]) == ("rule", "business")
    assert f"business fact ({row['id']})" in context_of(out)


def test_remember_style_directive_keeps_category_fact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    run_hook(monkeypatch, capsys, "user-prompt", payload)
    [row] = fact_rows(ingatan_home)
    assert row["category"] == "fact"


def test_tentative_directive_is_queued_even_without_require_approval(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    prompt = "always use sync_report.py for the weekly report"
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": prompt}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    assert fact_rows(ingatan_home) == []
    [proposal] = proposal_rows(ingatan_home)
    assert proposal["status"] == "pending" and proposal["tier"] == "business"
    assert (
        json.loads(proposal["payload"])["text"] == "Always use sync_report.py for the weekly report"
    )
    assert f"ingatan proposals approve {proposal['id']}" in context_of(out)
    assert not (ingatan_home / hooks.ERROR_LOG_NAME).exists()


def test_polite_rule_is_saved_directly_without_require_approval(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {
        "session_id": SESSION,
        "cwd": str(project),
        "prompt": "please always answer in English",
    }
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    [row] = fact_rows(ingatan_home)
    assert (row["text"], row["category"]) == ("Always answer in English", "rule")
    assert proposal_rows(ingatan_home) == []
    assert "ingatan undo " in context_of(out)


def test_a_secret_is_never_saved(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    prompt = "remember: the admin password=Rahasia123 for toko-a"
    out = run_hook(
        monkeypatch,
        capsys,
        "user-prompt",
        {"session_id": SESSION, "cwd": str(project), "prompt": prompt},
    )
    assert fact_rows(ingatan_home) == []
    assert "secret" in context_of(out)
    assert "Rahasia123" not in out


def test_codex_output_shape(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": "codex-1", "turn_id": "t-1", "cwd": str(project), "prompt": DIRECTIVE}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload, harness="codex", agent="codex")
    [row] = fact_rows(ingatan_home, agent="codex")
    assert row["agent"] == "codex" and row["tier"] == "business"
    parsed = json.loads(out)
    assert set(parsed) == {"hookSpecificOutput"}
    assert parsed["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert row["id"] in parsed["hookSpecificOutput"]["additionalContext"]


def test_antigravity_output_shape_and_early_return(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    base = {"conversationId": "agy-1", "cwd": str(project), "lastUserInput": DIRECTIVE}
    # A later invocation of the same turn takes the early return: nothing is saved.
    later = run_hook(
        monkeypatch,
        capsys,
        "pre-invocation",
        {**base, "invocationNum": 1},
        harness="antigravity",
        agent="antigravity",
    )
    assert json.loads(later) == {"injectSteps": [], "terminationBehavior": ""}
    assert fact_rows(ingatan_home, agent="antigravity") == []

    out = run_hook(
        monkeypatch,
        capsys,
        "pre-invocation",
        {**base, "invocationNum": 0},
        harness="antigravity",
        agent="antigravity",
    )
    [row] = fact_rows(ingatan_home, agent="antigravity")
    parsed = json.loads(out)
    assert set(parsed) == {"injectSteps", "terminationBehavior"}
    assert parsed["terminationBehavior"] == ""
    [step] = parsed["injectSteps"]
    assert row["id"] in step["systemMessage"]["systemMessage"]


def test_failure_inside_remember_does_not_break_the_hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(facts, "remember", broken)
    payload = {"session_id": SESSION, "cwd": str(project), "prompt": DIRECTIVE}
    out = run_hook(monkeypatch, capsys, "user-prompt", payload)
    assert out == ""
    assert (ingatan_home / "pending" / f"{SESSION}.json").is_file()
    log = (ingatan_home / hooks.ERROR_LOG_NAME).read_text(encoding="utf-8")
    assert "hook directive: OperationalError: database is locked" in log

    # The same failure for Antigravity still answers with the shape it expects.
    agy = {"conversationId": "agy-2", "cwd": str(project), "lastUserInput": DIRECTIVE}
    out_agy = run_hook(
        monkeypatch, capsys, "pre-invocation", agy, harness="antigravity", agent="antigravity"
    )
    assert json.loads(out_agy) == {"injectSteps": [], "terminationBehavior": ""}


def test_directive_note_and_recall_injection_share_one_output(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, inject_recall=True)
    with open_context(scope) as ctx:
        older = facts.remember(
            ctx, "Kurir toko-a untuk pengiriman ke Bandung adalah JNE.", tier="business"
        )
    prompt = "catat: kurir toko-a untuk pengiriman ke Bandung ganti ke SiCepat"
    out = hooks._user_prompt({"session_id": SESSION, "prompt": prompt}, scope)  # pyright: ignore[reportPrivateUsage]
    assert out is not None
    text = context_of(out)
    with open_context(scope) as ctx:
        [new_id] = [
            str(r["id"])
            for r in ctx.business.execute("SELECT id FROM facts WHERE id != ?", (older.fact_id,))
        ]
    assert f"business fact ({new_id})" in text
    assert hooks._INJECT_HEADER in text  # pyright: ignore[reportPrivateUsage]
    assert f"[{older.fact_id}]" in text
    assert f"[{new_id}]" not in text  # the agent was just told about it: not injected again
    assert new_id in hooks._load_served(scope, SESSION)  # pyright: ignore[reportPrivateUsage]


def test_inject_recall_failure_keeps_the_directive_note(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("recall broke")

    monkeypatch.setattr(hooks, "_inject_recall_for_prompt", broken)
    scope = replace(Scope("tokoku", "claude-a", ingatan_home), inject_recall=True)
    out = hooks._user_prompt({"session_id": SESSION, "prompt": DIRECTIVE}, scope)  # pyright: ignore[reportPrivateUsage]
    assert out is not None and "business fact (f_" in context_of(out)
    assert "hook inject-recall: RuntimeError" in (ingatan_home / hooks.ERROR_LOG_NAME).read_text(
        encoding="utf-8"
    )
