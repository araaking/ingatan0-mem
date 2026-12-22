"""T-26: `ingatan doctor` fails the right check and exits non-zero."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import db, facts
from ingatan.cli import doctor as doctor_module
from ingatan.scope import Context

Invoke = Callable[..., Result]


def statuses(output: str) -> dict[str, str]:
    """Check name -> pass / FAIL / skip, from the `[status] name: detail` lines."""
    found = re.findall(r"^\[(pass|FAIL|skip)\] ([^:]+):", output, re.MULTILINE)
    return {name: status for status, name in found}


@pytest.fixture
def healthy(invoke: Invoke, ingatan_home: Path) -> Path:
    assert invoke("init", "--business", "tokoku", "--agent", "claude-code").exit_code == 0
    return ingatan_home


def test_a_healthy_setup_passes_every_check_and_exits_zero(invoke: Invoke, healthy: Path) -> None:
    result = invoke("doctor")
    assert result.exit_code == 0, result.output
    found = statuses(result.stdout)
    assert set(found.values()) == {"pass"}
    assert set(found) == {
        "python",
        "fts5",
        "trigram",
        "fts secure-delete",
        "config",
        "embeddings",
        "database tokoku",
        "database global",
        "data folder",
        "tokens",
        "capture",
    }
    assert "0 HTTP access token(s)" in result.stdout
    assert "All checks passed." in result.stdout


def test_doctor_shows_the_resolved_config_and_which_source_won(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_only = invoke("doctor").stdout
    assert "business: tokoku (from " in file_only and ".ingatan.toml" in file_only
    assert f"data folder: {healthy}" in file_only and "token budget: 1000" in file_only
    assert "episode share: 0.2 of the brief" in file_only
    monkeypatch.setenv("INGATAN_AGENT", "hermes")
    mixed = invoke("doctor").stdout
    assert "agent: hermes (from environment variable INGATAN_AGENT)" in mixed
    assert "business: tokoku (from " in mixed and ".ingatan.toml" in mixed


def test_doctor_without_any_config_reports_clearly_and_still_runs_the_other_checks(
    invoke: Invoke, ingatan_home: Path
) -> None:
    result = invoke("doctor")
    assert result.exit_code == 1
    found = statuses(result.stdout)
    assert found["config"] == "FAIL" and found["python"] == "pass" and found["fts5"] == "pass"
    assert found["database business"] == "skip" and found["database global"] == "FAIL"
    assert "No business name is set" in result.stdout
    assert "config file: none found" in result.stdout
    assert "business: not set" in result.stdout and "Traceback" not in result.output
    assert "check(s) failed" in result.stdout


def test_a_broken_config_fails_the_config_check_only(invoke: Invoke, healthy: Path) -> None:
    (Path.cwd() / ".ingatan.toml").write_text("business = [", encoding="utf-8")
    result = invoke("doctor")
    assert result.exit_code == 1
    found = statuses(result.stdout)
    assert found["config"] == "FAIL" and "not valid TOML" in result.stdout
    assert found["fts5"] == found["trigram"] == found["database global"] == "pass"


def test_an_invalid_business_name_fails_the_config_check(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "Toko Ku")
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1 and found["config"] == "FAIL"
    assert "Invalid business name" in result.stdout
    assert found["database business"] == "skip"


def test_an_old_schema_fails_the_database_checks(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "LATEST_VERSION", db.LATEST_VERSION + 1)  # the code is ahead
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1
    assert found["database tokoku"] == found["database global"] == "FAIL"
    assert found["config"] == "pass" and found["fts5"] == "pass"
    assert f"schema version {db.LATEST_VERSION - 1}, the code expects {db.LATEST_VERSION}" in (
        result.stdout
    )


def test_a_database_newer_than_the_code_fails_its_check(invoke: Invoke, healthy: Path) -> None:
    raw = sqlite3.connect(str(healthy / "tokoku.db"))
    raw.execute(f"PRAGMA user_version = {db.LATEST_VERSION + 5}")
    raw.close()
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1
    assert found["database tokoku"] == "FAIL" and found["database global"] == "pass"
    assert "newer than this Ingatan" in result.stdout


def test_a_missing_database_file_fails_with_a_hint_to_run_init(
    invoke: Invoke, healthy: Path
) -> None:
    for leftover in [*healthy.glob("global.db*"), healthy / ".global.db.init"]:
        leftover.unlink()  # never initialised: no marker says it held a memory
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1 and found["database global"] == "FAIL"
    assert "ingatan init" in result.stdout and found["database tokoku"] == "pass"


def test_a_file_that_is_not_a_database_fails_without_a_traceback(
    invoke: Invoke, healthy: Path
) -> None:
    (healthy / "tokoku.db").write_bytes(b"this is not an sqlite file at all" * 20)
    for leftover in healthy.glob("tokoku.db-*"):
        leftover.unlink()
    result = invoke("doctor")
    assert result.exit_code == 1 and statuses(result.stdout)["database tokoku"] == "FAIL"
    assert "Traceback" not in result.output


class LimitedSqlite:
    """A scratch connection that refuses statements mentioning a missing feature."""

    def __init__(self, missing: str) -> None:
        self.real = sqlite3.connect(":memory:")
        self.missing = missing

    def execute(self, sql: str, *args: Any) -> Any:
        if self.missing in sql:
            raise sqlite3.OperationalError(f"no such tokenizer: {self.missing}")
        return self.real.execute(sql, *args)

    def close(self) -> None:
        self.real.close()


def test_a_missing_tokenizer_fails_the_trigram_check_and_exits_non_zero(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor_module, "_sqlite_probe", lambda: LimitedSqlite("trigram"))
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1
    assert found["trigram"] == "FAIL" and "no such tokenizer: trigram" in result.stdout
    assert found["fts5"] == "pass" and found["fts secure-delete"] == "pass"
    assert found["database tokoku"] == "pass"


def test_missing_fts5_fails_the_fts5_check(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor_module, "_sqlite_probe", lambda: LimitedSqlite("fts5"))
    found = statuses(invoke("doctor").stdout)
    assert found["fts5"] == found["trigram"] == found["fts secure-delete"] == "FAIL"


def test_missing_secure_delete_fails_its_own_check(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor_module, "_sqlite_probe", lambda: LimitedSqlite("secure-delete"))
    result = invoke("doctor")
    found = statuses(result.stdout)
    assert result.exit_code == 1 and found["fts secure-delete"] == "FAIL"
    assert found["fts5"] == found["trigram"] == "pass"


def test_an_old_python_fails_the_python_check(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor_module, "MIN_PYTHON", (99, 0))
    result = invoke("doctor")
    assert result.exit_code == 1 and statuses(result.stdout)["python"] == "FAIL"


def test_a_data_folder_that_cannot_be_written_fails_its_check(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(**_: Any) -> Any:
        raise PermissionError("read-only folder")

    monkeypatch.setattr(doctor_module.tempfile, "NamedTemporaryFile", refuse)
    result = invoke("doctor")
    assert result.exit_code == 1 and statuses(result.stdout)["data folder"] == "FAIL"
    assert "read-only folder" in result.stdout


def test_doctor_does_not_create_files_or_migrate(
    invoke: Invoke, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    result = invoke("doctor")
    assert result.exit_code == 1  # the databases do not exist yet
    assert not ingatan_home.exists()


# ---- embeddings ----------------------------------------------------------------------


def test_doctor_says_embeddings_are_off_by_default(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INGATAN_EMBED_PROVIDER", raising=False)
    result = invoke("doctor")
    assert result.exit_code == 0, result.output
    assert "[pass] embeddings: none (FTS5 only)" in result.stdout


def test_doctor_names_the_command_that_fixes_a_missing_local_model(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.search import local

    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.setattr(local, "missing_packages", lambda: [])
    for args in (("doctor",), ("doctor", "--no-probe-embeddings")):
        result = invoke(*args)
        assert result.exit_code == 1, result.output
        assert statuses(result.stdout)["embeddings"] == "FAIL"
        assert "ingatan embeddings pull" in result.stdout
        assert "fall back to FTS5 only" in result.stdout
    # Nothing was downloaded or created by looking.
    assert not (healthy / "models").exists()

    monkeypatch.setattr(local, "missing_packages", lambda: ["onnxruntime", "sentencepiece"])
    for args in (("doctor",), ("doctor", "--no-probe-embeddings")):
        result = invoke(*args)
        assert result.exit_code == 1
        # A command that works from a checkout and from an installed tool alike.
        assert local.INSTALL_HINT in result.stdout
        assert "onnxruntime, sentencepiece" in result.stdout

    monkeypatch.setenv("INGATAN_EMBED_MODEL", "not/a-model")
    result = invoke("doctor", "--no-probe-embeddings")
    assert result.exit_code == 1
    assert "Unknown local embedding model" in result.stdout


def _add_fact(
    home: Path,
    fact_id: str,
    *,
    tier: str = "business",
    agent: str = "claude-code",
    closed: bool = False,
    vector_of: str | None = None,
) -> None:
    """Write one fact row (and optionally a vector) straight into tokoku.db."""
    conn = sqlite3.connect(str(home / "tokoku.db"), isolation_level=None)
    try:
        conn.execute(
            "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, "
            "valid_to, source, created_at) VALUES (?, ?, '[]', '[]', ?, ?, 'stable', "
            "'2020-01-01T00:00:00Z', ?, '{}', '2020-01-01T00:00:00Z')",
            (
                fact_id,
                f"Catatan {fact_id}.",
                tier,
                agent,
                "2020-02-01T00:00:00Z" if closed else None,
            ),
        )
        if vector_of is not None:
            conn.execute(
                "INSERT INTO fact_embeddings (fact_id, model, dims, vec, updated_at) "
                "VALUES (?, ?, 1, ?, '2020-01-01T00:00:00Z')",
                (fact_id, vector_of, b"\x00\x00\x80\x3f"),
            )
    finally:
        conn.close()


def test_doctor_counts_only_the_vectors_a_reindex_would_write(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = "xenova/multilingual-e5-small"
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.setattr(doctor_module, "_local_setup_problem", lambda emb: None)

    def notes() -> str:
        result = invoke("doctor", "--no-probe-embeddings")
        assert result.exit_code == 0, result.output
        return result.stdout

    assert "have no vector" not in notes()  # an empty store has nothing to index

    _add_fact(healthy, "f_done", vector_of=current)
    _add_fact(healthy, "f_new")
    _add_fact(healthy, "f_switched", vector_of="some/older-model")
    _add_fact(healthy, "f_mine", tier="agent")
    # Closed facts are never searched and never reindexed, whatever vector they still hold.
    _add_fact(healthy, "f_closed_bare", closed=True)
    _add_fact(healthy, "f_closed_old", closed=True, vector_of="some/older-model")
    out = notes()
    assert "3 of 4 valid fact(s) have no vector for this model" in out
    assert "(1 of them have one from another model)" in out
    assert "Run `ingatan reindex`" in out
    assert "other agents" not in out

    # Another agent's private facts are out of reach of a reindex as this agent: they are
    # reported on their own line, with the command that does reach them.
    _add_fact(healthy, "f_theirs", tier="agent", agent="hermes")
    _add_fact(healthy, "f_theirs_done", tier="agent", agent="hermes", vector_of=current)
    out = notes()
    assert "3 of 4 valid fact(s) have no vector for this model" in out
    assert "1 private fact(s) of other agents have no vector either" in out
    assert "ingatan reindex --agent NAME" in out

    # Seen as that agent, the same row is its own and is counted in the first line.
    monkeypatch.setenv("INGATAN_AGENT", "hermes")
    out = notes()
    assert "3 of 5 valid fact(s) have no vector for this model" in out
    assert "1 private fact(s) of other agents have no vector either" in out  # f_mine


def test_doctor_says_the_server_fills_missing_vectors_when_defer_is_on(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.setenv("INGATAN_EMBED_DEFER", "1")
    monkeypatch.setattr(doctor_module, "_local_setup_problem", lambda emb: None)
    _add_fact(healthy, "f_new")
    result = invoke("doctor", "--no-probe-embeddings")
    assert result.exit_code == 0, result.output
    assert "1 of 1 valid fact(s) have no vector for this model" in result.stdout
    assert "the server embeds them in the background" in result.stdout
    assert "defer: on" in result.stdout


def test_doctor_sends_vectors_of_another_model_to_reindex_even_with_defer_on(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.setenv("INGATAN_EMBED_DEFER", "1")
    monkeypatch.setattr(doctor_module, "_local_setup_problem", lambda emb: None)

    def notes() -> str:
        result = invoke("doctor", "--no-probe-embeddings")
        assert result.exit_code == 0, result.output
        return " ".join(result.stdout.split())

    # The server never replaces a vector of another model: with only such facts, it does
    # nothing, and the note must not promise otherwise.
    _add_fact(healthy, "f_switched", vector_of="some/older-model")
    out = notes()
    assert "1 of 1 valid fact(s) have no vector for this model" in out
    assert "in the background" not in out.replace("never replaced in the background", "")
    assert "never replaced in the background" in out
    assert "run `ingatan reindex`" in out

    _add_fact(healthy, "f_new")
    out = notes()
    assert "2 of 2 valid fact(s) have no vector for this model" in out
    assert "the server embeds the facts without any vector (1) in the background" in out
    assert "A vector of another model (1) is never replaced that way: run `ingatan reindex`" in out


def test_doctor_reports_the_shared_model_process(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    import json
    import threading
    import time

    from ingatan.search import shared

    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.setattr(doctor_module, "_local_setup_problem", lambda emb: None)

    def line() -> str:
        result = invoke("doctor", "--no-probe-embeddings")
        assert result.exit_code == 0, result.output
        return next((ln for ln in result.stdout.splitlines() if "shared model process" in ln), "")

    assert line() == ""  # not asked for: nothing to report

    monkeypatch.setenv("INGATAN_EMBED_SHARED", "1")
    assert "not running" in line()

    state = ingatan_home / "run" / "embed.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"v": 1, "pid": 1, "port": 9, "token": "00" * 32}))
    assert "does not answer" in line()
    state.unlink()

    process = threading.Thread(target=shared.serve, kwargs={"idle_unload_seconds": 0}, daemon=True)
    process.start()
    try:
        deadline = time.monotonic() + 5
        while shared.status() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert f"running (pid {shared.status().pid}" in line()  # type: ignore[union-attr]
    finally:
        shared.stop()
        process.join(5)


def test_doctor_without_deep_does_not_run_hygiene(invoke: Invoke, cli_ctx: Context) -> None:
    facts.remember(cli_ctx, "Stok kopi menipis", keywords=["stok"], tier="business")
    result = invoke("doctor")
    assert result.exit_code == 0, result.output
    assert "hygiene" not in result.output


MakeContext = Callable[..., Context]


def test_doctor_deep_reports_overdue_and_tombstones(invoke: Invoke, cli_ctx: Context) -> None:
    saved = facts.remember(
        cli_ctx,
        "Stok kopi menipis",
        kind="volatile",
        review_after="2026-01-01T09:00:00Z",
        keywords=["stok"],
        tier="business",
    )
    assert saved.fact_id is not None
    facts.retract(cli_ctx, saved.fact_id, "Salah ketik", by_user=True)
    result = invoke("doctor", "--deep")
    assert result.exit_code == 0, result.output
    assert "hygiene" in result.output
    assert "overdue facts" in result.output
    assert "retracted tombstones" in result.output


def test_doctor_deep_skips_hygiene_when_config_is_missing_or_invalid(
    invoke: Invoke, ingatan_home: Path
) -> None:
    missing = invoke("doctor", "--deep")
    assert missing.exit_code == 1
    assert "Traceback" not in missing.output
    assert statuses(missing.stdout)["hygiene"] == "skip"
    assert "no valid config" in missing.stdout

    (Path.cwd() / ".ingatan.toml").write_text("business = [", encoding="utf-8")
    broken = invoke("doctor", "--deep")
    assert broken.exit_code == 1
    assert "Traceback" not in broken.output
    assert statuses(broken.stdout)["hygiene"] == "skip"


def test_doctor_deep_skips_hygiene_on_outdated_schema_without_migrating(
    invoke: Invoke, healthy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "LATEST_VERSION", db.LATEST_VERSION + 1)
    result = invoke("doctor", "--deep")
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    found = statuses(result.stdout)
    assert found["hygiene"] == "skip"
    assert "not at schema version" in result.stdout

    raw = sqlite3.connect(str(healthy / "tokoku.db"))
    try:
        assert raw.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION - 1
    finally:
        raw.close()


def test_doctor_deep_handles_hash_in_data_folder_and_stays_read_only(
    invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hash_home = tmp_path / "dir#1"
    monkeypatch.setenv("INGATAN_HOME", str(hash_home))
    assert invoke("init", "--business", "tokoku", "--agent", "claude-code").exit_code == 0

    toko_bytes_before = (hash_home / "tokoku.db").read_bytes()
    global_bytes_before = (hash_home / "global.db").read_bytes()

    calls: list[tuple[str, bool]] = []
    real_connect = doctor_module.sqlite3.connect

    def recording_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        calls.append((str(database), bool(kwargs.get("uri"))))
        return real_connect(database, *args, **kwargs)

    from ingatan.scope import resolve_scope

    scope = resolve_scope()
    with monkeypatch.context() as scoped:
        scoped.setattr(doctor_module.sqlite3, "connect", recording_connect)
        check = doctor_module._check_hygiene(scope, hash_home)
    assert check.status == "pass", check.detail
    assert len(calls) == 2
    assert all(uri and target.endswith("?mode=ro") and "%23" in target for target, uri in calls)

    result = invoke("doctor", "--deep")
    assert result.exit_code == 0, result.output
    assert statuses(result.stdout)["hygiene"] == "pass"
    assert not (tmp_path / "dir").exists()
    assert (hash_home / "tokoku.db").read_bytes() == toko_bytes_before
    assert (hash_home / "global.db").read_bytes() == global_bytes_before


def test_doctor_deep_closes_first_connection_if_second_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.scope import Scope, open_context

    scope = Scope(business="tokoku", agent="claude-code", home=tmp_path)
    with open_context(scope):
        pass

    opened: list[sqlite3.Connection] = []
    real_connect = doctor_module.sqlite3.connect

    def fail_second(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        if len(opened) == 1:
            raise sqlite3.OperationalError("simulated read error")
        conn = real_connect(database, *args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(doctor_module.sqlite3, "connect", fail_second)
    check = doctor_module._check_hygiene(scope, tmp_path)
    assert check.status == "skip"
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_gc_handles_errors_cleanly_and_skips_prompt_when_nothing_to_clean(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    missing = invoke("gc")
    assert missing.exit_code == 1
    assert "Traceback" not in missing.output
    assert "ingatan:" in missing.stderr

    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    clean = invoke("gc", "--business", "toko-a", "--agent", "claude-code", "--no-dry-run")
    assert clean.exit_code == 0, clean.output
    assert "Nothing to clean up." in clean.stdout

    whole = facts.remember(toko_a, "Gudang utama.", tier="global", entities=["gudang"])
    part = facts.remember(toko_a, "Rak gula.", tier="global")
    assert whole.fact_id and part.fact_id
    facts.link_facts(toko_a, part.fact_id, whole.fact_id, relation="part_of")
    facts.forget(toko_b, whole.fact_id, by_user=True)

    removed = invoke(
        "gc", "--business", "toko-a", "--agent", "claude-code", "--no-dry-run", "--yes"
    )
    assert removed.exit_code == 0, removed.output
    assert "Removed 1 orphan edge(s) and 0 orphan conflict(s)." in removed.stdout


def test_doctor_does_not_import_integrations_directly() -> None:
    """`integrations` sits after `cli` in the module layering; doctor reaches it lazily."""
    import ast

    tree = ast.parse(Path(doctor_module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("ingatan.integrations"), node.module
        elif isinstance(node, ast.Import):
            assert not any(a.name.startswith("ingatan.integrations") for a in node.names)
