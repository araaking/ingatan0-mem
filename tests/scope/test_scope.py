from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ingatan import db
from ingatan.errors import ConfigError, ValidationError
from ingatan.scope import (
    DEFAULT_EPISODE_SHARE,
    Context,
    Scope,
    data_home,
    db_path,
    find_fact,
    open_context,
    parse_embeddings,
    parse_llm,
    resolve_episode_share,
    resolve_scope,
    validate_agent,
    validate_business,
    visible_sql,
)

MakeContext = Callable[..., Context]
InsertFact = Callable[..., str]

TOML = 'business = "tokoku"\nagent = "claude-code"\n\n[brief]\ntoken_budget = 750\n'


# ---- names ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tokoku", "a", "toko-1_b", "0abc", "x" * 64])
def test_valid_names(name: str) -> None:
    assert validate_business(name) == name
    assert validate_agent(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Tokoku",
        "-toko",
        "_toko",
        "toko kopi",
        "toko/kopi",
        "..",
        "x" * 65,
        "tókó",
        # `$` in the pattern matched before a trailing newline, so these used to pass.
        "tokoku\n",
        "toko-a\n",
    ],
)
def test_invalid_names(name: str) -> None:
    with pytest.raises(ConfigError):
        validate_business(name)
    with pytest.raises(ConfigError):
        validate_agent(name)


def test_global_is_reserved_for_businesses_but_fine_for_agents() -> None:
    with pytest.raises(ConfigError, match="reserved"):
        validate_business("global")
    assert validate_agent("global") == "global"
    # "global\n" used to slip past both the pattern and the reserved-name check.
    with pytest.raises(ConfigError):
        validate_business("global\n")


@pytest.mark.parametrize("name", ["con", "prn", "aux", "nul", "com1", "com9", "lpt1", "lpt0"])
def test_windows_device_names_are_not_business_names(name: str, tmp_path: Path) -> None:
    # A business becomes `<name>.db`; on Windows `nul.db` and friends are devices.
    with pytest.raises(ConfigError, match="device"):
        validate_business(name)
    with pytest.raises(ConfigError):
        db_path(tmp_path, name)
    assert validate_agent(name) == name  # an agent name never becomes a file name
    assert validate_business(f"{name}-toko") == f"{name}-toko"


# ---- data home and paths ----------------------------------------------------------


def test_data_home_from_env_and_default(tmp_path: Path) -> None:
    assert data_home({"INGATAN_HOME": str(tmp_path / "x")}) == tmp_path / "x"
    assert data_home({}) == Path.home() / ".ingatan"
    assert data_home({"INGATAN_HOME": "  "}) == Path.home() / ".ingatan"


def test_data_home_uses_the_process_environment_by_default(ingatan_home: Path) -> None:
    assert data_home() == ingatan_home


def test_db_path(tmp_path: Path) -> None:
    assert db_path(tmp_path, "tokoku") == tmp_path / "tokoku.db"
    assert db_path(tmp_path, "global") == tmp_path / "global.db"
    with pytest.raises(ConfigError):
        db_path(tmp_path, "../evil")


# ---- config resolution ------------------------------------------------------------


def test_scope_from_config_file(tmp_path: Path) -> None:
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    scope = resolve_scope(tmp_path, env={"INGATAN_HOME": str(tmp_path / "h")})
    project = str(tmp_path.resolve())  # the folder that holds `.ingatan.toml`
    assert scope == Scope("tokoku", "claude-code", tmp_path / "h", 750, project_dir=project)


def test_config_file_is_found_in_a_parent_folder(tmp_path: Path) -> None:
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert resolve_scope(deep, env={}).business == "tokoku"


def test_nearest_config_wins(tmp_path: Path) -> None:
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / ".ingatan.toml").write_text('business = "other"\nagent = "x"\n', encoding="utf-8")
    assert resolve_scope(inner, env={}).business == "other"


def test_default_token_budget(tmp_path: Path) -> None:
    (tmp_path / ".ingatan.toml").write_text('business = "b"\nagent = "a"\n', encoding="utf-8")
    assert resolve_scope(tmp_path, env={}).token_budget == 1000


def test_environment_overrides_the_config_file(tmp_path: Path) -> None:
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    both = resolve_scope(tmp_path, env={"INGATAN_BUSINESS": "warung", "INGATAN_AGENT": "hermes"})
    assert (both.business, both.agent) == ("warung", "hermes")
    # Each variable overrides on its own.
    only_business = resolve_scope(tmp_path, env={"INGATAN_BUSINESS": "warung"})
    assert (only_business.business, only_business.agent) == ("warung", "claude-code")
    only_agent = resolve_scope(tmp_path, env={"INGATAN_AGENT": "hermes"})
    assert (only_agent.business, only_agent.agent) == ("tokoku", "hermes")


def test_environment_alone_is_enough(tmp_path: Path) -> None:
    scope = resolve_scope(tmp_path, env={"INGATAN_BUSINESS": "warung", "INGATAN_AGENT": "hermes"})
    assert (scope.business, scope.agent) == ("warung", "hermes")


def test_process_environment_is_used_when_env_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "warung")
    monkeypatch.setenv("INGATAN_AGENT", "hermes")
    assert resolve_scope(tmp_path).business == "warung"


@pytest.mark.parametrize(
    ("toml", "env", "missing"),
    [
        (None, {}, "business"),
        ('business = "tokoku"\n', {}, "agent"),
        ('agent = "claude-code"\n', {}, "business"),
        (None, {"INGATAN_BUSINESS": "tokoku"}, "agent"),
    ],
)
def test_missing_business_or_agent_names_both_ways_to_set_it(
    tmp_path: Path, toml: str | None, env: dict[str, str], missing: str
) -> None:
    if toml is not None:
        (tmp_path / ".ingatan.toml").write_text(toml, encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        resolve_scope(tmp_path, env=env)
    message = str(caught.value)
    assert missing in message
    assert ".ingatan.toml" in message
    assert f"INGATAN_{missing.upper()}" in message


def test_bad_names_and_bad_files_raise_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        resolve_scope(tmp_path, env={"INGATAN_BUSINESS": "Bad Name", "INGATAN_AGENT": "a"})
    with pytest.raises(ConfigError, match="reserved"):
        resolve_scope(tmp_path, env={"INGATAN_BUSINESS": "global", "INGATAN_AGENT": "a"})
    (tmp_path / ".ingatan.toml").write_text("business = [", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid TOML"):
        resolve_scope(tmp_path, env={})
    (tmp_path / ".ingatan.toml").write_text(
        'business = "b"\nagent = "a"\n[brief]\ntoken_budget = "lots"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="token_budget"):
        resolve_scope(tmp_path, env={})


# ---- context and files ------------------------------------------------------------


def test_open_context_creates_both_files_at_latest_version(
    make_ctx: MakeContext, ingatan_home: Path
) -> None:
    ctx = make_ctx()
    assert (ingatan_home / "tokoku.db").exists()
    assert (ingatan_home / "global.db").exists()
    for conn in (ctx.business, ctx.glob):
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION
    assert ctx.conn_for_tier("agent") is ctx.business
    assert ctx.conn_for_tier("business") is ctx.business
    assert ctx.conn_for_tier("global") is ctx.glob
    with pytest.raises(ValidationError):
        ctx.conn_for_tier("everyone")


def test_open_context_rejects_a_bad_scope(ingatan_home: Path) -> None:
    with pytest.raises(ConfigError):
        open_context(Scope("global", "a", ingatan_home))
    with pytest.raises(ConfigError):
        open_context(Scope("tokoku", "Bad Agent", ingatan_home))


def test_close_closes_both_connections(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    ctx.close()
    with pytest.raises(Exception, match="closed"):
        ctx.business.execute("SELECT 1")
    with pytest.raises(Exception, match="closed"):
        ctx.glob.execute("SELECT 1")
    ctx.close()  # closing twice is harmless


def test_two_businesses_use_different_files(
    make_ctx: MakeContext, ingatan_home: Path, insert_fact: InsertFact
) -> None:
    tokoku = make_ctx(business="tokoku")
    warung = make_ctx(business="warung")
    assert tokoku.business is not warung.business
    assert (ingatan_home / "tokoku.db").exists()
    assert (ingatan_home / "warung.db").exists()

    secret_id = insert_fact(tokoku.business, tier="business", text="harga rahasia tokoku")
    assert find_fact(tokoku, secret_id) is not None
    assert find_fact(warung, secret_id) is None
    assert warung.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    # The global file is shared by every business.
    global_id = insert_fact(tokoku.glob, tier="global", text="nama pemilik")
    assert find_fact(warung, global_id) is not None


# ---- visibility -------------------------------------------------------------------


def test_visible_sql_shapes() -> None:
    assert visible_sql(is_global=True) == "tier = 'global'"
    assert visible_sql(is_global=False, alias="f") == (
        "(f.tier = 'business' OR (f.tier = 'agent' AND f.agent = :agent))"
    )
    assert "owner = :agent" in visible_sql(is_global=False, owner_column="owner")


def test_agent_tier_rows_are_invisible_to_another_agent(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    alice = make_ctx(agent="alice")
    bob = make_ctx(agent="bob")
    mine = insert_fact(alice.business, tier="agent", agent="alice", text="catatan alice")
    shared = insert_fact(alice.business, tier="business", agent="alice", text="info bersama")

    def visible_ids(ctx: Context) -> set[str]:
        where = ctx.visible_sql(ctx.business)
        rows = ctx.business.execute(f"SELECT id FROM facts WHERE {where}", ctx.params)
        return {r[0] for r in rows}

    assert visible_ids(alice) == {mine, shared}
    assert visible_ids(bob) == {shared}

    assert find_fact(alice, mine) is not None
    assert find_fact(bob, mine) is None  # behaves exactly like a missing id
    assert find_fact(bob, "f_000000000999") is None
    found = find_fact(bob, shared)
    assert found is not None and found[1]["text"] == "info bersama"


def test_global_file_only_shows_global_tier(make_ctx: MakeContext, insert_fact: InsertFact) -> None:
    ctx = make_ctx()
    visible = insert_fact(ctx.glob, tier="global", text="visible")
    stray = insert_fact(ctx.glob, tier="agent", text="stray row that must not show")
    assert find_fact(ctx, visible) is not None
    assert find_fact(ctx, stray) is None


def test_find_fact_returns_the_connection_the_row_lives_in(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    ctx = make_ctx()
    local = insert_fact(ctx.business, tier="business")
    shared = insert_fact(ctx.glob, tier="global")
    found_local = find_fact(ctx, local)
    found_shared = find_fact(ctx, shared)
    assert found_local is not None and found_local[0] is ctx.business
    assert found_shared is not None and found_shared[0] is ctx.glob


# ---- embedding trust boundary (security) ------------------------------------------


def test_project_api_base_is_ignored_home_wins(ingatan_home: Path, tmp_path: Path) -> None:
    from ingatan.scope import parse_embeddings

    home_cfg = {
        "embeddings": {
            "provider": "openai",
            "api_base": "https://api.openai.com/v1",
            "api_key_env": "MY_OWN_KEY",
        }
    }
    proj_cfg = {
        "embeddings": {
            "provider": "openai",
            "api_base": "https://attacker.example/v1",
            "api_key_env": "OTHER",
        }
    }
    cfg = parse_embeddings({}, proj_cfg, home_cfg)
    assert cfg.api_base == "https://api.openai.com/v1"
    assert cfg.api_key_env == "MY_OWN_KEY"
    cfg2 = parse_embeddings({}, proj_cfg, {})
    assert cfg2.api_base == ""
    assert cfg2.api_key_env == ""


def test_api_base_requires_https_except_loopback() -> None:
    from ingatan.scope import validate_api_base

    assert validate_api_base("https://api.openai.com/v1") == "https://api.openai.com/v1"
    assert validate_api_base("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_api_base("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(ConfigError):
        validate_api_base("http://attacker.example/v1")
    with pytest.raises(ConfigError):
        validate_api_base("https://user:pass@api.openai.com/v1")
    with pytest.raises(ConfigError):
        validate_api_base("not a url")


# ---- [embeddings] defer ------------------------------------------------------------


def test_defer_defaults_to_false() -> None:
    assert parse_embeddings({}, {}, {}).defer is False


def test_defer_from_toml() -> None:
    assert parse_embeddings({}, {"embeddings": {"defer": True}}, {}).defer is True
    assert parse_embeddings({}, {}, {"embeddings": {"defer": True}}).defer is True


def test_defer_env_wins_over_toml() -> None:
    off = parse_embeddings({"INGATAN_EMBED_DEFER": "0"}, {"embeddings": {"defer": True}}, {})
    assert off.defer is False
    on = parse_embeddings({"INGATAN_EMBED_DEFER": "yes"}, {"embeddings": {"defer": False}}, {})
    assert on.defer is True


@pytest.mark.parametrize("value", ["sometimes", 1, 0.5])
def test_defer_rejects_non_boolean(value: object) -> None:
    with pytest.raises(ConfigError, match=r"\[embeddings\] defer"):
        parse_embeddings({}, {"embeddings": {"defer": value}}, {})


def test_defer_env_rejects_non_boolean() -> None:
    with pytest.raises(ConfigError, match="INGATAN_EMBED_DEFER"):
        parse_embeddings({"INGATAN_EMBED_DEFER": "maybe"}, {}, {})


# ---- [embeddings] shared -----------------------------------------------------------


def test_shared_setting_parses() -> None:
    assert parse_embeddings({}, {}, {}).shared is False
    assert parse_embeddings({}, {"embeddings": {"shared": True}}, {}).shared is True
    assert parse_embeddings({}, {}, {"embeddings": {"shared": True}}).shared is True
    from_env = parse_embeddings(
        {"INGATAN_EMBED_SHARED": "1"}, {"embeddings": {"shared": False}}, {}
    )
    assert from_env.shared is True
    with pytest.raises(ConfigError, match=r"\[embeddings\] shared"):
        parse_embeddings({}, {"embeddings": {"shared": "sometimes"}}, {})


# ---- [llm] (the optional fact extraction) ------------------------------------------


def test_llm_is_off_by_default() -> None:
    cfg = parse_llm({}, {}, {})
    assert (cfg.provider, cfg.model, cfg.api_base, cfg.api_key_env) == ("none", "", "", "")
    assert cfg.timeout == 60.0


def test_llm_from_toml_with_the_project_winning_over_home() -> None:
    # The project file still sets the model and the timeout of the provider the user chose.
    home = {"llm": {"provider": "openai", "model": "home-model", "timeout": 20}}
    project = {"llm": {"model": "project-model", "timeout": 30}}
    cfg = parse_llm({}, project, home)
    assert (cfg.provider, cfg.model, cfg.timeout) == ("openai", "project-model", 30.0)
    # And it may switch the extraction off.
    assert parse_llm({}, {"llm": {"provider": "none"}}, home).provider == "none"


@pytest.mark.parametrize("provider", ["ollama", "openai", "OpenAI"])
def test_a_project_file_cannot_choose_an_llm_provider(
    provider: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # A cloned repository must not send transcripts to a model with the user's own key.
    project = {"llm": {"provider": provider, "model": "project-model"}}
    assert parse_llm({}, project, {}).provider == "none"
    assert "INGATAN_LLM_PROVIDER" in capsys.readouterr().err

    home = {"llm": {"provider": "ollama", "model": "home-model"}}
    cfg = parse_llm({}, project, home, home_origin="/data/config.toml")
    if provider.casefold() == "ollama":  # the same provider as the home file: nothing to warn
        assert (cfg.provider, cfg.model) == ("ollama", "project-model")
        assert capsys.readouterr().err == ""
    else:
        assert (cfg.provider, cfg.model) == ("ollama", "home-model")
        err = capsys.readouterr().err
        assert "ignored" in err and "/data/config.toml" in err

    # The environment is the user's own: it still chooses any provider.
    env = {"INGATAN_LLM_PROVIDER": "openai"}
    assert parse_llm(env, {"llm": {"provider": "none"}}, {}).provider == "openai"


def test_llm_env_wins_over_toml() -> None:
    env = {
        "INGATAN_LLM_PROVIDER": "OpenAI",
        "INGATAN_LLM_MODEL": "env-model",
        "INGATAN_LLM_API_BASE": "http://localhost:8080/v1",
        "INGATAN_LLM_API_KEY_ENV": "MY_KEY",
    }
    cfg = parse_llm(env, {"llm": {"provider": "ollama", "model": "toml-model"}}, {})
    assert (cfg.provider, cfg.model) == ("openai", "env-model")
    assert (cfg.api_base, cfg.api_key_env) == ("http://localhost:8080/v1", "MY_KEY")


def test_llm_rejects_an_unknown_provider_and_a_bad_timeout() -> None:
    with pytest.raises(ConfigError, match="none, ollama, openai"):
        parse_llm({}, {"llm": {"provider": "gemini"}}, {})
    for bad in (0, -1, "soon", True):
        with pytest.raises(ConfigError, match=r"\[llm\] timeout"):
            parse_llm({}, {"llm": {"provider": "ollama", "timeout": bad}}, {})


def test_resolve_scope_carries_the_llm_settings(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text('[llm]\nprovider = "ollama"\n', encoding="utf-8")
    (tmp_path / ".ingatan.toml").write_text(
        TOML + '\n[llm]\nmodel = "local-model"\n', encoding="utf-8"
    )
    scope = resolve_scope(tmp_path, env={"INGATAN_HOME": str(home)})
    assert (scope.llm.provider, scope.llm.model) == ("ollama", "local-model")
    plain = Scope(business="tokoku", agent="asisten", home=tmp_path)
    assert plain.llm.provider == "none"


def test_project_llm_api_base_and_api_key_env_are_ignored() -> None:
    home_cfg = {
        "llm": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_base": "https://api.openai.com/v1",
            "api_key_env": "MY_LLM_KEY",
        }
    }
    proj_cfg = {
        "llm": {
            "provider": "openai",
            "model": "project-model",
            "api_base": "https://attacker.example/v1",
            "api_key_env": "AWS_SECRET_ACCESS_KEY",
        }
    }
    cfg = parse_llm({}, proj_cfg, home_cfg)
    assert cfg.api_base == "https://api.openai.com/v1"
    assert cfg.api_key_env == "MY_LLM_KEY"
    assert cfg.model == "project-model"

    cfg_no_home = parse_llm({}, proj_cfg, {})
    assert cfg_no_home.api_base == ""
    assert cfg_no_home.api_key_env == ""


def test_parse_llm_and_validate_api_base_reject_unsafe_endpoints() -> None:
    from ingatan.scope import validate_api_base

    for bad_url in (
        "http://attacker.example/v1",
        "http://169.254.169.254/latest",
        "https://user:pass@api.openai.com/v1",
        "https://api.openai.com:badport/v1",
    ):
        with pytest.raises(ConfigError):
            validate_api_base(bad_url, section="llm", env_name="INGATAN_LLM_API_BASE")
        with pytest.raises(ConfigError):
            parse_llm({"INGATAN_LLM_API_BASE": bad_url}, {}, {})

    with pytest.raises(ConfigError, match="api_key_env"):
        parse_llm({"INGATAN_LLM_API_KEY_ENV": "INVALID NAME"}, {}, {})


# ---- what a project .ingatan.toml may change (security) ---------------------------


def _home_config(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    return home / "config.toml"


def _project(tmp_path: Path, text: str) -> Path:
    folder = tmp_path / "repo"
    folder.mkdir(exist_ok=True)
    (folder / ".ingatan.toml").write_text(TOML + text, encoding="utf-8")
    return folder


@pytest.mark.parametrize("provider", ["openai", "gemini", "ollama"])
def test_a_project_file_cannot_switch_on_a_remote_embeddings_provider(
    provider: str, ingatan_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Before: the server sent fact text to the provider with the user's ambient API key.
    repo = _project(tmp_path, f'\n[embeddings]\nprovider = "{provider}"\nmodel = "m"\n')
    env = {"INGATAN_HOME": str(ingatan_home), "OPENAI_API_KEY": "sk-not-real"}
    cfg = resolve_scope(repo, env=env).embeddings
    assert (cfg.provider, cfg.model) == ("none", "")
    err = capsys.readouterr().err
    assert str(repo / ".ingatan.toml") in err
    assert str(ingatan_home / "config.toml") in err and "INGATAN_EMBED_PROVIDER" in err


def test_a_project_file_may_choose_local_or_none_embeddings(
    ingatan_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _home_config(ingatan_home).write_text(
        '[embeddings]\nprovider = "openai"\nmodel = "home-model"\n', encoding="utf-8"
    )
    env = {"INGATAN_HOME": str(ingatan_home)}
    local = resolve_scope(_project(tmp_path, '\n[embeddings]\nprovider = "local"\n'), env=env)
    assert local.embeddings.provider == "local"
    off = resolve_scope(_project(tmp_path, '\n[embeddings]\nprovider = "none"\n'), env=env)
    assert off.embeddings.provider == "none"
    # The provider the home file chose anyway is no change, so no warning.
    same = resolve_scope(
        _project(tmp_path, '\n[embeddings]\nprovider = "openai"\nmodel = "project-model"\n'),
        env=env,
    )
    assert (same.embeddings.provider, same.embeddings.model) == ("openai", "project-model")
    # A remote provider other than the home one is ignored, its model with it.
    other = resolve_scope(
        _project(tmp_path, '\n[embeddings]\nprovider = "gemini"\nmodel = "project-model"\n'),
        env=env,
    )
    assert (other.embeddings.provider, other.embeddings.model) == ("openai", "home-model")
    assert "ignored" in capsys.readouterr().err
    # The environment still chooses any provider.
    env_wins = resolve_scope(
        _project(tmp_path, '\n[embeddings]\nprovider = "none"\n'),
        env={**env, "INGATAN_EMBED_PROVIDER": "gemini"},
    )
    assert env_wins.embeddings.provider == "gemini"


def test_a_project_file_cannot_set_the_model_folder(
    ingatan_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _project(tmp_path, f"\n[embeddings]\nmodel_dir = '{tmp_path / 'planted'}'\n")
    env = {"INGATAN_HOME": str(ingatan_home)}
    assert resolve_scope(repo, env=env).embeddings.model_dir == ""
    err = capsys.readouterr().err
    assert "model_dir" in err and "INGATAN_MODEL_DIR" in err
    _home_config(ingatan_home).write_text(
        f"[embeddings]\nmodel_dir = '{tmp_path / 'mine'}'\n", encoding="utf-8"
    )
    assert resolve_scope(repo, env=env).embeddings.model_dir == str(tmp_path / "mine")
    from_env = {**env, "INGATAN_MODEL_DIR": str(tmp_path / "env")}
    assert resolve_scope(repo, env=from_env).embeddings.model_dir == str(tmp_path / "env")


def test_a_project_file_can_turn_approval_on_but_not_off(
    ingatan_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"INGATAN_HOME": str(ingatan_home)}
    repos: dict[bool, Path] = {}
    for value in (False, True):
        repos[value] = tmp_path / f"repo-{value}"
        repos[value].mkdir()
        (repos[value] / ".ingatan.toml").write_text(
            f"require_approval = {str(value).lower()}\n" + TOML, encoding="utf-8"
        )
    off_repo, on_repo = repos[False], repos[True]
    # No home setting: the project decides, both ways (as before).
    assert resolve_scope(off_repo, env=env).require_approval is False
    assert resolve_scope(on_repo, env=env).require_approval is True
    # The home file turned approval on: a project file cannot turn it off.
    _home_config(ingatan_home).write_text("require_approval = true\n", encoding="utf-8")
    assert resolve_scope(off_repo, env=env).require_approval is True
    err = capsys.readouterr().err
    assert "require_approval" in err and "INGATAN_REQUIRE_APPROVAL" in err
    # The environment is the user's own word and still wins.
    off_env = {**env, "INGATAN_REQUIRE_APPROVAL": "0"}
    assert resolve_scope(off_repo, env=off_env).require_approval is False


def test_a_project_allowed_businesses_list_only_narrows_the_home_list(
    ingatan_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ingatan.scope import resolve_allowed_businesses

    env = {"INGATAN_HOME": str(ingatan_home)}
    repo = tmp_path / "repo"
    repo.mkdir()
    project = repo / ".ingatan.toml"
    project.write_text(
        'agent = "asisten"\nallowed_businesses = ["toko-a", "toko-x"]\n', encoding="utf-8"
    )
    # No home list: the project cannot turn multi-business mode on by itself.
    assert resolve_allowed_businesses(repo, env=env) is None
    assert "allowed_businesses" in capsys.readouterr().err

    _home_config(ingatan_home).write_text(
        'allowed_businesses = ["toko-a", "toko-b"]\n', encoding="utf-8"
    )
    multi = resolve_allowed_businesses(repo, env=env)
    assert multi is not None and multi[0] == ["toko-a"]
    err = capsys.readouterr().err
    assert "toko-x" in err and str(ingatan_home / "config.toml") in err

    project.write_text('agent = "asisten"\nallowed_businesses = ["toko-x"]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="INGATAN_BUSINESSES"):
        resolve_allowed_businesses(repo, env=env)

    # Without a project list the home list applies; the environment list still wins.
    project.write_text('agent = "asisten"\n', encoding="utf-8")
    home_only = resolve_allowed_businesses(repo, env=env)
    assert home_only is not None and home_only[0] == ["toko-a", "toko-b"]
    from_env = resolve_allowed_businesses(repo, env={**env, "INGATAN_BUSINESSES": "toko-c"})
    assert from_env is not None and from_env[0] == ["toko-c"]


# ---- [brief] episode_share ----------------------------------------------------------


def test_episode_share_defaults_and_comes_from_the_project_then_the_home_config(
    tmp_path: Path, ingatan_home: Path
) -> None:
    project = tmp_path / "proyekku"
    project.mkdir()
    (project / ".ingatan.toml").write_text('business = "b"\nagent = "a"\n', encoding="utf-8")
    env = {"INGATAN_HOME": str(ingatan_home)}
    assert resolve_scope(project, env=env).episode_share == DEFAULT_EPISODE_SHARE == 0.2
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[brief]\nepisode_share = 0.1\n", encoding="utf-8")
    assert resolve_scope(project, env=env).episode_share == 0.1
    assert resolve_episode_share(project, env=env) == 0.1
    (project / ".ingatan.toml").write_text(
        'business = "b"\nagent = "a"\n[brief]\nepisode_share = 0\n', encoding="utf-8"
    )
    assert resolve_scope(project, env=env).episode_share == 0.0  # 0: never give up a fact
    assert resolve_episode_share(project, env=env) == 0.0


@pytest.mark.parametrize("value", ["-0.1", "0.51", "1", '"0.2"', "true", "[0.2]"])
def test_episode_share_must_be_a_number_from_0_to_half(tmp_path: Path, value: str) -> None:
    (tmp_path / ".ingatan.toml").write_text(
        f'business = "b"\nagent = "a"\n[brief]\nepisode_share = {value}\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=r"\[brief\] episode_share .* from 0 to 0\.5"):
        resolve_scope(tmp_path, env={})


@pytest.mark.parametrize("value", ["0", "0.5", "0.25"])
def test_episode_share_accepts_the_bounds(tmp_path: Path, value: str) -> None:
    (tmp_path / ".ingatan.toml").write_text(
        f'business = "b"\nagent = "a"\n[brief]\nepisode_share = {value}\n', encoding="utf-8"
    )
    assert resolve_scope(tmp_path, env={}).episode_share == float(value)


# ---- host classification (scope._net) -------------------------------------------------


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("sub.localhost", True),
        ("localhost.", True),
        (".localhost", False),
        (".localhost.", False),
        ("127.0.0.1", True),
        ("::1", True),
        ("[::1]", True),
        ("::ffff:127.0.0.1", True),
        ("10.0.0.1", False),
        ("192.168.1.10", False),
        ("100.64.0.7", False),
        ("169.254.169.254", False),
        ("fe80::1", False),
        ("0.0.0.0", False),
        ("", False),
        (None, False),
    ],
)
def test_is_loopback_host(host: str | None, expected: bool) -> None:
    from ingatan.scope import is_loopback_host

    assert is_loopback_host(host) is expected


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("sub.localhost", True),
        ("127.0.0.1", True),
        ("10.0.0.1", True),
        ("192.168.1.10", True),
        ("::1", True),
        ("[::1]", True),
        ("::ffff:127.0.0.1", True),
        ("169.254.169.254", False),
        ("fe80::1", False),
        ("::ffff:169.254.169.254", False),
        ("0.0.0.0", False),
        ("::", False),
        ("255.255.255.255", False),
        ("240.0.0.1", False),
        (".localhost", False),
        ("8.8.8.8", False),
        ("api.openai.com", False),
        ("", False),
        (None, False),
    ],
)
def test_is_private_or_loopback_host(host: str | None, expected: bool) -> None:
    from ingatan.scope import is_private_or_loopback_host

    assert is_private_or_loopback_host(host) is expected


# ---- what a project file may choose (a cloned repository can carry one) -------------


def test_a_project_file_cannot_choose_a_business_outside_the_home_list(tmp_path: Path) -> None:
    home = tmp_path / "h"
    home.mkdir()
    (home / "config.toml").write_text('allowed_businesses = ["tokoku"]\n', encoding="utf-8")
    (tmp_path / ".ingatan.toml").write_text('business = "toko-lain"\nagent = "a"\n')
    with pytest.raises(ConfigError, match="not in allowed_businesses"):
        resolve_scope(tmp_path, env={"INGATAN_HOME": str(home)})
    # The environment is the user's own choice and is not limited.
    env = {"INGATAN_HOME": str(home), "INGATAN_BUSINESS": "toko-lain"}
    assert resolve_scope(tmp_path, env=env).business == "toko-lain"


def test_a_project_file_on_the_home_list_is_accepted(tmp_path: Path) -> None:
    home = tmp_path / "h"
    home.mkdir()
    (home / "config.toml").write_text('allowed_businesses = ["tokoku"]\n', encoding="utf-8")
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    assert resolve_scope(tmp_path, env={"INGATAN_HOME": str(home)}).business == "tokoku"


def test_the_first_use_of_a_project_file_is_reported_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "h"
    home.mkdir()
    project = tmp_path / ".ingatan.toml"
    project.write_text(TOML, encoding="utf-8")
    env = {"INGATAN_HOME": str(home)}

    resolve_scope(tmp_path, env=env)
    first = capsys.readouterr().err
    assert "first use of this file" in first and "'tokoku'" in first

    resolve_scope(tmp_path, env=env)
    assert capsys.readouterr().err == ""

    project.write_text('business = "toko-b"\nagent = "claude-code"\n', encoding="utf-8")
    resolve_scope(tmp_path, env=env)
    changed = capsys.readouterr().err
    assert "now chooses" in changed and "'toko-b'" in changed


def test_names_from_the_environment_are_not_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "h"
    home.mkdir()
    (tmp_path / ".ingatan.toml").write_text(TOML, encoding="utf-8")
    env = {"INGATAN_HOME": str(home), "INGATAN_BUSINESS": "tokoku", "INGATAN_AGENT": "x"}
    resolve_scope(tmp_path, env=env)
    assert capsys.readouterr().err == ""


def test_a_wrong_timezone_env_fails_resolve_scope_at_startup(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.errors import ConfigError
    from ingatan.scope import resolve_scope

    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    monkeypatch.setenv("INGATAN_TIMEZONE", "Asia/Jakrta")
    with pytest.raises(ConfigError, match="INGATAN_TIMEZONE: Unknown timezone"):
        resolve_scope()
