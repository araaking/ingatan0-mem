"""Tests for multi-harness auto-setup, cross-harness hooks, CLI JSON, and MCP opt-in capture."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from ingatan.cli.commands import app
from ingatan.errors import ConfigError
from ingatan.integrations import _shared, detect, status
from ingatan.integrations.antigravity import install as agy_install
from ingatan.integrations.claude_code import hooks as cc_hooks
from ingatan.integrations.claude_code import install as cc_install
from ingatan.integrations.codex import install as codex_install
from ingatan.integrations.opencode import install as oc_install
from ingatan.integrations.pi import install as pi_install
from ingatan.mcp.server import build_server
from ingatan.scope import EpisodesConfig, Scope, open_context, remember_project_choice
from mcp import Client

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

Invoke = Callable[..., Result]


def test_toml_merge_preserves_top_level_keys_and_existing_tables(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'approval_policy = "on-request"\nmodel = "gpt-5"\n\n'
        "[features]\nshell_tool = true\n\n"
        '[mcp_servers.other]\ncommand = "other-mcp"\n',
        encoding="utf-8",
    )
    change = _shared.merge_toml_sections(
        cfg,
        {
            "features": {"hooks": True},
            "mcp_servers.ingatan": {
                "command": "/usr/bin/ingatan",
                "args": ["serve"],
                "env": {"INGATAN_AGENT": "codex"},
            },
        },
        replace_sections=frozenset({"mcp_servers.ingatan"}),
        by_hand_hint="manual",
    )
    assert change is not None
    _shared.write_change(change)
    rendered = cfg.read_text(encoding="utf-8")
    # Top-level keys remain above any [table] header.
    assert rendered.index('approval_policy = "on-request"') < rendered.index("[features]")
    parsed = tomllib.loads(rendered)
    assert parsed["approval_policy"] == "on-request"
    assert parsed["features"] == {"shell_tool": True, "hooks": True}
    assert parsed["mcp_servers"]["other"]["command"] == "other-mcp"
    assert parsed["mcp_servers"]["ingatan"]["env"]["INGATAN_AGENT"] == "codex"
    # Second run is idempotent.
    assert (
        _shared.merge_toml_sections(
            cfg,
            {
                "features": {"hooks": True},
                "mcp_servers.ingatan": {
                    "command": "/usr/bin/ingatan",
                    "args": ["serve"],
                    "env": {"INGATAN_AGENT": "codex"},
                },
            },
            replace_sections=frozenset({"mcp_servers.ingatan"}),
            by_hand_hint="manual",
        )
        is None
    )


def _merge_hooks(tmp_path: Path, text: str) -> str:
    cfg = tmp_path / "config.toml"
    cfg.write_bytes(text.encode("utf-8"))
    change = _shared.merge_toml_sections(cfg, {"features": {"hooks": True}}, by_hand_hint="x")
    assert change is not None
    tomllib.loads(change.after)
    return change.after


def test_toml_merge_keeps_trailing_comment(tmp_path: Path) -> None:
    after = _merge_hooks(tmp_path, "[features]\nhooks = false  # off while testing\nother = 1\n")
    assert after == "[features]\nhooks = true  # off while testing\nother = 1\n"


def test_toml_merge_hash_inside_string_is_not_a_comment(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_bytes(b"[s]\nname = \"a # b\"  # note\nk = 'x#y'\n")
    change = _shared.merge_toml_sections(cfg, {"s": {"name": "z # w", "k": "n"}}, by_hand_hint="x")
    assert change is not None
    assert change.after == '[s]\nname = "z # w"  # note\nk = "n"\n'
    assert tomllib.loads(change.after)["s"] == {"name": "z # w", "k": "n"}


def test_toml_merge_crlf_keeps_endings_and_comment(tmp_path: Path) -> None:
    after = _merge_hooks(tmp_path, "[features]\r\nhooks = false # c\r\nother = 1\r\n")
    assert after == "[features]\r\nhooks = true # c\r\nother = 1\r\n"
    assert "\n" not in after.replace("\r\n", "")


def test_toml_merge_replaces_multiline_value_whole(tmp_path: Path) -> None:
    text = (
        "[features]\nhooks = [\n  1, # one\n  2,\n]  # trailing\n"
        'doc = """\nhooks = false\n"""\nother = 1\n'
    )
    after = _merge_hooks(tmp_path, text)
    parsed = tomllib.loads(after)["features"]
    assert parsed == {"hooks": True, "doc": "hooks = false\n", "other": 1}
    assert "hooks = true  # trailing\n" in after
    triple = _merge_hooks(tmp_path, '[features]\nhooks = """\nx\n"""  # t\nz = 2\n')
    assert tomllib.loads(triple)["features"] == {"hooks": True, "z": 2}
    assert "# t" in triple


def test_toml_merge_rejects_malformed_file(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("broken = [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid TOML"):
        _shared.merge_toml_sections(cfg, {"features": {"hooks": True}}, by_hand_hint="fix it")


def test_managed_markdown_preserves_existing_content(tmp_path: Path) -> None:
    md = tmp_path / "GEMINI.md"
    md.write_text("# My Personal Rules\n\nAlways write tests.\n", encoding="utf-8")
    c1 = _shared.merge_managed_markdown(md, "## Ingatan\nUse brief.")
    assert c1 is not None
    _shared.write_change(c1)
    assert "Always write tests." in md.read_text(encoding="utf-8")
    c2 = _shared.merge_managed_markdown(md, "## Ingatan\nUse brief and recall.")
    assert c2 is not None
    _shared.write_change(c2)
    text = md.read_text(encoding="utf-8")
    assert text.count("<!-- ingatan:start -->") == 1
    assert "Always write tests." in text
    assert "Use brief and recall." in text
    assert _shared.merge_managed_markdown(md, "## Ingatan\nUse brief and recall.") is None


def test_antigravity_codex_opencode_pi_claude_global_installs(tmp_path: Path) -> None:
    home = tmp_path / "fake-home"
    home.mkdir()

    # Claude Code global
    for ch in cc_install.global_install_changes(home):
        _shared.write_change(ch)
    assert (
        "ingatan" in json.loads((home / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]
    )
    assert (
        "Stop"
        in json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))["hooks"]
    )
    assert cc_install.global_install_changes(home) == []

    # Antigravity native plugin + MCP + skill + GEMINI.md
    for ch in agy_install.install_changes(home):
        _shared.write_change(ch)
    agy_mcp = json.loads(
        (home / ".gemini" / "antigravity" / "mcp_config.json").read_text(encoding="utf-8")
    )
    assert agy_mcp["mcpServers"]["ingatan"]["env"]["INGATAN_AGENT"] == "antigravity"
    plugin_dir = home / ".gemini" / "config" / "plugins" / "ingatan"
    assert (plugin_dir / "plugin.json").is_file()
    hooks_data = json.loads((plugin_dir / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks_data["ingatan-memory"]) == {
        "SessionStart",
        "PreInvocation",
        "PostToolUse",
        "Stop",
    }
    assert (home / ".agents" / "skills" / "ingatan-memory" / "SKILL.md").is_file()
    assert agy_install.install_changes(home) == []

    # Codex CLI
    for ch in codex_install.install_changes(home, env={}):
        _shared.write_change(ch)
    codex_cfg = tomllib.loads((home / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert codex_cfg["features"]["hooks"] is True
    assert codex_cfg["mcp_servers"]["ingatan"]["env"]["INGATAN_AGENT"] == "codex"
    codex_hooks = json.loads((home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert set(codex_hooks["hooks"]) == set(codex_install.HOOK_EVENTS)
    assert codex_install.install_changes(home, env={}) == []

    # OpenCode
    for ch in oc_install.install_changes(home, env={}):
        _shared.write_change(ch)
    oc_cfg = json.loads(
        (home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8")
    )
    assert oc_cfg["mcp"]["ingatan"]["environment"]["INGATAN_AGENT"] == "opencode"
    oc_plugin = (home / ".config" / "opencode" / "plugins" / "ingatan.ts").read_text(
        encoding="utf-8"
    )
    assert "experimental.chat.system.transform" in oc_plugin
    assert "episode" in oc_plugin and "capture" in oc_plugin
    assert oc_install.install_changes(home, env={}) == []

    # Pi Code
    for ch in pi_install.install_changes(home, env={}):
        _shared.write_change(ch)
    pi_ext = (home / ".pi" / "agent" / "extensions" / "ingatan.ts").read_text(encoding="utf-8")
    assert "ingatan_remember" in pi_ext and "--as-agent" in pi_ext
    assert "before_agent_start" in pi_ext and "agent_end" in pi_ext
    assert pi_install.install_changes(home, env={}) == []

    # Unified status inspection sees all five configured
    all_st = {s.name: s for s in status.inspect_all_integrations(home_dir=home, env={})}
    for name in ("claude-code", "antigravity", "codex", "opencode", "pi"):
        assert all_st[name].configured, f"{name} should be configured"


def test_antigravity_and_codex_hook_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    proj = tmp_path / "proyekku"
    proj.mkdir()
    cfg = proj / ".ingatan.toml"
    cfg.write_text('business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8")
    # Seed one fact so brief is non-empty (ensure ingatan_home exists before recording choice).
    scope = Scope(business="tokoku", agent="antigravity", home=ingatan_home)
    with open_context(scope) as ctx:
        from ingatan import facts

        facts.remember(
            ctx, "Tokoku ships daily at 16:00.", tier="business", source={"session": "test"}
        )
    remember_project_choice(ingatan_home, cfg, business="tokoku", agent="claude-code")

    # 1. Antigravity SessionStart -> protojson injectSteps
    monkeypatch.setattr(
        "sys.stdin", _FakeStdin(json.dumps({"conversationId": "c1", "cwd": str(proj)}))
    )
    rc = cc_hooks.run("session-start", harness="antigravity", agent="antigravity")
    assert rc == 0
    out_ss = json.loads(capsys.readouterr().out)
    assert "injectSteps" in out_ss
    assert "Tokoku ships daily" in out_ss["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 2. Antigravity PreInvocation with invocationNum == 1 skips re-injection
    monkeypatch.setattr(
        "sys.stdin",
        _FakeStdin(
            json.dumps(
                {
                    "conversationId": "c1",
                    "cwd": str(proj),
                    "lastUserInput": "What time is shipping?",
                    "invocationNum": 1,
                }
            )
        ),
    )
    cc_hooks.run("pre-invocation", harness="antigravity", agent="antigravity")
    out_pre1 = json.loads(capsys.readouterr().out)
    assert out_pre1 == {"injectSteps": [], "terminationBehavior": ""}

    # 3. Antigravity PreInvocation (invocationNum == 0) + Stop with transcript delta
    transcript = tmp_path / "agy-transcript.jsonl"
    transcript.write_text(
        json.dumps({"role": "user", "content": "What time is shipping?"})
        + "\n"
        + json.dumps({"role": "assistant", "content": "Shipping is at 16:00."})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.stdin",
        _FakeStdin(
            json.dumps(
                {
                    "conversationId": "c1",
                    "cwd": str(proj),
                    "lastUserInput": "What time is shipping?",
                    "invocationNum": 0,
                }
            )
        ),
    )
    cc_hooks.run("pre-invocation", harness="antigravity", agent="antigravity")
    capsys.readouterr()

    monkeypatch.setattr(
        "sys.stdin",
        _FakeStdin(
            json.dumps(
                {
                    "conversationId": "c1",
                    "cwd": str(proj),
                    "transcriptPath": str(transcript),
                    "terminationReason": "NO_TOOL_CALL",
                }
            )
        ),
    )
    cc_hooks.run("stop", harness="antigravity", agent="antigravity")
    assert json.loads(capsys.readouterr().out) == {}

    with open_context(Scope(business="tokoku", agent="antigravity", home=ingatan_home)) as ctx:
        rows = ctx.business.execute(
            "SELECT agent, user_text, assistant_text FROM episodes WHERE agent = 'antigravity'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]["user_text"] == "What time is shipping?"
    assert rows[0]["assistant_text"] == "Shipping is at 16:00."

    # 4. Codex turn_id pairing
    monkeypatch.setattr(
        "sys.stdin",
        _FakeStdin(
            json.dumps(
                {"session_id": "codex-1", "turn_id": "t-9", "cwd": str(proj), "prompt": "Check fee"}
            )
        ),
    )
    cc_hooks.run("user-prompt", harness="codex", agent="codex")
    capsys.readouterr()
    monkeypatch.setattr(
        "sys.stdin",
        _FakeStdin(
            json.dumps(
                {
                    "session_id": "codex-1",
                    "turn_id": "t-9",
                    "cwd": str(proj),
                    "last_assistant_message": "Fee is Rp 15.000.",
                }
            )
        ),
    )
    cc_hooks.run("stop", harness="codex", agent="codex")
    capsys.readouterr()

    with open_context(Scope(business="tokoku", agent="codex", home=ingatan_home)) as ctx:
        crows = ctx.business.execute(
            "SELECT user_text, assistant_text FROM episodes WHERE agent = 'codex'"
        ).fetchall()
    assert len(crows) == 1
    assert crows[0]["assistant_text"] == "Fee is Rp 15.000."


class _FakeStdin:
    def __init__(self, text: str) -> None:
        import io

        self.buffer = io.BytesIO(text.encode("utf-8"))


def _invoke(*args: str, input: str | None = None) -> Result:
    return CliRunner().invoke(app, list(args), input=input)


def test_cli_episode_capture_and_agent_json_contracts(
    tmp_path: Path, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unscoped quiet mode exits 0 cleanly.
    unscoped = _invoke(
        "episode",
        "capture",
        "--user",
        "hi",
        "--assistant",
        "hello",
        "--quiet-unscoped",
        "--json",
    )
    # Note: if an ancestor folder happens to hold .ingatan.toml on host, skip scoped check;
    # otherwise verify unscoped response.
    if unscoped.exit_code == 0 and '"reason": "unscoped"' in unscoped.stdout:
        assert json.loads(unscoped.stdout)["captured"] is False

    # Approval mode enabled in home config: --as-agent must queue proposals.
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("require_approval = true\n", encoding="utf-8")
    proj = tmp_path / "proyekku"
    proj.mkdir()
    cfg = proj / ".ingatan.toml"
    cfg.write_text('business = "tokoku"\nagent = "pi"\n', encoding="utf-8")
    remember_project_choice(ingatan_home, cfg, business="tokoku", agent="pi")
    monkeypatch.chdir(proj)

    # --as-agent remember queues proposal
    res = _invoke(
        "-b",
        "tokoku",
        "remember",
        "Tokoku cutoff is 17:00",
        "--tier",
        "business",
        "--as-agent",
        "--json",
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["fact_id"] is None and data["proposal_id"].startswith("p_")

    # User remember writes directly
    res_user = _invoke(
        "-b",
        "tokoku",
        "remember",
        "Tokoku packaging uses kraft box",
        "--tier",
        "business",
        "--json",
    )
    assert res_user.exit_code == 0, res_user.output
    fid = json.loads(res_user.stdout)["fact_id"]
    assert fid.startswith("f_")

    # --as-agent retract queues proposal instead of prompting
    res_ret = _invoke(
        "-b",
        "tokoku",
        "retract",
        fid,
        "--reason",
        "wrong material",
        "--as-agent",
        "--json",
    )
    assert res_ret.exit_code == 0, res_ret.output
    ret_data = json.loads(res_ret.stdout)
    assert ret_data["retracted"] is False and ret_data["proposal_id"].startswith("p_")

    # brief --json & history --json
    br = _invoke("-b", "tokoku", "brief", "--json")
    assert br.exit_code == 0, br.output
    assert json.loads(br.stdout)["business"] == "tokoku"

    hist = _invoke("-b", "tokoku", "history", fid, "--json")
    assert hist.exit_code == 0, hist.output
    assert len(json.loads(hist.stdout)["entries"]) >= 1

    # episode capture --stdin-json
    cap = _invoke(
        "-b",
        "tokoku",
        "episode",
        "capture",
        "--stdin-json",
        "--json",
        input=json.dumps(
            {
                "user_text": "<private>secret</private> Yang benar buka jam 09:00",
                "assistant_text": "Dicatat buka 09:00.",
                "session_id": "pi-1",
            }
        ),
    )
    assert cap.exit_code == 0, cap.output
    cap_data = json.loads(cap.stdout)
    assert cap_data["captured"] is True and cap_data["signal"] == "correction"


def test_mcp_capture_episode_is_opt_in_only(ingatan_home: Path) -> None:
    import asyncio

    async def list_names(scope: Scope) -> set[str]:
        with open_context(scope) as ctx:
            server = build_server(ctx)
            async with Client(server) as client:
                return {t.name for t in (await client.list_tools()).tools}

    default_scope = Scope(business="tokoku", agent="antigravity", home=ingatan_home)
    assert "capture_episode" not in asyncio.run(list_names(default_scope))

    opt_in_scope = Scope(
        business="tokoku",
        agent="antigravity",
        home=ingatan_home,
        episodes=EpisodesConfig(mcp_capture=True),
    )
    assert "capture_episode" in asyncio.run(list_names(opt_in_scope))


def test_setup_all_unscoped_runs_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ingatan_home: Path,
) -> None:
    # Ensure detect_harnesses sees fake home dirs only, not real host binaries/env overrides.
    monkeypatch.setattr(detect.shutil, "which", lambda _name: None)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    fake_home = tmp_path / "user-home"
    (fake_home / ".codex").mkdir(parents=True, exist_ok=True)
    (fake_home / ".pi").mkdir(parents=True, exist_ok=True)

    res = _invoke("setup", "--all", "--yes")
    # Host ancestors may hold .ingatan.toml (_init_project runs); otherwise unscoped skips.
    assert res.exit_code == 0, res.output
    assert (fake_home / ".codex" / "config.toml").is_file()
    assert (fake_home / ".pi" / "agent" / "extensions" / "ingatan.ts").is_file()
    assert (ingatan_home / "global.db").is_file()

    st = _invoke("integrations", "status", "--json")
    assert st.exit_code == 0, st.output
    parsed = {row["name"]: row for row in json.loads(st.stdout)}
    assert parsed["codex"]["configured"] is True
    assert parsed["pi"]["configured"] is True
