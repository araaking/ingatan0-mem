"""Files of other programs are changed in place: only Ingatan's own part is written, a
writer at work is waited for, and what it wrote meanwhile is kept."""

from __future__ import annotations

import json
import os
import random
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ingatan.errors import ConfigError
from ingatan.integrations import _shared, status
from ingatan.integrations._jsonedit import edit_json
from ingatan.integrations.claude_code import install
from ingatan.integrations.codex import install as codex_install

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

# Everything a rewrite from parsed data would change: escapes, a lone surrogate (Claude Code
# keeps prompts cut in the middle of an emoji), number spellings, a repeated key, short lists.
CLAUDE_JSON = (
    '{\n  "numStartups": 5,\n  "tip": "caf\\u00e9 \\u2014 é",\n  "cut": "\\ud83d",\n'
    '  "n": 1.0, "e": 1e5, "big": 12345678901234567890,\n  "again": 1,\n  "again": 2,\n'
    '  "projects": {"/x": {"allowedTools": ["a", "b"]}},\n'
    '  "mcpServers": {\n    "lain": { "command": "x" }\n  }\n}'
)


def _added_lines(change: _shared.ConfigChange) -> list[str]:
    return [line for line in _shared.diff_lines(change)[2:] if line.startswith("-")]


def test_claude_json_keeps_every_unrelated_byte(tmp_path: Path) -> None:
    path = tmp_path / ".claude.json"
    path.write_text(CLAUDE_JSON, encoding="utf-8", newline="")
    path.chmod(0o640)
    change = install.global_mcp_change(tmp_path)
    assert change is not None
    assert _added_lines(change) == ['-    "lain": { "command": "x" }']  # it gets a comma
    _shared.write_change(change)
    after = path.read_text(encoding="utf-8")
    head, tail = CLAUDE_JSON[: CLAUDE_JSON.index("\n  }\n}")], "\n  }\n}"
    assert after.startswith(head + ",\n") and after.endswith(tail)
    assert json.loads(after)["mcpServers"]["ingatan"]["args"] == ["serve"]
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert [p.name for p in tmp_path.iterdir() if "claude" in p.name] == [".claude.json"]


@pytest.mark.parametrize(
    "text",
    [
        '{\n\t"hooks": {\n\t\t"Stop": [\n\t\t\t{"hooks": [{"command": "x"}]}\n\t\t]\n\t}\n}\n',
        '{\r\n  "permissions": {"allow": ["Bash(ls:*)"]},\r\n  "hooks": {}\r\n}\r\n',
        '\ufeff{"theme": "dark"}',
        "{}",
        "",
        " \n",
    ],
)
def test_settings_keep_their_layout_and_a_second_run_changes_nothing(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_bytes(text.encode("utf-8"))
    change = install.global_hooks_change(tmp_path)
    assert change is not None
    _shared.write_change(change)
    after = path.read_bytes().decode("utf-8")
    assert after.startswith("\ufeff") == text.startswith("\ufeff")
    assert ("\r\n" in after) == ("\r\n" in text)
    assert after.count("\n") == after.count("\r\n") or "\r\n" not in after
    parsed = json.loads(after.lstrip("\ufeff"))
    assert set(install.HOOK_ENTRIES) <= set(parsed["hooks"])
    for line in text.lstrip("\ufeff").splitlines():
        assert line.rstrip("}],{").strip() in after
    assert install.global_hooks_change(tmp_path) is None


def test_edit_json_gives_the_wanted_data_for_any_layout() -> None:
    rng = random.Random(7)

    def value(depth: int = 0) -> Any:
        kind = rng.random()
        if depth > 3 or kind < 0.45:
            return rng.choice([1, 1.5, True, None, "a", 'é"\\/,]}', "", "{["])
        if kind < 0.72:
            return {
                rng.choice('abcd"é') + str(i): value(depth + 1) for i in range(rng.randint(0, 3))
            }
        return [value(depth + 1) for _ in range(rng.randint(0, 3))]

    def change(item: Any) -> Any:
        if isinstance(item, dict):
            out = {k: change(v) for k, v in item.items() if rng.random() > 0.15}  # pyright: ignore[reportUnknownVariableType]
            if rng.random() < 0.5:
                out["baru"] = value(2)
            return out  # pyright: ignore[reportUnknownVariableType]
        if isinstance(item, list):
            return [change(v) for v in item] + [value(2)] * rng.randint(0, 1)  # pyright: ignore[reportUnknownVariableType]
        return value(3) if rng.random() < 0.3 else item

    for _ in range(1500):
        old = {f"k{i}": value() for i in range(rng.randint(0, 3))}
        text = json.dumps(
            old,
            ensure_ascii=rng.random() < 0.5,
            indent=rng.choice([None, 2, 4, "\t"]),
            separators=rng.choice([None, (",", ":")]),
        )
        text = text.replace("\n", rng.choice(["\n", "\r\n"]))
        new = change(old)
        assert json.loads(edit_json(text, new)) == new
        assert edit_json(text, json.loads(text)) == text


def test_what_claude_code_writes_after_the_preview_is_kept(tmp_path: Path) -> None:
    path = tmp_path / ".claude.json"
    path.write_text('{"numStartups": 1}', encoding="utf-8")
    change = install.global_mcp_change(tmp_path)
    assert change is not None
    path.write_text('{"numStartups": 2, "tipsHistory": {"a": 1}}', encoding="utf-8")
    _shared.check_change(change)
    _shared.write_change(change)
    found = json.loads(path.read_text(encoding="utf-8"))
    assert found["numStartups"] == 2 and found["tipsHistory"] == {"a": 1}
    assert found["mcpServers"]["ingatan"]["env"]["INGATAN_AGENT"] == "claude-code"
    # The same entry made by somebody else meanwhile (`claude mcp add`) is not written again.
    before = path.read_bytes()
    _shared.write_change(change)
    assert path.read_bytes() == before


def test_a_write_between_the_last_look_and_the_replace_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The narrow window: the other program writes while the new content goes to disk."""
    path = tmp_path / ".claude.json"
    path.write_text('{"n": 0}', encoding="utf-8")
    change = install.global_mcp_change(tmp_path)
    assert change is not None
    real, writes = os.fsync, iter(['{"n": 1}', '{"n": 2}'])

    def fsync(fd: int) -> None:
        real(fd)
        if (text := next(writes, None)) is not None:
            path.write_text(text, encoding="utf-8")

    monkeypatch.setattr(os, "fsync", fsync)
    _shared.write_change(change)
    found = json.loads(path.read_text(encoding="utf-8"))
    assert found["n"] == 2 and "ingatan" in found["mcpServers"]

    # A file without that arrangement: refused, and the other program's content stays.
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("{}", encoding="utf-8")
    hooks = install.global_hooks_change(tmp_path)
    assert hooks is not None
    monkeypatch.setattr(os, "fsync", lambda _fd: settings.write_text('{"a": 1}'))  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
    with pytest.raises(ConfigError, match="changed since"):
        _shared.write_change(hooks)
    assert settings.read_text(encoding="utf-8") == '{"a": 1}'
    assert [p.name for p in settings.parent.iterdir()] == ["settings.json"]


def test_claude_codes_lock_is_waited_for_and_given_back(tmp_path: Path) -> None:
    path, lock = tmp_path / ".claude.json", tmp_path / ".claude.json.lock"
    path.write_text('{"n": 0}', encoding="utf-8")
    change = install.global_mcp_change(tmp_path)
    assert change is not None and change.lock == lock
    lock.mkdir()

    def owner() -> None:
        time.sleep(0.3)
        path.write_text('{"n": 1}', encoding="utf-8")
        lock.rmdir()

    thread = threading.Thread(target=owner)
    thread.start()
    _shared.write_change(change)
    thread.join()
    assert json.loads(path.read_text(encoding="utf-8"))["n"] == 1
    assert not lock.exists()


def test_a_lock_left_by_a_killed_program_is_taken_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / ".claude.json.lock"
    change = install.global_mcp_change(tmp_path)
    assert change is not None
    lock.mkdir()
    os.utime(lock, (time.time() - 60, time.time() - 60))
    _shared.write_change(change)
    assert not lock.exists()
    # One that stays in use is not broken: nothing is written, and the message says why.
    (tmp_path / ".claude.json").unlink()
    lock.mkdir()
    monkeypatch.setattr(_shared, "_LOCK_WAIT_SECONDS", 0.1)
    with pytest.raises(ConfigError, match="held by another program"):
        _shared.write_change(change)
    assert lock.is_dir() and not (tmp_path / ".claude.json").exists()


def test_a_moved_config_folder_is_the_one_that_is_set_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = tmp_path / "pindah"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(moved))
    home = tmp_path / "home"
    for change in install.global_install_changes(home):
        _shared.write_change(change)
    assert "ingatan" in json.loads((moved / ".claude.json").read_text("utf-8"))["mcpServers"]
    assert "Stop" in json.loads((moved / "settings.json").read_text("utf-8"))["hooks"]
    assert not home.exists()


def test_the_older_state_file_is_used_where_it_still_exists(tmp_path: Path) -> None:
    older = tmp_path / ".claude" / ".config.json"
    older.parent.mkdir()
    older.write_text("", encoding="utf-8")
    assert install.claude_json_path(tmp_path, {}) == tmp_path / ".claude.json"
    older.write_text("{}", encoding="utf-8")
    assert install.claude_json_path(tmp_path, {}) == older


# ---- TOML (Codex)


def _codex(home: Path, text: str) -> str:
    path = home / ".codex" / "config.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    change = codex_install.config_toml_change(home, env={})
    assert change is not None
    _shared.write_change(change)
    assert codex_install.config_toml_change(home, env={}) is None
    return path.read_bytes().decode("utf-8")


def _new_tables(text: str) -> dict[str, Any]:
    parsed = tomllib.loads(text.lstrip("\ufeff"))
    assert parsed["mcp_servers"]["ingatan"]["args"] == ["serve"]
    return parsed


def test_toml_text_that_quotes_a_table_is_not_a_table(tmp_path: Path) -> None:
    """`developer_instructions` may hold an example; the example is not the setting."""
    text = 'developer_instructions = """\nExample:\n[features]\nweb = true\n"""\nmodel = "m"\n'
    after = _codex(tmp_path, text)
    assert after.startswith(text)
    parsed = _new_tables(after)
    assert parsed["features"] == {"hooks": True}
    assert parsed["developer_instructions"] == "Example:\n[features]\nweb = true\n"


@pytest.mark.parametrize(
    "text",
    [
        '# mine\nmodel = "m" # keep\n[a]\nx = 1\n[b]\ny = 2\n\n\n[c]\nz = [\n  [1, 2]\n]\n',
        '[tui]\r\nnote = "a\u2028b\u0085c"\r\n',
        '\ufeffmodel = "m"',
        "[a]\nx = 1\n\n\n",
    ],
)
def test_toml_lines_that_are_not_ours_keep_their_bytes(tmp_path: Path, text: str) -> None:
    after = _codex(tmp_path, text)
    assert after.startswith(text)
    assert _new_tables(after)["features"] == {"hooks": True}
    assert after.replace("\r\n", "").count("\n") in (0, after.count("\n"))


def test_toml_new_key_goes_below_the_last_key_of_its_table(tmp_path: Path) -> None:
    rest = "\n# My servers.\n[mcp_servers.lain]\nurl = 'u'\n"
    after = _codex(tmp_path, "[features]\nweb = true\n" + rest)
    assert after.startswith("[features]\nweb = true\nhooks = true\n" + rest)


@pytest.mark.parametrize("spelled", ["features.hooks = true\n", "features = { hooks = true }\n"])
def test_toml_hooks_that_are_on_are_not_written_again(tmp_path: Path, spelled: str) -> None:
    assert _codex(tmp_path, spelled).startswith(spelled + "\n[mcp_servers.ingatan]\n")


def test_toml_features_that_take_no_table_do_not_block_the_server(tmp_path: Path) -> None:
    after = _codex(tmp_path, "features = { web = true }\n")
    assert _new_tables(after)["features"] == {"web": True}


def test_toml_tool_approvals_of_an_incomplete_entry_stay(tmp_path: Path) -> None:
    text = (
        '[mcp_servers.ingatan]\nstartup_timeout_sec = 9\n\n[mcp_servers.ingatan.env]\nA = "b"\n\n'
        '[mcp_servers.ingatan.tools.remember]\napproval_mode = "approve"\n'
    )
    entry = _new_tables(_codex(tmp_path, text))["mcp_servers"]["ingatan"]
    assert entry["tools"] == {"remember": {"approval_mode": "approve"}}
    assert entry["env"] == {"INGATAN_AGENT": "codex"}


# ---- An Ingatan that was moved or installed again elsewhere


def _install_all(home: Path) -> None:
    for harness in ("claude-code", "antigravity", "codex", "opencode"):
        for change in status.collect_global_changes(harness, home_dir=home, env={}):
            _shared.write_change(change)


def _not_ready(home: Path) -> dict[str, str]:
    found = status.inspect_all_integrations(home_dir=home, env={})
    names = ("claude-code", "antigravity", "codex", "opencode")
    return {s.name: " ".join(s.warnings) for s in found if s.name in names and not s.configured}


def test_a_program_that_is_gone_is_reported_and_repaired_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    old, new = tmp_path / "lama dan 'baru'" / "ingatan", tmp_path / "bin" / "ingatan"
    for program in (old, new):
        program.parent.mkdir()
        program.write_text("", encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setattr("sys.argv", [str(old)])
    _install_all(home)
    assert _not_ready(home) == {}
    settings = home / ".claude" / "settings.json"
    before = json.loads(settings.read_text(encoding="utf-8"))

    old.unlink()
    broken = _not_ready(home)
    assert set(broken) == {"claude-code", "antigravity", "codex", "opencode"}
    assert all("does not exist" in text for text in broken.values())
    assert "integrations: configured: none" in status.one_line_integrations_summary(
        status.inspect_all_integrations(home_dir=home, env={})
    )

    monkeypatch.setattr("sys.argv", [str(new)])
    _install_all(home)
    assert _not_ready(home) == {}
    everything = [p for p in home.rglob("*") if p.is_file()]
    assert not [p for p in everything if "lama dan" in p.read_text(encoding="utf-8")]
    after = json.loads(settings.read_text(encoding="utf-8"))
    for event, entries in before["hooks"].items():
        entries[0]["hooks"][0]["command"] = str(new)
        assert after["hooks"][event] == entries  # nothing added twice, nothing else changed


@pytest.mark.parametrize(
    "line",
    [
        "/gone/ingatan hook stop 2>/dev/null",
        "'/gone/a b/ingatan' hook stop 2>/dev/null",
        '"/gone/a \\"b/ingatan" hook stop 2>/dev/null',
    ],
)
def test_the_rest_of_a_shell_line_stays(line: str) -> None:
    entry: dict[str, Any] = {"command": line, "timeout": 5}
    assert _shared.repair_launcher(entry, "/new dir/ingatan", is_line=True) == (os.name != "nt")
    if os.name != "nt":
        assert entry == {"command": "'/new dir/ingatan' hook stop 2>/dev/null", "timeout": 5}
    other: dict[str, Any] = {"command": "/gone/uvx", "args": ["ingatan", "serve"]}
    assert not _shared.repair_launcher(other, "/new/ingatan")


# ---- GEMINI.md


def _gemini(home: Path, text: str, body: str) -> str:
    path = home / "GEMINI.md"
    path.write_bytes(text.encode("utf-8"))
    change = _shared.merge_managed_markdown(path, body)
    return text if change is None else change.after


def test_a_deleted_end_marker_costs_no_text_of_the_user(tmp_path: Path) -> None:
    """The second run took everything from the lone start marker to the new block's end."""
    mine = "# Aturan\n<!-- ingatan:start -->\nlama\n\n# Punya saya\npenting\n"
    first = _gemini(tmp_path, mine, "satu")
    assert first == f"{mine}\n<!-- ingatan:start -->\nsatu\n<!-- ingatan:end -->\n"
    assert _gemini(tmp_path, first, "satu") == first
    assert _gemini(tmp_path, first, "dua") == first.replace("satu", "dua")


@pytest.mark.parametrize("tail", ["", "\n", "\r\n\r\nakhir", "\nakhir\u2028x\n\n"])
def test_text_around_the_block_keeps_its_bytes(tmp_path: Path, tail: str) -> None:
    head = "satu\r\ndua\n\n"
    old = f"{head}<!-- ingatan:start -->\nlama\n<!-- ingatan:end -->{tail}"
    after = _gemini(tmp_path, old, "baru")
    assert after == (f"{head}<!-- ingatan:start -->\r\nbaru\r\n<!-- ingatan:end -->{tail}")
