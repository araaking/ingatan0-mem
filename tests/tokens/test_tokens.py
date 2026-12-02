"""HTTP-mode tokens: storage (hash only, atomic), validation, revoke, reload."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from ingatan import tokens
from ingatan.errors import ConfigError, NotFoundError

RAW_FORMAT = re.compile(r"^igt_[A-Za-z0-9_-]{43}$")  # 32 bytes, base64url, no padding


def test_add_returns_a_well_formed_token_and_a_record(ingatan_home: Path) -> None:
    raw, record = tokens.add(ingatan_home, "kopi", "claude-mac", "MacBook")
    assert RAW_FORMAT.match(raw)
    assert len(base64.urlsafe_b64decode(raw[4:] + "=")) == 32
    assert re.fullmatch(r"t_[0-9a-f]{8}", record.id)
    assert (record.business, record.agent, record.label) == ("kopi", "claude-mac", "MacBook")
    assert record.hash == hashlib.sha256(raw.encode()).hexdigest()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record.created)


def test_every_token_is_different(ingatan_home: Path) -> None:
    first, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    second, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    assert first != second
    assert len({r.id for r in tokens.list_tokens(ingatan_home)}) == 2


def test_only_the_hash_is_stored(ingatan_home: Path) -> None:
    raw, record = tokens.add(ingatan_home, "kopi", "claude-mac")
    data = tokens.tokens_path(ingatan_home).read_bytes()
    assert raw.encode() not in data
    assert raw[4:].encode() not in data
    assert record.hash.encode() in data
    stored = json.loads(data)["tokens"][0]
    assert set(stored) == {"id", "hash", "business", "agent", "label", "created"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_file_is_private(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "claude-mac")
    assert tokens.tokens_path(ingatan_home).stat().st_mode & 0o777 == 0o600


def test_list_is_empty_without_a_file(ingatan_home: Path) -> None:
    assert tokens.list_tokens(ingatan_home) == []


def test_list_keeps_the_order_of_creation(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "a1")
    tokens.add(ingatan_home, "teh", "a2", "  spaced  ")
    listed = tokens.list_tokens(ingatan_home)
    assert [(r.business, r.agent, r.label) for r in listed] == [
        ("kopi", "a1", ""),
        ("teh", "a2", "spaced"),
    ]


@pytest.mark.parametrize(
    ("business", "agent"),
    [
        ("Kopi", "claude"),  # upper case
        ("global", "claude"),  # reserved
        ("kopi shop", "claude"),
        ("", "claude"),
        ("kopi", "Claude Mac"),
        ("kopi", ""),
        ("../kopi", "claude"),
    ],
)
def test_invalid_names_are_rejected_and_nothing_is_written(
    ingatan_home: Path, business: str, agent: str
) -> None:
    with pytest.raises(ConfigError):
        tokens.add(ingatan_home, business, agent)
    assert not tokens.tokens_path(ingatan_home).exists()


def test_revoke_removes_only_that_record(ingatan_home: Path) -> None:
    _, keep = tokens.add(ingatan_home, "kopi", "a1")
    _, drop = tokens.add(ingatan_home, "kopi", "a2")
    removed = tokens.revoke(ingatan_home, drop.id)
    assert removed.id == drop.id
    assert [r.id for r in tokens.list_tokens(ingatan_home)] == [keep.id]


def test_revoking_an_unknown_id_fails_and_changes_nothing(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "a1")
    before = tokens.tokens_path(ingatan_home).read_bytes()
    with pytest.raises(NotFoundError):
        tokens.revoke(ingatan_home, "t_00000000")
    assert tokens.tokens_path(ingatan_home).read_bytes() == before


def test_a_failed_rewrite_leaves_the_old_file_and_no_temp_file(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens.add(ingatan_home, "kopi", "a1")
    before = tokens.tokens_path(ingatan_home).read_bytes()

    def broken_replace(src: object, dst: object) -> None:
        raise OSError("disk says no")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk says no"):
        tokens.add(ingatan_home, "kopi", "a2")
    monkeypatch.undo()
    assert tokens.tokens_path(ingatan_home).read_bytes() == before
    assert sorted(p.name for p in ingatan_home.iterdir() if p.name != tokens.LOCK_NAME) == [
        "tokens.json"
    ]


def test_a_successful_rewrite_leaves_no_temp_file(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "a1")
    tokens.add(ingatan_home, "kopi", "a2")
    assert sorted(p.name for p in ingatan_home.iterdir() if p.name != tokens.LOCK_NAME) == [
        "tokens.json"
    ]


def test_a_corrupt_file_is_a_config_error_for_the_cli_functions(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True)
    tokens.tokens_path(ingatan_home).write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        tokens.list_tokens(ingatan_home)
    with pytest.raises(ConfigError):
        tokens.add(ingatan_home, "kopi", "a1")


# ---- TokenStore ------------------------------------------------------------------------


def test_lookup_resolves_a_token_to_its_scope(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    scope = tokens.TokenStore(ingatan_home).lookup(raw)
    assert scope is not None
    assert (scope.business, scope.agent, scope.home) == ("kopi", "claude-mac", ingatan_home)


def test_lookup_carries_the_episode_share_of_the_home_config(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    store = tokens.TokenStore(ingatan_home)
    scope = store.lookup(raw)
    assert scope is not None and scope.episode_share == 0.2
    (ingatan_home / "config.toml").write_text("[brief]\nepisode_share = 0.35\n", encoding="utf-8")
    scope = store.lookup(raw)
    assert scope is not None and scope.episode_share == 0.35
    (ingatan_home / "config.toml").write_text("[brief]\nepisode_share = 0.9\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="episode_share"):
        store.lookup(raw)


def test_lookup_rejects_unknown_and_similar_tokens(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    store = tokens.TokenStore(ingatan_home)
    other = tokens.new_secret()
    for bad in ("", "igt_", other, raw + "x", raw[:-1], raw.upper(), raw[4:]):
        assert store.lookup(bad) is None


def test_a_store_without_a_file_has_no_tokens(ingatan_home: Path) -> None:
    store = tokens.TokenStore(ingatan_home)
    assert store.count() == 0
    assert store.lookup(tokens.new_secret()) is None


def test_the_store_sees_a_token_added_after_it_started(ingatan_home: Path) -> None:
    store = tokens.TokenStore(ingatan_home)
    assert store.count() == 0
    raw, _ = tokens.add(ingatan_home, "kopi", "a1")
    assert store.count() == 1
    assert store.lookup(raw) is not None


def test_the_store_stops_accepting_a_revoked_token(ingatan_home: Path) -> None:
    keep_raw, _ = tokens.add(ingatan_home, "kopi", "a1")
    drop_raw, drop = tokens.add(ingatan_home, "kopi", "a2")
    store = tokens.TokenStore(ingatan_home)
    assert store.lookup(drop_raw) is not None
    tokens.revoke(ingatan_home, drop.id)
    assert store.lookup(drop_raw) is None
    assert store.lookup(keep_raw) is not None


def test_an_unreadable_file_lets_nobody_in(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "a1")
    store = tokens.TokenStore(ingatan_home)
    assert store.lookup(raw) is not None
    tokens.tokens_path(ingatan_home).write_text("{not json", encoding="utf-8")
    assert store.lookup(raw) is None


def test_a_hand_edited_record_with_a_bad_name_routes_nowhere(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "a1")
    path = tokens.tokens_path(ingatan_home)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["tokens"][0]["business"] = "Not Valid"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert tokens.TokenStore(ingatan_home).lookup(raw) is None


def test_the_tokens_module_does_not_pull_in_the_http_stack() -> None:
    code = (
        "import sys, ingatan.tokens; "
        "print([m for m in ('mcp', 'starlette', 'pydantic') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_concurrent_token_add_and_revoke_preserve_all_tokens(ingatan_home: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def worker(idx: int) -> tuple[str, str]:
        raw1, rec1 = tokens.add(ingatan_home, "kopi", f"agent-{idx}")
        raw2, _ = tokens.add(ingatan_home, "kopi", f"agent-{idx}")
        tokens.revoke(ingatan_home, rec1.id)
        return raw1, raw2

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(6)))

    stored = tokens.list_tokens(ingatan_home)
    assert len(stored) == 6
    store = tokens.TokenStore(ingatan_home)
    for revoked_raw, kept_raw in results:
        assert store.lookup(revoked_raw) is None
        assert store.lookup(kept_raw) is not None


def test_one_token_file_gets_one_thread_lock_whatever_resolve_answers(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Windows, Path.resolve() of a file another handle holds (a virus scanner checking
    # the file just replaced) can come back in another form. The in-process lock must not
    # follow it, or two threads take two locks for one file and lose each other's tokens.
    answers = iter(range(1000))

    def unstable_resolve(self: Path, strict: bool = False) -> Path:
        return Path(f"/elsewhere-{next(answers)}") / self.name

    monkeypatch.setattr(Path, "resolve", unstable_resolve)
    monkeypatch.setattr(tokens, "_PATH_LOCKS", {})
    for _ in range(3):
        with tokens._tokens_lock(ingatan_home):  # pyright: ignore[reportPrivateUsage]
            pass
    assert len(tokens._PATH_LOCKS) == 1  # pyright: ignore[reportPrivateUsage]


def test_a_briefly_refused_read_or_replace_is_tried_again_where_windows_needs_it(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows refuses access for a moment to a file that was just replaced (a scanner still
    # has it open); a token added or listed at that moment must not fail.
    tokens.add(ingatan_home, "kopi", "claude-mac")
    real_read = Path.read_text
    real_replace = os.replace
    refusals = {"read": 2, "replace": 2}

    def flaky_read(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == tokens.FILE_NAME and refusals["read"]:
            refusals["read"] -= 1
            raise PermissionError(13, "Permission denied")
        return real_read(self, *args, **kwargs)  # type: ignore[arg-type]

    def flaky_replace(src: str, dst: str | Path) -> None:
        if Path(dst).name == tokens.FILE_NAME and refusals["replace"]:
            refusals["replace"] -= 1
            raise PermissionError(13, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    monkeypatch.setattr(os, "replace", flaky_replace)
    monkeypatch.setattr(tokens, "_ACCESS_RETRY_SECONDS", 0)
    monkeypatch.setattr(tokens, "_RETRY_ACCESS", True)
    tokens.add(ingatan_home, "kopi", "claude-win")
    assert refusals == {"read": 0, "replace": 0}
    assert len(tokens.list_tokens(ingatan_home)) == 2
    # Where nothing holds a replaced file (POSIX), a refusal is real and reported at once.
    monkeypatch.setattr(tokens, "_RETRY_ACCESS", False)
    refusals["read"] = 1
    with pytest.raises(ConfigError, match="Cannot read"):
        tokens.list_tokens(ingatan_home)


@pytest.mark.skipif(os.name != "posix", reason="the cross-process file lock is POSIX only")
def test_the_lock_file_lives_in_the_private_data_folder(
    ingatan_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It used to be `<tmp>/ingatan-tokens-<hash of the path>.lock`: a name any local user
    # could compute and create first, after which `token add` and `revoke` failed for good.
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
    _raw, record = tokens.add(ingatan_home, "kopi", "claude-mac")
    tokens.revoke(ingatan_home, record.id)
    assert list(shared_tmp.iterdir()) == []
    lock = ingatan_home / tokens.LOCK_NAME
    assert lock.is_file()
    assert stat.S_IMODE(lock.stat().st_mode) == 0o600
    assert stat.S_IMODE(ingatan_home.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW is POSIX only")
def test_the_lock_file_is_not_followed_through_a_symlink(
    ingatan_home: Path, tmp_path: Path
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "elsewhere"
    (ingatan_home / tokens.LOCK_NAME).symlink_to(target)
    with pytest.raises(OSError, match="symbolic link"):
        tokens.add(ingatan_home, "kopi", "claude-mac")
    assert not target.exists()


@pytest.mark.parametrize(
    "config",
    ["[embeddings]\ntimeout = -1\n", 'require_approval = "maybe"\n', "not toml ["],
)
def test_a_valid_token_with_a_broken_home_config_raises_instead_of_unknown(
    ingatan_home: Path, config: str
) -> None:
    # Before, lookup said None (as for a wrong token), so HTTP answered 401 and throttled.
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    (ingatan_home / "config.toml").write_text(config, encoding="utf-8")
    store = tokens.TokenStore(ingatan_home)
    with pytest.raises(ConfigError):
        store.lookup(raw)
    assert store.lookup(tokens.new_secret()) is None  # a wrong token is still just wrong
