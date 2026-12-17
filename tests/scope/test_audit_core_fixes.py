"""Regression tests for scope, configfile, and _net security/bug fixes."""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import (
    MAX_EMBED_THREADS,
    configfile,
    parse_embeddings,
    parse_llm,
    remember_project_choice,
    resolve_allowed_businesses,
    resolve_scope,
)
from ingatan.scope._net import Deadline, build_opener


def test_non_finite_timeouts_rejected_in_embeddings_and_llm() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ConfigError, match=r"\[embeddings\] timeout"):
            parse_embeddings({}, {"embeddings": {"timeout": bad}}, {})
        with pytest.raises(ConfigError, match=r"\[llm\] timeout"):
            parse_llm({}, {"llm": {"timeout": bad}}, {})


def test_embeddings_threads_capped_at_max() -> None:
    cfg = parse_embeddings({}, {"embeddings": {"threads": MAX_EMBED_THREADS}}, {})
    assert cfg.threads == MAX_EMBED_THREADS
    with pytest.raises(ConfigError, match=r"\[embeddings\] threads"):
        parse_embeddings({}, {"embeddings": {"threads": MAX_EMBED_THREADS + 1}}, {})
    with pytest.raises(ConfigError, match=r"\[embeddings\] threads"):
        parse_embeddings({"INGATAN_EMBED_THREADS": str(MAX_EMBED_THREADS + 1)}, {}, {})


def test_deadline_rejects_non_finite_and_aborts_stalled_connect_or_handshake() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), 0, -1.0, True):
        with pytest.raises(ValueError, match="Deadline"):
            Deadline(bad)  # type: ignore[arg-type]

    # Bind a listening TCP socket that accepts a connection and stalls during TLS handshake.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    accepted: list[socket.socket] = []

    def accept_and_stall() -> None:
        try:
            conn, _ = srv.accept()
            accepted.append(conn)
            time.sleep(1.5)
        except OSError:
            pass

    thread = threading.Thread(target=accept_and_stall, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        with Deadline(0.15) as deadline:
            opener = build_opener(deadline, skip_proxy=True)
            with pytest.raises((TimeoutError, OSError)):
                opener.open(f"https://127.0.0.1:{port}/", timeout=5.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
    finally:
        for sock in accepted:
            sock.close()
        srv.close()
        thread.join(timeout=2.0)


def test_invalid_business_or_agent_not_persisted_to_projects_json(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / ".ingatan.toml").write_text(
        'business = "../evil"\nagent = "asisten"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="Invalid business name"):
        resolve_scope(proj, env={"INGATAN_HOME": str(home)})
    assert not (home / "projects.json").exists()

    (home / "config.toml").write_text('allowed_businesses = ["tokoku"]\n', encoding="utf-8")
    (proj / ".ingatan.toml").write_text('agent = "BAD AGENT"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid agent name"):
        resolve_allowed_businesses(proj, env={"INGATAN_HOME": str(home)})
    assert not (home / "projects.json").exists()


def test_remember_project_choice_concurrent_and_atomic(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    configs: list[Path] = []
    for i in range(10):
        folder = tmp_path / f"repo-{i}"
        folder.mkdir()
        cfg = folder / ".ingatan.toml"
        cfg.write_text(f'business = "toko-{i}"\nagent = "a1"\n', encoding="utf-8")
        configs.append(cfg)

    def worker(idx: int) -> None:
        remember_project_choice(home, configs[idx], business=f"toko-{idx}", agent="a1")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(len(configs))))

    data = json.loads((home / "projects.json").read_text(encoding="utf-8"))
    assert len(data) == len(configs)
    assert not list(home.glob("*.tmp"))
    if os.name != "nt":
        assert stat.S_IMODE((home / "projects.json").stat().st_mode) == 0o600


def test_configfile_apply_uses_private_atomic_temp_file(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    assert configfile.apply(cfg, "embeddings", "provider", "local") is True
    assert not list(tmp_path.glob("*.tmp"))
    if os.name != "nt":
        assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
        cfg.chmod(0o640)
        assert configfile.apply(cfg, "embeddings", "threads", 4) is True
        assert stat.S_IMODE(cfg.stat().st_mode) == 0o640
