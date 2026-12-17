"""TDD tests for P0.5: brief() deduplication, per-business rules sync, and byte-scrub."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ingatan import brief, facts
from ingatan.brief.rules_file import rules_path, sync_rules_file
from ingatan.cli import app
from ingatan.scope import Scope, open_context, resolve_scope


def test_brief_deduplicates_stable_profile_from_tiers(ctx) -> None:
    r1 = facts.remember(
        ctx,
        "Selalu konfirmasi alamat pengiriman sebelum cetak resi.",
        keywords=["alamat", "resi"],
        category="rule",
        kind="stable",
        tier="business",
        pinned=True,
    )
    r2 = facts.remember(
        ctx,
        "Pemilik toko memilih bahasa Indonesia yang ringkas.",
        keywords=["bahasa", "ringkas"],
        category="preference",
        kind="stable",
        tier="global",
    )
    f1 = facts.remember(
        ctx,
        "Jam operasional toko Senin sampai Sabtu pukul 08.00-17.00.",
        keywords=["jam", "operasional"],
        tier="business",
    )
    assert r1.fact_id and r2.fact_id and f1.fact_id

    text = brief.build(ctx, offer_episodes=False)
    assert "## Stable profile" in text
    assert f"[{r1.fact_id}]" in text
    assert f"[{r2.fact_id}]" in text
    assert f"[{f1.fact_id}]" in text

    ids = re.findall(r"^- \[(f_[0-9a-f]{12})\]", text, re.MULTILINE)
    assert len(ids) == len(set(ids)), f"Duplicate fact IDs in brief: {ids}"
    assert text.count(f"[{r1.fact_id}]") == 1
    assert text.count(f"[{r2.fact_id}]") == 1


def test_per_business_rules_file_isolation(ingatan_home: Path) -> None:
    scope_a = Scope("toko-a", "asisten", ingatan_home)
    scope_b = Scope("toko-b", "asisten", ingatan_home)
    with open_context(scope_a) as ctx_a, open_context(scope_b) as ctx_b:
        facts.remember(
            ctx_a,
            "Aturan khusus toko-a: kirim sebelum jam 15.00.",
            keywords=["aturan"],
            category="rule",
            kind="stable",
            tier="business",
        )
        facts.remember(
            ctx_b,
            "Aturan khusus toko-b: tutup setiap hari Minggu.",
            keywords=["aturan"],
            category="rule",
            kind="stable",
            tier="business",
        )

        path_a = sync_rules_file(ctx_a)
        path_b = sync_rules_file(ctx_b)

    assert path_a == ingatan_home / "toko-a.AGENTS.md"
    assert path_b == ingatan_home / "toko-b.AGENTS.md"
    assert path_a != path_b
    assert not (ingatan_home / "AGENTS.md").exists()

    text_a = path_a.read_text(encoding="utf-8")
    text_b = path_b.read_text(encoding="utf-8")
    assert "toko-a" in text_a and "toko-b" not in text_a
    assert "toko-b" in text_b and "toko-a" not in text_b


def test_forget_removes_rules_file_leaving_zero_bytes(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "asisten", ingatan_home)
    marker = "zzmarkrule9911zz"
    with open_context(scope) as ctx:
        res = facts.remember(
            ctx,
            f"Aturan toko {marker} wajib diikuti.",
            keywords=["aturan", marker],
            category="rule",
            kind="stable",
            tier="business",
        )
        assert res.fact_id is not None
        gen_path = sync_rules_file(ctx)
        assert gen_path.exists()
        legacy_path = ingatan_home / "AGENTS.md"
        legacy_path.write_text(gen_path.read_text(encoding="utf-8"), encoding="utf-8")
        assert marker.encode("utf-8") in gen_path.read_bytes()

        facts.forget(ctx, res.fact_id, by_user=True)

        assert not gen_path.exists()
        assert not legacy_path.exists()
        for path in sorted(ingatan_home.rglob("*")):
            if path.is_file():
                assert marker.encode("utf-8") not in path.read_bytes(), (
                    f"Forgotten marker leaked in {path}"
                )


def test_forget_global_rule_removes_all_business_rules_files(ingatan_home: Path) -> None:
    marker = "zzglobalrule8822zz"
    scope_a = Scope("toko-a", "asisten", ingatan_home)
    scope_b = Scope("toko-b", "asisten", ingatan_home)
    with open_context(scope_a) as ctx_a, open_context(scope_b) as ctx_b:
        res = facts.remember(
            ctx_a,
            f"Aturan lintas toko {marker} berlaku untuk semua cabang.",
            keywords=["aturan", marker],
            category="rule",
            kind="stable",
            tier="global",
        )
        assert res.fact_id is not None
        path_a = sync_rules_file(ctx_a)
        path_b = sync_rules_file(ctx_b)
        assert marker.encode("utf-8") in path_a.read_bytes()
        assert marker.encode("utf-8") in path_b.read_bytes()

        facts.forget(ctx_a, res.fact_id, by_user=True)

        assert not path_a.exists()
        assert not path_b.exists()
        for path in sorted(ingatan_home.rglob("*")):
            if path.is_file():
                assert marker.encode("utf-8") not in path.read_bytes(), (
                    f"Forgotten global marker leaked in {path}"
                )


def test_sync_rules_file_config_and_cli_wiring(
    ingatan_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    base_proj = 'business = "tokoku"\nagent = "asisten"\n'
    (proj / ".ingatan.toml").write_text(base_proj, encoding="utf-8")

    # Off by default.
    assert resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)}).sync_rules_file is False

    # Project file cannot enable what home config kept off.
    (proj / ".ingatan.toml").write_text(
        base_proj + "[brief]\nsync_rules_file = true\n",
        encoding="utf-8",
    )
    assert resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)}).sync_rules_file is False

    # Home config enables it, and project file may disable it.
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[brief]\nsync_rules_file = true\n", encoding="utf-8")
    (proj / ".ingatan.toml").write_text(base_proj, encoding="utf-8")
    assert resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)}).sync_rules_file is True

    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "asisten"\n[brief]\nsync_rules_file = false\n',
        encoding="utf-8",
    )
    assert resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)}).sync_rules_file is False

    # Env var wins.
    assert (
        resolve_scope(
            proj, env={"INGATAN_HOME": str(ingatan_home), "INGATAN_SYNC_RULES_FILE": "1"}
        ).sync_rules_file
        is True
    )

    # CLI brief --sync-rules creates per-business rules file even when config is off.
    (ingatan_home / "config.toml").unlink()
    with open_context(Scope("tokoku", "asisten", ingatan_home)) as ctx:
        facts.remember(
            ctx,
            "Selalu lampirkan nomor invoice di resi.",
            keywords=["invoice"],
            category="rule",
            kind="stable",
            tier="business",
        )
        expected_path = rules_path(ctx)

    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    runner = CliRunner()
    res = runner.invoke(app, ["brief", "--sync-rules"])
    assert res.exit_code == 0, res.output
    assert expected_path.exists()
    assert "Selalu lampirkan nomor invoice di resi." in expected_path.read_text(encoding="utf-8")

    # CLI sleep syncs rules file when sync_rules_file is enabled.
    expected_path.unlink()
    monkeypatch.setenv("INGATAN_SYNC_RULES_FILE", "1")
    sleep_res = runner.invoke(app, ["sleep"])
    assert sleep_res.exit_code == 0, sleep_res.output
    assert expected_path.exists()
    assert "Selalu lampirkan nomor invoice di resi." in expected_path.read_text(encoding="utf-8")
