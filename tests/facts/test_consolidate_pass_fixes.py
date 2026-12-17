"""F13 review fixes: pass expiry, read-only preview, no names in `passes`, cursor, failed LLM."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ingatan import audit, episodes, facts, timeutil
from ingatan.cli.commands import app as cli_app
from ingatan.errors import IngatanError, ValidationError
from ingatan.extract import llm
from ingatan.extract.consolidate import consolidate_with_llm
from ingatan.facts.consolidate import finish_pass, is_due, preview_work, start_pass
from ingatan.scope import ConsolidateConfig, Scope, open_context

T0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)


def _scope(home: Path, agent: str = "claude-a", **cfg: Any) -> Scope:
    opts: dict[str, Any] = {"min_new_facts": 1, "min_hours": 0, **cfg}
    return Scope(
        "tokoku",
        agent,
        home,
        consolidate=ConsolidateConfig(enabled=True, **opts),
    )


def _group(ctx: Any, entity: str, n: int, tag: str) -> list[str]:
    ids: list[str] = []
    for i in range(n):
        r = facts.remember(
            ctx,
            f"Catatan {tag} pelanggan {entity} nomor {i} tentang pesanan kopi.",
            keywords=[tag, f"k{i}"],
            entities=[entity],
            tier="business",
            check_conflicts=False,
        )
        assert r.fact_id
        ids.append(r.fact_id)
    return ids


def _pass_rows(ctx: Any) -> list[Any]:
    return ctx.business.execute("SELECT * FROM passes ORDER BY id").fetchall()


# ---- A1 ------------------------------------------------------------------------------------


def test_open_pass_expires_and_names_itself(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        work = start_pass(ctx)
        with pytest.raises(ValidationError) as err:
            facts.remember(ctx, "Fakta biasa tanpa sumber.", keywords=["biasa"], tier="business")
        assert f"#{work.pass_id}" in str(err.value)
        assert f"consolidate_done(pass_id={work.pass_id})" in str(err.value)
        assert audit.active_pass_id(ctx) == work.pass_id

        timeutil.set_now(T0 + timedelta(seconds=audit.PASS_OPEN_TTL_SECONDS + 1))
        assert audit.active_pass_id(ctx) is None
        ok = facts.remember(ctx, "Fakta biasa tanpa sumber.", keywords=["biasa"], tier="business")
        assert ok.fact_id
        # The write is not tagged with the expired pass.
        assert audit.entries(ctx, pass_id=work.pass_id) == []
        # A new pass still abandons the expired one.
        again = start_pass(ctx)
        rows = _pass_rows(ctx)
        assert [r["status"] for r in rows] == ["abandoned", "open"]
        assert again.pass_id == rows[1]["id"]


def test_episode_digest_is_allowed_inside_an_open_pass(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        ep = episodes.record(ctx, "Bukan begitu, jam tutup jam 20.00.", "Baik, dicatat.")
        start_pass(ctx)
        res = facts.remember(
            ctx, "Toko tutup jam 20.00.", keywords=["jam", "tutup"], tier="business", episode=ep
        )
        assert res.fact_id


def test_bare_consolidate_is_a_read_only_preview(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        _group(ctx, "Sari", 3, "sari")
        text = preview_work(ctx, token_budget=2000)
        assert "preview" in text and "--start" in text and "Sari" in text
        assert _pass_rows(ctx) == []
    runner = CliRunner()
    args = ["--business", "tokoku", "--agent", "claude-a"]
    res = runner.invoke(cli_app, ["consolidate", *args])
    assert res.exit_code == 0, res.output
    assert "preview" in res.output and "Sari" in res.output
    with open_context(_scope(ingatan_home)) as ctx:
        assert _pass_rows(ctx) == []
        assert audit.active_pass_id(ctx) is None
    res = runner.invoke(cli_app, ["consolidate", "--start", *args])
    assert res.exit_code == 0, res.output
    assert "# Consolidation pass #1" in res.output
    with open_context(_scope(ingatan_home)) as ctx:
        assert [r["status"] for r in _pass_rows(ctx)] == ["open"]


# ---- A2 ------------------------------------------------------------------------------------


def test_forget_leaves_no_entity_or_slot_name_in_passes(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    ids: list[str] = []
    with open_context(_scope(ingatan_home)) as ctx:
        ids += _group(ctx, "Budi Santoso", 3, "orang")
        for i in range(3):
            r = facts.remember(
                ctx,
                f"Harga paket kopi versi {i} berubah lagi.",
                keywords=["harga", f"v{i}"],
                tier="business",
                slot="harga:paket-a",
                check_conflicts=False,
            )
            assert r.fact_id
            ids.append(r.fact_id)
        work = start_pass(ctx)
        assert {g.kind for g in work.groups} == {"entity", "slot"}
        counts = json.loads(_pass_rows(ctx)[0]["counts"])
        assert len(counts["group_keys"]) == 2
        for fid in ids:
            facts.forget(ctx, fid, by_user=True)
    needles = [b"budi santoso", b"harga:paket-a"]
    for path in sorted(ingatan_home.rglob("*")):
        if path.is_file():
            data = path.read_bytes().lower()
            for needle in needles:
                assert needle not in data, f"{needle!r} left in {path.name}"


# ---- A3 ------------------------------------------------------------------------------------


def test_cursor_moves_with_no_group_so_it_is_not_due_again(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home, min_hours=24)) as ctx:
        facts.remember(
            ctx,
            "Stok robusta tersisa 10 kg.",
            keywords=["stok"],
            tier="business",
            kind="volatile",
            review_after="2026-10-20",
        )
        timeutil.set_now(T0 + timedelta(hours=25))
        assert is_due(ctx).due is True
        work = start_pass(ctx)
        assert work.groups == ()
        finish_pass(ctx, work.pass_id)
        timeutil.set_now(T0 + timedelta(hours=50))
        status = is_due(ctx)
        assert status.new_facts == 0
        assert status.due is False


def test_group_cut_by_the_budget_is_offered_next_time(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        big = _group(ctx, "Sari", 4, "sari")
        small = _group(ctx, "Dini", 3, "dini")
        full = preview_work(ctx, token_budget=2000)
        assert "Sari" in full and "Dini" in full
        first = start_pass(ctx, token_budget=190)
        assert [g.label for g in first.groups] == ["Sari"]
        assert first.truncated
        finish_pass(ctx, first.pass_id)
        carried = json.loads(_pass_rows(ctx)[0]["counts"])["carry"]
        assert len(carried) == 1 and carried[0]["kind"] == "entity"
        assert sorted(carried[0]["ids"]) == sorted(small)
        assert "Dini" not in json.dumps(carried)

        second = start_pass(ctx)
        assert [g.label for g in second.groups] == ["Dini"]
        assert set(second.groups[0].fact_ids) == set(small)
        assert not set(big) & {i for g in second.groups for i in g.fact_ids}
        finish_pass(ctx, second.pass_id)
        third = start_pass(ctx)
        assert third.groups == ()


def test_carry_drops_a_group_that_lost_facts(ingatan_home: Path) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        _group(ctx, "Sari", 4, "sari")
        small = _group(ctx, "Dini", 3, "dini")
        first = start_pass(ctx, token_budget=190)
        finish_pass(ctx, first.pass_id)
        facts.forget(ctx, small[0], by_user=True)
        assert start_pass(ctx).groups == ()


def test_three_abandoned_passes_release_the_cursor_and_keep_the_carry(
    ingatan_home: Path,
) -> None:
    timeutil.set_now(T0)
    with open_context(_scope(ingatan_home)) as ctx:
        _group(ctx, "Sari", 4, "sari")
        small = _group(ctx, "Dini", 3, "dini")
        for _ in range(3):
            work = start_pass(ctx, token_budget=190)
            assert [g.label for g in work.groups] == ["Sari"]
        # An abandoned pass does not move the cursor: the group is shown again until released.
        assert max(r["cursor_seq"] for r in _pass_rows(ctx)) == 0
        fourth = start_pass(ctx)
        assert [g.label for g in fourth.groups] == ["Dini"]
        assert set(fourth.groups[0].fact_ids) == set(small)
        assert fourth.cursor_seq > 0


# ---- A4 ------------------------------------------------------------------------------------


def _fake_llm(monkeypatch: pytest.MonkeyPatch, answer: str | Exception) -> None:
    def chat(*_a: Any, **_k: Any) -> str:
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(llm, "ensure_configured", lambda _cfg: None)
    monkeypatch.setattr(llm, "model_label", lambda _cfg: "fake-model")
    monkeypatch.setattr(llm, "chat", chat)


@pytest.mark.parametrize("answer", ["this is not json at all {", RuntimeError("boom")])
def test_llm_failure_abandons_the_pass_and_keeps_the_work(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch, answer: str | Exception
) -> None:
    timeutil.set_now(T0)
    _fake_llm(monkeypatch, answer)
    with open_context(_scope(ingatan_home)) as ctx:
        _group(ctx, "Sari", 3, "sari")
        with pytest.raises(IngatanError, match="abandoned"):
            consolidate_with_llm(ctx)
        row = _pass_rows(ctx)[0]
        assert row["status"] == "abandoned" and row["cursor_seq"] == 0
        assert len(start_pass(ctx).groups) == 1


def test_llm_success_closes_the_pass_as_done(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeutil.set_now(T0)
    _fake_llm(monkeypatch, '{"summaries": []}')
    with open_context(_scope(ingatan_home)) as ctx:
        _group(ctx, "Sari", 3, "sari")
        report = consolidate_with_llm(ctx)
        assert report.pass_id == 1
        row = _pass_rows(ctx)[0]
        assert row["status"] == "done" and row["cursor_seq"] > 0
