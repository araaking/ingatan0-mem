"""TDD tests for P0.1: L0 abstract progressive disclosure and RecallLedger upgrades."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from typer.testing import CliRunner

try:
    from mcp import Client
except ImportError as exc:  # pragma: no cover
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import facts, search
from ingatan.cli import app
from ingatan.mcp.server import build_server
from ingatan.scope import Context
from ingatan.search.assemble import RecallLedger, assemble_recall, fact_fingerprint


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def _text(res: Any) -> str:
    return "\n".join(part.text for part in res.content if part.type == "text")


def test_l0_abstract_rendering_and_details_true_full_text(ctx: Context) -> None:
    first_sentence = "Harga kopi susu arabika naik menjadi Rp 22.000 per gelas di toko utama"
    second_sentence = (
        "Keputusan ini berlaku mulai awal bulan depan setelah evaluasi biaya biji dan susu."
    )
    res = facts.remember(
        ctx,
        f"{first_sentence}. {second_sentence}",
        keywords=["kopi", "harga", "arabika"],
        tier="business",
        category="rule",
        pinned=True,
    )
    assert res.fact_id is not None

    long_single = " ".join(["Prosedur kalibrasi mesin espresso harian"] * 8)
    res2 = facts.remember(
        ctx,
        long_single,
        keywords=["espresso", "kalibrasi"],
        tier="business",
        check_conflicts=False,
    )
    assert res2.fact_id is not None

    async def go() -> tuple[str, str, str, str]:
        async with Client(build_server(ctx)) as client:
            l0 = _text(
                await client.call_tool("recall", {"query": "kopi arabika", "details": False})
            )
            l2 = _text(await client.call_tool("recall", {"query": "kopi arabika", "details": True}))
            l0_long = _text(
                await client.call_tool("recall", {"query": "kalibrasi espresso", "details": False})
            )
            l2_long = _text(
                await client.call_tool("recall", {"query": "kalibrasi espresso", "details": True})
            )
            return l0, l2, l0_long, l2_long

    l0, l2, l0_long, l2_long = _run(go())

    assert first_sentence in l0
    assert second_sentence not in l0
    assert "… [L0]" in l0
    assert "| rule | pinned" in l0

    assert second_sentence in l2
    assert "[L0]" not in l2

    # Long single sentence is capped to <=140 chars in abstract body + marker.
    hit_line = next(line for line in l0_long.splitlines() if line.startswith(f"[{res2.fact_id}]"))
    body_part = hit_line.split("] ", 1)[1].split("… [L0]", 1)[0]
    assert len(body_part) <= 140
    assert "… [L0]" in hit_line
    assert long_single in l2_long


def test_recall_ledger_l0_to_l2_upgrade_and_l2_to_l0_skip(ctx: Context) -> None:
    res = facts.remember(
        ctx,
        "Jadwal pengiriman kurir setiap Selasa dan Jumat. Harap siapkan paket sebelum jam 14.00.",
        keywords=["jadwal", "kurir", "pengiriman"],
        tier="business",
    )
    assert res.fact_id is not None
    fid = res.fact_id

    async def go() -> tuple[str, str, str, str]:
        async with Client(build_server(ctx)) as client:
            first_l0 = _text(
                await client.call_tool(
                    "recall", {"query": "jadwal kurir", "details": False, "skip_served": True}
                )
            )
            second_l0 = _text(
                await client.call_tool(
                    "recall", {"query": "jadwal kurir", "details": False, "skip_served": True}
                )
            )
            upgrade_l2 = _text(
                await client.call_tool(
                    "recall", {"query": "jadwal kurir", "details": True, "skip_served": True}
                )
            )
            after_l2_l0 = _text(
                await client.call_tool(
                    "recall", {"query": "jadwal kurir", "details": False, "skip_served": True}
                )
            )
            return first_l0, second_l0, upgrade_l2, after_l2_l0

    first_l0, second_l0, upgrade_l2, after_l2_l0 = _run(go())

    assert "… [L0]" in first_l0
    assert "Harap siapkan paket" not in first_l0

    # Second L0 call skips already-shown L0 hit.
    assert f"already shown in this session: {fid}" in second_l0
    assert "… [L0]" not in second_l0

    # Subsequent details=True must NOT skip an L0-only hit: returns full text and upgrades to L2.
    assert "Harap siapkan paket sebelum jam 14.00." in upgrade_l2
    assert "already shown in this session:" not in upgrade_l2

    # Once shown at L2, subsequent details=False IS skipped.
    assert f"already shown in this session: {fid}" in after_l2_l0
    assert "Harap siapkan paket" not in after_l2_l0


def test_fact_fingerprint_backward_compatible_and_ledger_unit() -> None:
    hit = search.FactHit(
        "f_000000000001",
        "Kalimat pertama. Kalimat kedua cukup panjang.",
        "business",
        {},
        "2026-11-11",
        "valid",
        [],
        [],
        1.0,
        abstract="Kalimat pertama",
    )
    fp_default = fact_fingerprint(hit)
    fp_l2 = fact_fingerprint(hit, detail="L2")
    fp_l0 = fact_fingerprint(hit, detail="L0")
    assert fp_default == fp_l2
    assert fp_l0 != fp_l2

    ledger = RecallLedger()
    ledger.record(hit.id, fp_l0)
    assert ledger.was_shown(hit.id, fp_l0) is True
    assert ledger.was_shown(hit.id, fp_l2) is False

    ledger.record(hit.id, fp_l2)
    assert ledger.was_shown(hit.id, fp_l2) is True
    assert ledger.was_shown(hit.id, fp_l0) is True

    # Recording L0 again with same content must not downgrade L2 back to L0.
    ledger.record(hit.id, fp_l0)
    assert ledger.was_shown(hit.id, fp_l2) is True


def test_max_tokens_four_tier_degradation_full_compact_abstract_id_only() -> None:
    topics = [
        ("kopi arabika", "gilingan halus mesin espresso utama", "suhu air sembilan dua derajat"),
        ("teh hijau", "seduhan daun pucuk pilihan pagi", "waktu seduh tiga menit tepat"),
        ("roti gandum", "pemanggangan oven rak tengah sore", "adonan ragi alami dua belas jam"),
        ("gula aren", "penyaringan nira segar kemasan botol", "simpan ruang sejuk bebas lembap"),
        ("susu segar", "pasteurisasi harian suhu rendah pagi", "cek tanggal kedaluwarsa tiap rak"),
        ("kemasan dus", "lapisan pelindung antiair kirim luar", "lakban ganda sudut kanan kiri"),
    ]
    hits = [
        search.FactHit(
            id=f"f_{i:012x}",
            text=f"Prosedur {a}: {b}. Catatan lanjutan {c} agar mutu terjaga.",
            tier="business",
            source={"agent": "asisten"},
            date="2026-11-11",
            status="valid",
            entities=[],
            keywords=[],
            score=1.0 - i * 0.01,
            abstract=f"Prosedur {a}: {b}",
        )
        for i, (a, b, c) in enumerate(topics)
    ]
    res = search.RecallResult(facts=hits)

    def fmt_full(h: search.FactHit) -> str:
        return (
            f"[{h.id}] {h.text}\n"
            f"  status: {h.status} | tier: {h.tier} | date: {h.date} | "
            "source: asisten, document: panduan-operasional-standar-harian-tokoku-cabang-utama.md"
        )

    def fmt_compact(h: search.FactHit) -> str:
        return f"[{h.id}] {h.text} ({h.status})"

    def fmt_abstract(h: search.FactHit) -> str:
        return f"[{h.id}] {h.abstract}… [L0] ({h.status})"

    # Budget fits hit[0] full, hit[1] compact, hit[2] abstract, and spills hit[3..] to id_only.
    budget_chars = (
        len(fmt_full(hits[0]))
        + 2
        + len(fmt_compact(hits[1]))
        + 1
        + len(fmt_abstract(hits[2]))
        + 1
        + 36
    )
    plan = assemble_recall(
        res,
        max_tokens=(budget_chars + 3) // 4,
        format_full=fmt_full,
        format_compact=fmt_compact,
        format_abstract=fmt_abstract,
        format_related=lambda h: f"[{h.id}] {h.text}",
        format_note=lambda n: n.text,
    )
    assert [h.id for h in plan.full] == [hits[0].id]
    assert [h.id for h in plan.compact] == [hits[1].id]
    assert [h.id for h in plan.abstract] == [hits[2].id]
    assert plan.id_only
    for h in plan.abstract:
        assert h.id in plan.rendered_ids


def test_cli_recall_no_details_renders_l0_abstract(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", ctx.scope.business)
    monkeypatch.setenv("INGATAN_AGENT", ctx.scope.agent)
    first_sentence = "Biaya kirim reguler Rp 12.000 per kilogram"
    second_sentence = "Berlaku untuk seluruh pengiriman dalam kota selama jam kerja."
    res = facts.remember(
        ctx,
        f"{first_sentence}. {second_sentence}",
        keywords=["ongkir", "kirim", "reguler"],
        tier="business",
    )
    assert res.fact_id is not None

    runner = CliRunner()
    out_l0 = runner.invoke(app, ["recall", "ongkir reguler", "--no-details"])
    assert out_l0.exit_code == 0, out_l0.output
    assert first_sentence in out_l0.output
    assert second_sentence not in out_l0.output
    assert "… [L0]" in out_l0.output

    out_l2 = runner.invoke(app, ["recall", "ongkir reguler"])
    assert out_l2.exit_code == 0, out_l2.output
    assert second_sentence in out_l2.output
