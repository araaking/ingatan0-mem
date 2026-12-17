"""Tests for PR #7 temporal reasoning: event_dates, intent router, CRT backfill, extract."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes, extract, facts, proposals, search, timeutil
from ingatan.extract import llm
from ingatan.integrations.claude_code import hooks
from ingatan.mcp.formatters import _render_recall
from ingatan.scope import Context, LlmConfig, Scope, open_context
from ingatan.search.router import classify_query_intent


def test_event_dates_hydration_and_render_recall_metadata(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
        res = facts.remember(
            ctx,
            "Kemarin migrasi server selesai.",
            keywords=["migrasi", "server"],
            tier="business",
            kind="stable",
        )
        assert res.fact_id is not None

        recalled = search.recall(ctx, "migrasi server", touch=False, notes_limit=0)
        assert len(recalled.facts) == 1
        hit = recalled.facts[0]
        assert hit.date == "2026-05-10"
        assert hit.event_dates == ("2026-05-09",)

        full_text, _ = _render_recall("migrasi server", recalled, False)
        assert "event_date: 2026-05-09 | recorded: 2026-05-10" in full_text

        compact_text, _ = _render_recall("migrasi server", recalled, False, compact=True)
        assert "| event_date: 2026-05-09)" in compact_text


def test_event_dates_hydration_fails_open_when_fact_dates_table_missing(
    ctx: Context,
) -> None:
    timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
    facts.remember(
        ctx,
        "Kemarin migrasi server selesai.",
        keywords=["migrasi", "server"],
        tier="business",
        kind="stable",
    )
    # Simulate a pre-0011/borrowed database lacking `fact_dates`.
    ctx.business.execute("DROP TABLE fact_dates")
    recalled = search.recall(ctx, "migrasi server", touch=False, notes_limit=0)
    assert len(recalled.facts) == 1
    assert recalled.facts[0].event_dates == ()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Apa urutan insiden server dari awal sampai akhir?", "temporal_sequence"),
        ("Tolong jelaskan kronologi kejadian kemaren.", "temporal_sequence"),
        ("Berapa hari antara peluncuran dan evaluasi?", "temporal_sequence"),
        ("In what order did the migrations happen?", "temporal_sequence"),
        ("Show the deployment timeline for tokoku.", "temporal_sequence"),
        ("How many days between starting pottery and finishing the vase?", "temporal_sequence"),
        ("Which happened first, the outage or the deploy?", "temporal_sequence"),
        ("Cek error sync_report.py", "identifier"),
        ("Siapa yang mengelola layanan vendor ekspedisi?", "multi_hop"),
        ("Apa preferensi pengiriman pelanggan Budi?", "preference"),
        ("Ongkir ke Bandung berapa?", "default"),
    ],
)
def test_classify_query_intent(query: str, expected: str) -> None:
    assert classify_query_intent(query) == expected


def test_temporal_sequence_render_sorts_chronologically_without_altering_recall_order(
    ingatan_home: Path,
) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        timeutil.set_now(datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc))
        f_jan = facts.remember(
            ctx,
            "Insiden jaringan di gudang terjadi pada 2026-01-10.",
            keywords=["insiden", "gudang"],
            tier="business",
            kind="stable",
        ).fact_id
        f_feb = facts.remember(
            ctx,
            "Insiden listrik di gudang terjadi pada 2026-02-15.",
            keywords=["insiden", "gudang"],
            tier="business",
            kind="stable",
        ).fact_id
        # Newest event matches extra query words ("urutan", "insiden", "gudang") so it gets
        # the highest RRF score in search.recall(), yet should render LAST chronologically.
        f_mar = facts.remember(
            ctx,
            "Insiden server gudang urutan terbaru tercatat pada 2026-03-20.",
            keywords=["insiden", "gudang", "urutan"],
            tier="business",
            kind="stable",
        ).fact_id
        assert f_jan and f_feb and f_mar

        query = "Apa urutan insiden gudang dari awal sampai akhir?"
        res = search.recall(ctx, query, limit=5, touch=False, notes_limit=0)
        assert res.facts[0].id == f_mar

        rendered, _ = _render_recall(query, res, False)
        assert "(ordered chronologically for timeline accuracy):" in rendered
        pos_jan = rendered.index(f"[{f_jan}]")
        pos_feb = rendered.index(f"[{f_feb}]")
        pos_mar = rendered.index(f"[{f_mar}]")
        assert pos_jan < pos_feb < pos_mar
        # Rendering did not mutate res.facts in place.
        assert res.facts[0].id == f_mar


def test_out_of_order_backfill_source_date_does_not_beat_newer_correction(
    ctx: Context,
) -> None:
    # April correction was recorded first (in April).
    timeutil.set_now(datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc))
    april_fact = facts.remember(
        ctx,
        "Tarif reguler kurir ke Bandung adalah Rp 18.000 per kg.",
        keywords=["tarif", "kurir", "bandung"],
        entities=["Bandung"],
        tier="business",
        kind="volatile",
        source={"date": "2026-04-01"},
    ).fact_id

    # In June, a March session is backfilled out-of-order with source.date=2026-03-01.
    timeutil.set_now(datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc))
    march_backfill = facts.remember(
        ctx,
        "Tarif reguler kurir ke Bandung adalah Rp 14.000 per kg.",
        keywords=["tarif", "kurir", "bandung"],
        entities=["Bandung"],
        tier="business",
        kind="volatile",
        source={"date": "2026-03-01"},
    ).fact_id
    assert april_fact and march_backfill

    # Ensure open conflict pair exists between them.
    pair = ctx.business.execute(
        "SELECT 1 FROM conflicts WHERE resolved_at IS NULL "
        "AND ((fact_a = ? AND fact_b = ?) OR (fact_a = ? AND fact_b = ?))",
        (april_fact, march_backfill, march_backfill, april_fact),
    ).fetchone()
    if pair is None:
        ctx.business.execute(
            "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
            (april_fact, march_backfill, "2026-06-01T09:00:00Z"),
        )

    hits = search.recall(ctx, "tarif kurir Bandung", touch=False).facts
    assert [h.id for h in hits] == [april_fact, march_backfill]


def test_extract_anchors_relative_dates_before_numbers_guard_not_tripped(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    object.__setattr__(
        ctx, "scope", Scope("tokoku", "claude-a", ctx.scope.home, llm=LlmConfig("ollama", "m"))
    )
    timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
    episodes.record(
        ctx,
        "Kemarin Budi deploy sync_report.py dengan 3 pekerja.",
        "Baik, sudah dicatat.",
        session="s1",
    )

    def fake_chat(_cfg: Any, _sys: str, _user: str) -> str:
        return json.dumps(
            {
                "facts": [
                    {
                        "text": "Kemarin Budi deploy sync_report.py dengan 3 pekerja.",
                        "keywords": ["deploy", "sync_report.py"],
                        "entities": ["Budi"],
                        "kind": "stable",
                    },
                    {
                        # Hallucinated number (99 not in episode) must still be rejected.
                        "text": "Kemarin ada 99 pekerja deploy sync_report.py.",
                        "keywords": ["deploy"],
                        "entities": ["Budi"],
                        "kind": "stable",
                    },
                ]
            }
        )

    monkeypatch.setattr(llm, "chat", fake_chat)
    report = extract.extract_pending(ctx)
    assert (report.episodes_read, report.proposed, report.rejected) == (1, 1, 1)
    [pending] = proposals.pending(ctx)
    assert pending.text == "Kemarin Budi deploy sync_report.py dengan 3 pekerja. [ref:2026-05-09]"


def test_hook_save_directive_anchors_remember_but_not_timeless_rule(
    ingatan_home: Path,
) -> None:
    timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
    scope = Scope("tokoku", "claude-code", ingatan_home, timezone="UTC")

    note_rem = hooks._save_directive(  # pyright: ignore[reportPrivateUsage]
        scope, "s1", "Ingat: kemarin Budi deploy sync_report.py ke staging"
    )
    assert note_rem is not None
    note_rule = hooks._save_directive(  # pyright: ignore[reportPrivateUsage]
        scope, "s1", "Mulai hari ini selalu pakai rupiah untuk semua harga"
    )
    assert note_rule is not None

    with open_context(scope) as ctx:
        rows = ctx.business.execute("SELECT text, category FROM facts ORDER BY seq").fetchall()
    assert len(rows) == 2
    assert rows[0]["category"] == "fact"
    assert rows[0]["text"] == "kemarin Budi deploy sync_report.py ke staging [ref:2026-05-09]"
    assert rows[1]["category"] == "rule"
    assert "[ref:" not in rows[1]["text"]
