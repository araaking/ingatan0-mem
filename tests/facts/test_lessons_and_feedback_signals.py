from __future__ import annotations

from datetime import datetime, timezone

import pytest
from tests.conftest import InsertFact, MakeContext

from ingatan.facts.feedback_signals import (
    FailureWindowTracker,
    cap_trace_tail,
    classify_user_feedback,
    context_hash,
)
from ingatan.facts.lessons import build_lessons, render_lessons_markdown

REF = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)


def _insert_feedback(
    conn,
    *,
    fact_id: str,
    outcome: str,
    agent: str = "claude-code",
    session: str | None = None,
    ts: str = "2026-11-11T08:00:00Z",
) -> None:
    conn.execute(
        "INSERT INTO fact_feedback (fact_id, outcome, reason, agent, session, ts) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (fact_id, outcome, "", agent, session, ts),
    )


def test_lessons_sections_time_decay_and_byte_stability(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    ctx = make_ctx(agent="agent-a", business="tokoku")
    f_pref_fb = insert_fact(
        ctx.business,
        id="f_000000000001",
        text="Gunakan sync_report.py untuk rekap mingguan",
        tier="business",
        agent="agent-a",
        valid_from="2026-11-01T09:00:00Z",
    )
    _insert_feedback(ctx.business, fact_id=f_pref_fb, outcome="helpful", session="s1")
    _insert_feedback(ctx.business, fact_id=f_pref_fb, outcome="helpful", session="s2")
    # Duplicate rating in same session must not inflate corroboration count.
    _insert_feedback(ctx.business, fact_id=f_pref_fb, outcome="helpful", session="s2")

    f_pref_user = insert_fact(
        ctx.business,
        id="f_000000000002",
        text="Ongkir flat toko-a Rp15.000",
        tier="business",
        agent="agent-a",
        evidence="user_confirmed",
        valid_from="2026-11-10T09:00:00Z",
    )
    f_pref_tool = insert_fact(
        ctx.business,
        id="f_000000000003",
        text="Versi Python minimal 3.10",
        tier="business",
        agent="agent-a",
        evidence="tool_verified",
        valid_from="2026-11-09T09:00:00Z",
    )
    f_tentative = insert_fact(
        ctx.business,
        id="f_000000000004",
        text="Jadwal backup pukul 02.00 WIB",
        tier="business",
        agent="agent-a",
        valid_from="2026-11-05T09:00:00Z",
    )
    _insert_feedback(ctx.business, fact_id=f_tentative, outcome="helpful", session="s1")

    # Contested by mixed feedback: old helpful vs fresh misleading -> verdict "dead end".
    f_contested_fb = insert_fact(
        ctx.business,
        id="f_000000000005",
        text="Endpoint lama /v1/sync masih aktif",
        tier="business",
        agent="agent-a",
        valid_from="2026-08-01T09:00:00Z",
    )
    _insert_feedback(
        ctx.business,
        fact_id=f_contested_fb,
        outcome="helpful",
        session="old",
        ts="2026-08-11T09:00:00Z",
    )
    _insert_feedback(
        ctx.business,
        fact_id=f_contested_fb,
        outcome="misleading",
        session="new",
        ts="2026-11-10T09:00:00Z",
    )

    # Contested by open conflict.
    f_conf_a = insert_fact(
        ctx.business,
        id="f_000000000006",
        text="Jam buka toko-b 08.00",
        tier="business",
        agent="agent-a",
    )
    f_conf_b = insert_fact(
        ctx.business,
        id="f_000000000007",
        text="Jam buka toko-b 09.00",
        tier="business",
        agent="agent-a",
    )
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
        (f_conf_a, f_conf_b, "2026-11-11T08:00:00Z"),
    )

    # Retracted correction.
    f_retracted = insert_fact(
        ctx.business,
        id="f_000000000008",
        text="Diskon akhir pekan 50%",
        tier="business",
        agent="agent-a",
        valid_to="2026-11-10T09:00:00Z",
        retracted_at="2026-11-10T09:00:00Z",
        retract_reason="Salah salin dari promo tahun lalu",
    )

    # Recurring recall misses -> Known dead ends.
    ctx.business.execute(
        "INSERT INTO recall_misses (key, words, n, first_at, last_at) VALUES (?, ?, ?, ?, ?)",
        ("k_api", '["api","token"]', 4, "2026-11-01T00:00:00Z", "2026-11-10T00:00:00Z"),
    )
    ctx.business.execute(
        "INSERT INTO recall_misses (key, words, n, first_at, last_at) VALUES (?, ?, ?, ?, ?)",
        ("k_kurir", "tarif kurir", 2, "2026-11-02T00:00:00Z", "2026-11-09T00:00:00Z"),
    )
    ctx.business.commit()

    report_1 = build_lessons(ctx, reference=REF, half_life_days=30.0, min_corroboration=2)
    report_2 = build_lessons(ctx, reference=REF, half_life_days=30.0, min_corroboration=2)
    md_1 = render_lessons_markdown(report_1)
    md_2 = render_lessons_markdown(report_2)

    assert md_1 == md_2
    assert md_1.endswith("\n") and not md_1.endswith("\n\n")
    for heading in (
        "## Preferred sources",
        "## Tentative",
        "## Contested",
        "## Known dead ends",
        "## Corrections",
    ):
        assert heading in md_1

    assert {p.fact_id for p in report_1.preferred} == {f_pref_fb, f_pref_user, f_pref_tool}
    fb_entry = next(p for p in report_1.preferred if p.fact_id == f_pref_fb)
    assert fb_entry.pos == 2

    assert [t.fact_id for t in report_1.tentative] == [f_tentative]

    contested_map = {c.fact_id: c for c in report_1.contested}
    assert set(contested_map) == {f_contested_fb, f_conf_a, f_conf_b}
    assert contested_map[f_contested_fb].verdict == "dead end"
    assert contested_map[f_contested_fb].score < 0
    assert contested_map[f_conf_a].conflict_with == (f_conf_b,)
    assert contested_map[f_conf_a].verdict == "even"

    assert [d.key for d in report_1.dead_ends] == ["k_api", "k_kurir"]
    assert '"api token" (4× miss;' in md_1

    assert [c.fact_id for c in report_1.corrections] == [f_retracted]
    assert "Salah salin dari promo tahun lalu" in md_1


def test_lessons_strict_scope_isolation_and_read_only(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    ctx_a = make_ctx(agent="agent-a", business="toko-a")
    ctx_b = make_ctx(agent="agent-b", business="toko-a")
    ctx_other_biz = make_ctx(agent="agent-a", business="toko-b")

    priv_ok = insert_fact(
        ctx_a.business,
        id="f_a00000000001",
        text="RAHASIA agent-a terverifikasi",
        tier="agent",
        agent="agent-a",
        evidence="user_confirmed",
    )
    _insert_feedback(ctx_a.business, fact_id=priv_ok, outcome="helpful", session="s1")

    priv_retracted = insert_fact(
        ctx_a.business,
        id="f_a00000000002",
        text="RAHASIA retraksi agent-a",
        tier="agent",
        agent="agent-a",
        valid_to="2026-11-10T09:00:00Z",
        retracted_at="2026-11-10T09:00:00Z",
        retract_reason="alasan rahasia agent-a",
    )

    biz_fact = insert_fact(
        ctx_a.business,
        id="f_a00000000003",
        text="Fakta bersama toko-a",
        tier="business",
        agent="agent-a",
        evidence="tool_verified",
    )
    # Artificial conflict linking business fact to agent-a's private fact must not leak to agent-b.
    ctx_a.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
        (biz_fact, priv_ok, "2026-11-11T08:00:00Z"),
    )

    other_fact = insert_fact(
        ctx_other_biz.business,
        id="f_b00000000001",
        text="Fakta eksklusif toko-b",
        tier="business",
        agent="agent-a",
        evidence="user_confirmed",
    )
    ctx_a.business.commit()
    ctx_other_biz.business.commit()

    before_changes = ctx_a.business.total_changes
    rep_b = build_lessons(ctx_b, reference=REF)
    md_b = render_lessons_markdown(rep_b)
    assert ctx_a.business.total_changes == before_changes

    assert "RAHASIA" not in md_b
    assert priv_ok not in md_b
    assert priv_retracted not in md_b
    assert "alasan rahasia" not in md_b
    assert "toko-b" not in md_b
    assert other_fact not in md_b
    assert biz_fact in md_b
    # Conflict with hidden private fact must not even show up as contested for agent-b.
    assert [p.fact_id for p in rep_b.preferred] == [biz_fact]
    assert rep_b.contested == ()

    rep_other = build_lessons(ctx_other_biz, reference=REF)
    assert [p.fact_id for p in rep_other.preferred] == [other_fact]

    # Deleting the private fact (simulating `forget`) removes it immediately on next build.
    ctx_a.business.execute("DELETE FROM facts WHERE id = ?", (priv_retracted,))
    ctx_a.business.commit()
    rep_a_after = build_lessons(ctx_a, reference=REF)
    assert "RAHASIA retraksi" not in render_lessons_markdown(rep_a_after)


def test_lessons_empty_renders_all_headings(make_ctx: MakeContext) -> None:
    ctx = make_ctx(agent="agent-a", business="tokoku")
    report = build_lessons(ctx, reference=REF)
    md = render_lessons_markdown(report)
    assert md.count("_None._") == 5
    assert "0 preferred · 0 tentative · 0 contested · 0 dead ends · 0 corrections" in md


@pytest.mark.parametrize(
    ("text", "shape", "prefer", "avoid"),
    [
        ("Use uv instead of pip.", "preference", "uv", "pip"),
        ("Use sync_report.py instead of report.py.", "preference", "sync_report.py", "report.py"),
        ("Prefer pnpm over npm", "preference", "pnpm", "npm"),
        ("don't use cron, use systemd", "preference", "systemd", "cron"),
        ("Pakai uv jangan pip", "preference", "uv", "pip"),
        ("Gunakan sync_report.py daripada report.py.", "preference", "sync_report.py", "report.py"),
        ("Jangan pakai npm, pakai pnpm!", "preference", "pnpm", "npm"),
        ("Next time: run ruff first", "preference", "run ruff first", None),
        ("Lain kali: cek log dulu", "preference", "cek log dulu", None),
        ("I prefer async here", "preference", None, None),
        ("Mending pakai cache", "preference", None, None),
        ("Wrong, try again", "negative", None, None),
        ("No, use apt-get", "negative", None, None),
        ("Salah, bukan itu", "negative", None, None),
        ("Kurang tepat", "negative", None, None),
        ("Great, thanks!", "positive", None, None),
        ("Bagus, terima kasih banyak", "positive", None, None),
        ("Mantap!", "positive", None, None),
        ("Run pytest now", "instruction", None, None),
        ("Jalankan migrasi database", "instruction", None, None),
        ("Budi mencatat jadwal pengiriman", "unknown", None, None),
        ("   ", "unknown", None, None),
    ],
)
def test_classify_user_feedback_bilingual(
    text: str,
    shape: str,
    prefer: str | None,
    avoid: str | None,
) -> None:
    res = classify_user_feedback(text)
    assert res.shape == shape
    assert res.prefer == prefer
    assert res.avoid == avoid
    if shape == "unknown" and not text.strip():
        assert res.confidence == 0.0
    else:
        assert 0.0 < res.confidence <= 1.0


def test_failure_window_tracker_burst_and_anti_flapping() -> None:
    tracker = FailureWindowTracker(failure_threshold=3, failure_window=5)
    key = context_hash("pip.install", "tokoku")
    assert len(key) == 16
    assert key == context_hash("pip.install", "tokoku")
    assert key != context_hash("pip.install", "toko-b")

    # 3 failures inside window of 5 steps with no success -> burst fires.
    assert tracker.record_failure("pip.install", "tokoku", step=1, error="e1") is None
    assert tracker.record_failure("pip.install", "tokoku", step=3, error="e2") is None
    burst = tracker.record_failure("pip.install", "tokoku", step=5, error="e3")
    assert burst is not None
    assert burst.context_hash == key
    assert burst.count == 3
    assert burst.window_start == 1
    assert burst.latest_step == 5
    assert [o.error for o in burst.occurrences] == ["e1", "e2", "e3"]

    # Anti-flapping guard: a success inside the active window suppresses burst.
    tracker.record_success("pip.install", "tokoku", step=4)
    assert tracker.record_failure("pip.install", "tokoku", step=6, error="e4") is None

    # Once the success ages out of the rolling window (step=9 -> window [5, 9]), burst re-arms.
    assert tracker.record_failure("pip.install", "tokoku", step=8, error="e5") is None
    rearmed = tracker.record_failure("pip.install", "tokoku", step=9, error="e6")
    assert rearmed is not None
    assert rearmed.window_start == 5
    assert [o.step for o in rearmed.occurrences] == [5, 6, 8, 9]

    # clear() drops both failure occurrences and success marker.
    tracker.clear(key)
    assert tracker.record_failure("pip.install", "tokoku", step=10) is None
    tracker.reset()

    with pytest.raises(ValueError, match="failure_threshold"):
        FailureWindowTracker(failure_threshold=0)
    with pytest.raises(ValueError, match="failure_window"):
        FailureWindowTracker(failure_window=0)


def test_cap_trace_tail_preserves_error_tail() -> None:
    assert cap_trace_tail("short error", 50) == "short error"
    assert cap_trace_tail("short", 0) == ""
    long_trace = ("header log line\n" * 10) + "MODULE_NOT_FOUND: foo"
    capped = cap_trace_tail(long_trace, 21)
    assert capped == "...MODULE_NOT_FOUND: foo"
