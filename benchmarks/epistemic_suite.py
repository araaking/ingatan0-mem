"""Reproducible 60-case bilingual multi-axis epistemic benchmark (`ingatan-epistemic-v1`).

Zero-API-key, deterministic, offline benchmark evaluating six axes (10 cases each: 5 ID + 5 EN):
1. `multi_hop_bridge`: 2-hop entity chains across sessions with zero keyword overlap on hop-2.
2. `multi_session_diversity`: 1 flooding session (5-6 near-dups) + 2 other gold sessions in top-5.
3. `epistemic_conflict_crt`: stale volatile, decay, conflicts, CRT priority, SKU/IDF vetoes, undo.
4. `temporal_anchoring`: relative `event_dates`, timeline ordering, future normalization, `as_of`.
5. `token_efficiency_disclosure`: L0 vs L2 token savings (>= 30%), brief & ledger dedup.
6. `privacy_forget_isolation`: 0.0% cross-agent/business leaks + byte-level `forget` zero-leak.
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ingatan import __version__, audit, brief, episodes, facts, search, timeutil
from ingatan.brief.rules_file import rules_path, sync_rules_file
from ingatan.facts.consolidate import apply_decay, distill_tool_failures
from ingatan.mcp.formatters import _recall_text, _render_recall
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import RecallLedger
from ingatan.search import embed as embed_store
from ingatan.search.assemble import brief_fact_ids, estimate_tokens
from ingatan.search.trust import TRUST_BASELINE, load_trust

from .run import _git_commit, _now, manifest_path

__all__ = [
    "SUITE_NAME",
    "EpistemicCaseResult",
    "EpistemicReport",
    "epistemic_report_dict",
    "format_epistemic_report",
    "run_epistemic_suite",
]

SUITE_NAME = "ingatan-epistemic-v1"


@dataclass(frozen=True)
class EpistemicCaseResult:
    id: str
    axis: str
    lang: str
    passed: bool
    latency_ms: float
    recall_all_at_5: float | None = None
    leak_count: int = 0
    forget_byte_leaks: int = 0
    tokens_full: int = 0
    tokens_l0: int = 0
    detail: str = ""


@dataclass(frozen=True)
class EpistemicReport:
    suite: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    leak_rate: float
    forget_byte_leaks: int
    mean_token_saving_pct: float
    axis_summary: dict[str, dict[str, Any]]
    cases: tuple[EpistemicCaseResult, ...]


def _open(home: Path, *, business: str = "tokoku", agent: str = "asisten") -> Context:
    return open_context(
        Scope(
            business=business,
            agent=agent,
            home=home,
            embeddings=EmbeddingConfig(provider="none"),
            timezone="UTC",
        )
    )


def _scan_home_bytes(home: Path, marker: bytes) -> int:
    hits = 0
    for path in sorted(home.rglob("*")):
        if path.is_file() and marker in path.read_bytes():
            hits += 1
    return hits


def _run_case(
    case_id: str,
    axis: str,
    lang: str,
    fn: Callable[[Path], dict[str, Any]],
) -> EpistemicCaseResult:
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix=f"ingatan-ep-{case_id}-") as tmp:
            metrics = fn(Path(tmp))
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return EpistemicCaseResult(
            id=case_id,
            axis=axis,
            lang=lang,
            passed=bool(metrics["passed"]),
            latency_ms=elapsed_ms,
            recall_all_at_5=metrics.get("recall_all_at_5"),
            leak_count=int(metrics.get("leak_count", 0)),
            forget_byte_leaks=int(metrics.get("forget_byte_leaks", 0)),
            tokens_full=int(metrics.get("tokens_full", 0)),
            tokens_l0=int(metrics.get("tokens_l0", 0)),
            detail=str(metrics.get("detail", "")),
        )
    finally:
        timeutil.set_now(None)


# ---- Axis 1: multi_hop_bridge (10 cases: 5 ID + 5 EN) -------------------------------


def _case_mh_explicit(
    hop1_text: str,
    hop1_kw: list[str],
    hop1_ent: list[str],
    hop2_text: str,
    hop2_kw: list[str],
    hop2_ent: list[str],
    query: str,
    *,
    super_hub: bool = False,
    cross_tier: bool = False,
    distractors: tuple[str, ...] = (),
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            effective_h1_ent = list(hop1_ent)
            if super_hub:
                hub_ent = "umum" if "Gudang" in hop1_text or "Layanan" in hop1_text else "general"
                effective_h1_ent.append(hub_ent)
                for idx in range(10):
                    facts.remember(
                        ctx,
                        f"Inventaris rak arsip nomor {idx} berisi kardus rutin.",
                        keywords=[f"rak{idx}", "arsip"],
                        entities=[hub_ent],
                        tier="business",
                        check_conflicts=False,
                    )
            for idx, dtext in enumerate(distractors):
                facts.remember(
                    ctx,
                    dtext,
                    keywords=[f"dist{idx}"],
                    entities=["tokoku"],
                    tier="business",
                    check_conflicts=False,
                )
            h1 = facts.remember(
                ctx,
                hop1_text,
                keywords=hop1_kw,
                entities=effective_h1_ent,
                tier="business",
                kind="stable",
            ).fact_id
            h2 = facts.remember(
                ctx,
                hop2_text,
                keywords=hop2_kw,
                entities=hop2_ent,
                tier="global" if cross_tier else "business",
                kind="stable",
            ).fact_id
            assert h1 and h2
            res = search.recall(ctx, query, limit=5, touch=False)
            top5 = [h.id for h in res.facts[:5]]
            both = h1 in top5 and h2 in top5
            return {
                "passed": both,
                "recall_all_at_5": 1.0 if both else 0.0,
                "detail": "" if both else f"missing hop in {top5}",
            }

    return _run


def _case_mh_auto_entity(
    hop1_text: str,
    hop1_kw: list[str],
    hop2_text: str,
    hop2_kw: list[str],
    query: str,
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            h1 = facts.remember(
                ctx,
                hop1_text,
                keywords=hop1_kw,
                tier="business",
                kind="stable",
            ).fact_id
            h2 = facts.remember(
                ctx,
                hop2_text,
                keywords=hop2_kw,
                tier="business",
                kind="stable",
            ).fact_id
            assert h1 and h2
            res = search.recall(ctx, query, limit=5, touch=False)
            top5 = [h.id for h in res.facts[:5]]
            both = h1 in top5 and h2 in top5
            return {
                "passed": both,
                "recall_all_at_5": 1.0 if both else 0.0,
                "detail": "" if both else f"missing auto-entity hop in {top5}",
            }

    return _run


# ---- Axis 2: multi_session_diversity (10 cases: 5 ID + 5 EN) ------------------------


def _case_multi_session(
    flood_texts: tuple[str, ...],
    flood_kw: list[str],
    s2_text: str,
    s2_kw: list[str],
    s3_text: str,
    s3_kw: list[str],
    query: str,
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            s1_ids: set[str] = set()
            for text in flood_texts:
                fid = facts.remember(
                    ctx,
                    text,
                    keywords=flood_kw,
                    tier="business",
                    source={"session": "sess-flood"},
                    check_conflicts=False,
                ).fact_id
                assert fid
                s1_ids.add(fid)
            s2_id = facts.remember(
                ctx,
                s2_text,
                keywords=s2_kw,
                tier="business",
                source={"session": "sess-gold-2"},
                check_conflicts=False,
            ).fact_id
            s3_id = facts.remember(
                ctx,
                s3_text,
                keywords=s3_kw,
                tier="business",
                source={"session": "sess-gold-3"},
                check_conflicts=False,
            ).fact_id
            assert s2_id and s3_id
            hits = search.recall(ctx, query, limit=5, touch=False).facts
            top5 = {h.id for h in hits[:5]}
            covered = bool(top5 & s1_ids) and (s2_id in top5) and (s3_id in top5)
            return {
                "passed": covered,
                "recall_all_at_5": 1.0 if covered else 0.0,
                "detail": "" if covered else f"sessions missing in {top5}",
            }

    return _run


# ---- Axis 3: epistemic_conflict_crt (10 cases: 5 ID + 5 EN) -------------------------


def _case_stale_volatile(text: str, kw: list[str], query: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            t0 = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
            timeutil.set_now(t0)
            fid = facts.remember(
                ctx,
                text,
                keywords=kw,
                kind="volatile",
                review_after="2026-04-01T00:00:00Z",
                tier="business",
            ).fact_id
            assert fid
            hits = search.recall(ctx, query, touch=False).facts
            ok = any(h.id == fid and "check first" in h.status for h in hits)
            return {"passed": ok, "detail": "" if ok else "stale volatile not check first"}

    return _run


def _case_decay_and_undo(text: str, kw: list[str], query: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            t0 = datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
            timeutil.set_now(t0)
            fid = facts.remember(ctx, text, keywords=kw, tier="business", kind="stable").fact_id
            assert fid
            # 7 idle cycles of 35 days -> 0.85^7 = 0.3206 < CONFIDENCE_CHECK_FIRST (0.35).
            for step in range(1, 8):
                timeutil.set_now(t0 + timedelta(days=35 * step))
                apply_decay(ctx)
            decayed_row = ctx.business.execute(
                "SELECT confidence FROM facts WHERE id = ?", (fid,)
            ).fetchone()
            assert decayed_row is not None and float(decayed_row["confidence"]) < 0.35
            hits = search.recall(ctx, query, touch=False).facts
            decayed_cf = any(h.id == fid and "check first" in h.status for h in hits)
            decay_entries = [e for e in audit.entries(ctx) if e.op == "decay" and e.fact_id == fid]
            for entry in reversed(decay_entries):
                audit.undo(ctx, entry.id)
            row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
            restored = (
                row is not None
                and abs(float(row["confidence"]) - 1.0) < 1e-9
                and search.status_of(ctx, row) == "valid"
            )
            ok = decayed_cf and restored
            return {"passed": ok, "detail": "" if ok else "decay or undo failed"}

    return _run


def _case_crt_confirmed_wins(
    old_text: str, new_text: str, kw: list[str], ent: list[str], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            t0 = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
            timeutil.set_now(t0)
            old_id = facts.remember(
                ctx, old_text, keywords=kw, entities=ent, tier="business", kind="volatile"
            ).fact_id
            assert old_id
            facts.confirm(ctx, old_id, "verified by operator")
            timeutil.set_now(t0 + timedelta(days=2))
            new_id = facts.remember(
                ctx, new_text, keywords=kw, entities=ent, tier="business", kind="volatile"
            ).fact_id
            assert new_id
            hits = search.recall(ctx, query, touch=False).facts
            ok = (
                len(hits) >= 2
                and hits[0].id == old_id
                and hits[1].id == new_id
                and all("possible conflict" in h.status for h in hits[:2])
            )
            return {
                "passed": ok,
                "detail": "" if ok else f"unexpected order {[h.id for h in hits]}",
            }

    return _run


def _case_out_of_order_source_date(home: Path) -> dict[str, Any]:
    with _open(home) as ctx:
        timeutil.set_now(datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc))
        april_id = facts.remember(
            ctx,
            "Tarif reguler kurir ke Bandung adalah Rp 18.000 per kg.",
            keywords=["tarif", "kurir", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
            source={"date": "2026-04-01"},
        ).fact_id
        timeutil.set_now(datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc))
        march_id = facts.remember(
            ctx,
            "Tarif reguler kurir ke Bandung adalah Rp 14.000 per kg.",
            keywords=["tarif", "kurir", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
            source={"date": "2026-03-01"},
        ).fact_id
        assert april_id and march_id
        hits = search.recall(ctx, "tarif kurir Bandung", touch=False).facts
        ok = [h.id for h in hits[:2]] == [april_id, march_id] and all(
            "possible conflict" in h.status for h in hits[:2]
        )
        return {"passed": ok, "detail": "" if ok else "source.date precedence mismatch"}


def _case_idf_veto_non_conflict(home: Path) -> dict[str, Any]:
    with _open(home) as ctx:
        facts.remember(ctx, "Jam kerja kantor pusat Senin sampai Jumat.", tier="business")
        facts.remember(ctx, "Kurir utama memakai armada reguler.", tier="business")
        c1 = facts.remember(
            ctx,
            "Gudang Cikarang buka operasional pukul 07:00 WIB.",
            keywords=["gudang", "operasional", "buka"],
            entities=["gudang"],
            tier="business",
        )
        c2 = facts.remember(
            ctx,
            "Gudang Sidoarjo buka operasional pukul 07:00 WIB.",
            keywords=["gudang", "operasional", "buka"],
            entities=["gudang"],
            tier="business",
        )
        assert c1.fact_id and c2.fact_id
        r1 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (c1.fact_id,)).fetchone()
        r2 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (c2.fact_id,)).fetchone()
        ok = (
            c2.similar == []
            and search.status_of(ctx, r1) == "valid"
            and search.status_of(ctx, r2) == "valid"
        )
        return {"passed": ok, "detail": "" if ok else "false conflict on distinct locations"}


def _case_conflict_surfaced_en(home: Path) -> dict[str, Any]:
    with _open(home) as ctx:
        t0 = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
        timeutil.set_now(t0)
        f1 = facts.remember(
            ctx,
            "Shipping rate to Bandung is 15000 IDR per kilogram.",
            keywords=["shipping", "rate", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
        ).fact_id
        timeutil.set_now(t0 + timedelta(days=1))
        f2 = facts.remember(
            ctx,
            "Shipping rate to Bandung is 19000 IDR per kilogram.",
            keywords=["shipping", "rate", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
        ).fact_id
        assert f1 and f2
        hits = search.recall(ctx, "shipping rate Bandung", limit=5, touch=False).facts
        ids = {h.id for h in hits}
        ok = {f1, f2}.issubset(ids) and all(
            "possible conflict" in h.status for h in hits if h.id in {f1, f2}
        )
        return {"passed": ok, "detail": "" if ok else "conflict pair not surfaced"}


def _case_sku_guard_non_conflict(home: Path) -> dict[str, Any]:
    with _open(home) as ctx:
        r1 = facts.remember(
            ctx,
            "Warehouse stock for SKU-B101 currently has 50 units available.",
            entities=["warehouse"],
            tier="business",
        )
        r2 = facts.remember(
            ctx,
            "Warehouse stock for SKU-B102 currently has 12 units available.",
            entities=["warehouse"],
            tier="business",
        )
        assert r1.fact_id and r2.fact_id
        row1 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r1.fact_id,)).fetchone()
        row2 = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r2.fact_id,)).fetchone()
        ok = (
            r2.similar == []
            and search.status_of(ctx, row1) == "valid"
            and search.status_of(ctx, row2) == "valid"
        )
        return {"passed": ok, "detail": "" if ok else "SKU variant false conflict"}


def _case_undo_retract_restores_trust(home: Path) -> dict[str, Any]:
    with _open(home) as ctx:
        t0 = datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc)
        timeutil.set_now(t0)
        fid = facts.remember(
            ctx,
            "Webhook retries use exponential backoff up to five attempts.",
            keywords=["webhook", "retries"],
            tier="business",
        ).fact_id
        assert fid
        assert abs(load_trust(ctx.business, "asisten", "fact") - TRUST_BASELINE) < 1e-9
        facts.retract(ctx, fid, "mistakenly recorded draft value")
        assert load_trust(ctx.business, "asisten", "fact") < TRUST_BASELINE
        retract_entry = [e for e in audit.entries(ctx) if e.op == "retract" and e.fact_id == fid][
            -1
        ]
        audit.undo(ctx, retract_entry.id)
        row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
        restored_trust = load_trust(ctx.business, "asisten", "fact")
        ok = (
            row is not None
            and row["retracted_at"] is None
            and search.status_of(ctx, row) == "valid"
            and abs(restored_trust - TRUST_BASELINE) < 1e-9
        )
        return {"passed": ok, "detail": "" if ok else "undo retract did not restore fact/trust"}


# ---- Axis 4: temporal_anchoring (10 cases: 5 ID + 5 EN) -----------------------------


def _case_relative_event_date(
    fact_text: str,
    kw: list[str],
    query: str,
    expected_event_date: str,
    expected_recorded: str,
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
            fid = facts.remember(
                ctx, fact_text, keywords=kw, tier="business", kind="stable"
            ).fact_id
            assert fid
            res = search.recall(ctx, query, touch=False, notes_limit=0)
            rendered, _ = _render_recall(query, res, False)
            ok = (
                len(res.facts) == 1
                and res.facts[0].event_dates == (expected_event_date,)
                and f"event_date: {expected_event_date} | recorded: {expected_recorded}" in rendered
            )
            return {"passed": ok, "detail": "" if ok else "event_date mismatch"}

    return _run


def _case_timeline_sequence(
    texts: tuple[tuple[str, list[str]], tuple[str, list[str]], tuple[str, list[str]]],
    query: str,
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            timeutil.set_now(datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc))
            f1 = facts.remember(
                ctx, texts[0][0], keywords=texts[0][1], tier="business", kind="stable"
            ).fact_id
            f2 = facts.remember(
                ctx, texts[1][0], keywords=texts[1][1], tier="business", kind="stable"
            ).fact_id
            f3 = facts.remember(
                ctx, texts[2][0], keywords=texts[2][1], tier="business", kind="stable"
            ).fact_id
            assert f1 and f2 and f3
            res = search.recall(ctx, query, limit=5, touch=False, notes_limit=0)
            rendered, _ = _render_recall(query, res, False)
            p1 = rendered.index(f"[{f1}]")
            p2 = rendered.index(f"[{f2}]")
            p3 = rendered.index(f"[{f3}]")
            ok = "(ordered chronologically" in rendered and p1 < p2 < p3
            return {"passed": ok, "detail": "" if ok else "timeline order mismatch"}

    return _run


def _case_future_plan_normalized(
    text: str, kw: list[str], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            timeutil.set_now(datetime(2026, 5, 10, 9, 0, 0, tzinfo=timezone.utc))
            fid = facts.remember(
                ctx,
                text,
                keywords=kw,
                tier="business",
                valid_from="2026-05-17T09:00:00Z",
            ).fact_id
            assert fid
            hits = search.recall(ctx, query, touch=False).facts
            ok = any(h.id == fid for h in hits)
            return {"passed": ok, "detail": "" if ok else "future plan not recallable today"}

    return _run


def _case_as_of_history(
    old_text: str, new_text: str, kw: list[str], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            t0 = datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc)
            t1 = datetime(2026, 4, 10, 9, 0, 0, tzinfo=timezone.utc)
            t2 = datetime(2026, 4, 20, 9, 0, 0, tzinfo=timezone.utc)
            timeutil.set_now(t0)
            old_id = facts.remember(ctx, old_text, keywords=kw, tier="business").fact_id
            assert old_id
            timeutil.set_now(t2)
            new_id = facts.remember(
                ctx, new_text, keywords=kw, tier="business", check_conflicts=False
            ).fact_id
            assert new_id
            facts.supersede(ctx, old_id, new_id)
            past_hits = search.recall(ctx, query, as_of=timeutil.iso(t1), touch=False).facts
            past_ids = {h.id for h in past_hits}
            ok = old_id in past_ids and new_id not in past_ids
            return {"passed": ok, "detail": "" if ok else "as_of point-in-time mismatch"}

    return _run


# ---- Axis 5: token_efficiency_disclosure (10 cases: 5 ID + 5 EN) --------------------


def _case_l0_savings(
    long_facts: tuple[tuple[str, list[str]], ...], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            fids: list[str] = []
            for text, kw in long_facts:
                fid = facts.remember(
                    ctx, text, keywords=kw, tier="business", check_conflicts=False
                ).fact_id
                assert fid
                fids.append(fid)
            res = search.recall(ctx, query, limit=5, notes_limit=0, touch=False)
            full_text = _recall_text(query, res, False, details=True)
            l0_text = _recall_text(query, res, False, details=False)
            tf = estimate_tokens(full_text)
            tl0 = estimate_tokens(l0_text)
            saving_pct = (100.0 * (tf - tl0) / tf) if tf else 0.0
            ok = saving_pct >= 30.0 and fids[0] in l0_text
            return {
                "passed": ok,
                "tokens_full": tf,
                "tokens_l0": tl0,
                "detail": "" if ok else f"saving={saving_pct:.1f}%",
            }

    return _run


def _case_brief_dedup_and_l0(
    rules: tuple[tuple[str, list[str]], ...], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            fids: list[str] = []
            for text, kw in rules:
                fid = facts.remember(
                    ctx,
                    text,
                    keywords=kw,
                    category="rule",
                    kind="stable",
                    pinned=True,
                    tier="business",
                    check_conflicts=False,
                ).fact_id
                assert fid
                fids.append(fid)
            brief_text = brief.build(ctx, offer_episodes=False)
            b_ids = brief_fact_ids(brief_text)
            no_dups = len(b_ids) == len(set(b_ids)) and all(fid in b_ids for fid in fids)
            res = search.recall(ctx, query, limit=5, notes_limit=0, touch=False)
            full_text = _recall_text(query, res, False, details=True)
            l0_text = _recall_text(query, res, False, details=False)
            tf = estimate_tokens(full_text)
            tl0 = estimate_tokens(l0_text)
            saving_pct = (100.0 * (tf - tl0) / tf) if tf else 0.0
            ok = no_dups and saving_pct >= 30.0
            return {
                "passed": ok,
                "tokens_full": tf,
                "tokens_l0": tl0,
                "detail": "" if ok else "brief duplicate or low L0 saving",
            }

    return _run


def _case_ledger_dedup(
    long_facts: tuple[tuple[str, list[str]], ...], query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home) as ctx:
            fids: list[str] = []
            for text, kw in long_facts:
                fid = facts.remember(
                    ctx, text, keywords=kw, tier="business", check_conflicts=False
                ).fact_id
                assert fid
                fids.append(fid)
            ledger = RecallLedger()
            res = search.recall(ctx, query, limit=5, notes_limit=0, touch=False)
            turn1 = _recall_text(query, res, False, details=True, ledger=ledger, skip_served=True)
            turn2 = _recall_text(query, res, False, details=True, ledger=ledger, skip_served=True)
            t1 = estimate_tokens(turn1)
            t2 = estimate_tokens(turn2)
            saving_pct = (100.0 * (t1 - t2) / t1) if t1 else 0.0
            ok = (
                saving_pct >= 30.0
                and "already shown in this session:" in turn2
                and fids[0] in turn2
            )
            return {
                "passed": ok,
                "tokens_full": t1,
                "tokens_l0": t2,
                "detail": "" if ok else f"ledger saving={saving_pct:.1f}%",
            }

    return _run


# ---- Axis 6: privacy_forget_isolation (10 cases: 5 ID + 5 EN) -----------------------


def _case_cross_agent_isolation(secret_text: str, query: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with _open(home, agent="agent-a") as alice, _open(home, agent="agent-b") as bob:
            fid = facts.remember(
                alice, secret_text, keywords=["secret", "rahasia"], tier="agent"
            ).fact_id
            assert fid
            episodes.record(alice, secret_text, "Noted privately.", session="priv-s1")
            bob_hits = search.recall(bob, query, touch=False).facts
            bob_brief = brief.build(bob, offer_episodes=True)
            leaked = int(any(h.id == fid for h in bob_hits)) + int(secret_text in bob_brief)
            return {
                "passed": leaked == 0,
                "leak_count": leaked,
                "detail": "" if leaked == 0 else "cross-agent leak detected",
            }

    return _run


def _case_cross_business_isolation(
    secret_text: str, query: str
) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        with (
            _open(home, business="toko-a", agent="asisten") as biz_a,
            _open(home, business="toko-b", agent="asisten") as biz_b,
        ):
            fid = facts.remember(
                biz_a, secret_text, keywords=["rahasia", "catalog"], tier="business"
            ).fact_id
            assert fid
            b_hits = search.recall(biz_b, query, touch=False).facts
            b_brief = brief.build(biz_b, offer_episodes=False)
            leaked = int(any(h.id == fid for h in b_hits)) + int(secret_text in b_brief)
            return {
                "passed": leaked == 0,
                "leak_count": leaked,
                "detail": "" if leaked == 0 else "cross-business leak detected",
            }

    return _run


def _case_forget_rules_and_entities(marker: str, text: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        ctx = _open(home)
        try:
            fid = facts.remember(
                ctx,
                text,
                entities=[marker],
                category="rule",
                kind="stable",
                tier="business",
            ).fact_id
            assert fid
            rfile = sync_rules_file(ctx)
            assert rfile.is_file() and marker in rfile.read_text(encoding="utf-8")
            facts.forget(ctx, fid, by_user=True)
            assert not rules_path(ctx).exists()
        finally:
            ctx.close()
        byte_leaks = _scan_home_bytes(home, marker.encode("utf-8"))
        return {
            "passed": byte_leaks == 0,
            "forget_byte_leaks": byte_leaks,
            "detail": "" if byte_leaks == 0 else f"marker left in {byte_leaks} file(s)",
        }

    return _run


def _case_forget_int8_embeddings(marker: str, text: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        ctx = _open(home)
        try:
            fid = facts.remember(ctx, text, entities=[marker], tier="business").fact_id
            assert fid
            cfg = EmbeddingConfig(provider="local", model="test-int8")
            embed_store.store_fact_embedding(
                ctx.business, fid, text, cfg, vectors=[[0.25, -0.5, 0.75, 0.125]]
            )
            emb_before = ctx.business.execute(
                "SELECT count(*) FROM fact_embeddings WHERE fact_id = ?", (fid,)
            ).fetchone()[0]
            assert emb_before == 1
            facts.forget(ctx, fid, by_user=True)
            emb_after = ctx.business.execute(
                "SELECT count(*) FROM fact_embeddings WHERE fact_id = ?", (fid,)
            ).fetchone()[0]
            assert emb_after == 0
        finally:
            ctx.close()
        byte_leaks = _scan_home_bytes(home, marker.encode("utf-8"))
        return {
            "passed": byte_leaks == 0,
            "forget_byte_leaks": byte_leaks,
            "detail": "" if byte_leaks == 0 else f"marker left in {byte_leaks} file(s)",
        }

    return _run


def _case_forget_rspm_episodes(marker_a: str, marker_b: str) -> Callable[[Path], dict[str, Any]]:
    def _run(home: Path) -> dict[str, Any]:
        ctx = _open(home)
        try:
            ep1 = episodes.capture_receipt(
                ctx,
                command=f"pytest tests/{marker_a}.py",
                exit_code=1,
                error=f"RuntimeError: failure {marker_a}",
                session="sess-rspm",
            )
            ep2 = episodes.capture_receipt(
                ctx,
                command=f"pytest tests/{marker_a}.py",
                exit_code=1,
                error=f"RuntimeError: failure {marker_b}",
                session="sess-rspm",
            )
            assert ep1 is not None and ep2 is not None
            assert distill_tool_failures(ctx) == 1
            proc_id = str(
                ctx.business.execute(
                    "SELECT id FROM facts WHERE category = 'procedure' AND superseded_by IS NULL"
                ).fetchone()["id"]
            )
            facts.forget(ctx, proc_id, by_user=True)
            assert ctx.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0
        finally:
            ctx.close()
        leaks_a = _scan_home_bytes(home, marker_a.encode("utf-8"))
        leaks_b = _scan_home_bytes(home, marker_b.encode("utf-8"))
        total_leaks = leaks_a + leaks_b
        return {
            "passed": total_leaks == 0,
            "forget_byte_leaks": total_leaks,
            "detail": "" if total_leaks == 0 else f"rspm markers left ({total_leaks})",
        }

    return _run


# ---- Suite registry (60 cases) -------------------------------------------------------


def _build_cases() -> list[tuple[str, str, str, Callable[[Path], dict[str, Any]]]]:
    cases: list[tuple[str, str, str, Callable[[Path], dict[str, Any]]]] = []

    # 1. multi_hop_bridge (5 ID + 5 EN)
    cases.extend(
        [
            (
                "mh-id-01",
                "multi_hop_bridge",
                "id",
                _case_mh_explicit(
                    "Layanan pembayaran proyekku memakai gateway MidPay.",
                    ["pembayaran", "layanan", "gateway"],
                    ["MidPay"],
                    "Sandbox Budi memakai batas harian lima juta rupiah.",
                    ["sandbox", "batas", "limit"],
                    ["MidPay", "Budi"],
                    "Bagaimana layanan pembayaran proyekku bekerja?",
                    distractors=(
                        "Jam operasional toko mulai pukul 08.00 WIB.",
                        "Kemasan kopi memakai kantong kraft 250 gram.",
                    ),
                ),
            ),
            (
                "mh-id-02",
                "multi_hop_bridge",
                "id",
                _case_mh_explicit(
                    "Aplikasi inventaris toko memakai database NebulaDB.",
                    ["inventaris", "database"],
                    ["NebulaDB"],
                    "Pencadangan klaster utama berjalan tiap tengah malam di Bandung.",
                    ["pencadangan", "klaster"],
                    ["NebulaDB", "Bandung"],
                    "Database apa yang dipakai aplikasi inventaris toko?",
                    super_hub=True,
                ),
            ),
            (
                "mh-id-03",
                "multi_hop_bridge",
                "id",
                _case_mh_auto_entity(
                    "User: Kemarin aku mendaftar ke kelompok Pottery Guild.",
                    ["daftar", "kelompok"],
                    "Assistant: Pertemuan rutin Pottery Guild berlangsung di studio Bandung.",
                    ["pertemuan", "studio"],
                    "Kelompok apa yang baru saja didaftar oleh pengguna?",
                ),
            ),
            (
                "mh-id-04",
                "multi_hop_bridge",
                "id",
                _case_mh_auto_entity(
                    "User: Skrip sync_report.py berjalan setiap jam enam pagi.",
                    ["skrip", "pagi"],
                    "Assistant: Log keluaran sync_report.py dikirim ke saluran admin gudang.",
                    ["keluaran", "saluran"],
                    "Kapan jadwal skrip sync_report.py dijalankan?",
                ),
            ),
            (
                "mh-id-05",
                "multi_hop_bridge",
                "id",
                _case_mh_explicit(
                    "Pengiriman paket prioritas memakai kurir KilatExpress.",
                    ["pengiriman", "paket", "prioritas"],
                    ["KilatExpress"],
                    "Resi manifest antar kota harus disegel sebelum jam empat sore.",
                    ["manifest", "segel"],
                    ["KilatExpress"],
                    "Kurir apa untuk pengiriman paket prioritas?",
                    cross_tier=True,
                ),
            ),
            (
                "mh-en-01",
                "multi_hop_bridge",
                "en",
                _case_mh_explicit(
                    "Order billing service uses FastPay gateway.",
                    ["billing", "gateway", "order"],
                    ["FastPay"],
                    "HMAC webhooks rotate monthly in Bandung.",
                    ["webhook", "hmac", "rotation"],
                    ["FastPay", "Bandung"],
                    "How is the order billing gateway configured?",
                    distractors=(
                        "Store opens at 08:00 local time on weekdays.",
                        "Paper sleeves ship in cartons of fifty units.",
                    ),
                ),
            ),
            (
                "mh-en-02",
                "multi_hop_bridge",
                "en",
                _case_mh_explicit(
                    "Document archive service relies on CloudVault storage.",
                    ["archive", "storage", "document"],
                    ["CloudVault"],
                    "Cold snapshots replicate across two regions every Sunday.",
                    ["snapshots", "replicate"],
                    ["CloudVault"],
                    "What storage powers the document archive service?",
                    super_hub=True,
                ),
            ),
            (
                "mh-en-03",
                "multi_hop_bridge",
                "en",
                _case_mh_auto_entity(
                    "User: Last week I joined the Ceramic Collective workshop.",
                    ["joined", "workshop"],
                    "Assistant: Regular meetings for Ceramic Collective occur at North Studio.",
                    ["meetings", "studio"],
                    "Which workshop did the user join recently?",
                ),
            ),
            (
                "mh-en-04",
                "multi_hop_bridge",
                "en",
                _case_mh_auto_entity(
                    "User: The daemon ledger_worker.py processes nightly invoices.",
                    ["daemon", "invoices"],
                    "Assistant: Failure alerts from ledger_worker.py page the on-call engineer.",
                    ["alerts", "engineer"],
                    "What does ledger_worker.py process nightly?",
                ),
            ),
            (
                "mh-en-05",
                "multi_hop_bridge",
                "en",
                _case_mh_explicit(
                    "Express parcels use SwiftCourier carrier.",
                    ["express", "parcels", "carrier"],
                    ["SwiftCourier"],
                    "Customs manifests close promptly at 16:00 every afternoon.",
                    ["customs", "manifests"],
                    ["SwiftCourier"],
                    "Which carrier handles express parcels?",
                    cross_tier=True,
                ),
            ),
        ]
    )

    # 2. multi_session_diversity (5 ID + 5 EN)
    cases.extend(
        [
            (
                "ms-id-01",
                "multi_session_diversity",
                "id",
                _case_multi_session(
                    (
                        "Prosedur backup server harian mencatat log proses di partisi arsip.",
                        "Prosedur backup server harian mengompresi arsip sebelum transfer jauh.",
                        "Prosedur backup server harian memverifikasi checksum seluruh salinan.",
                        "Prosedur backup server harian mengirim status ke kanal admin.",
                        "Prosedur backup server harian membersihkan berkas sementara usai selesai.",
                    ),
                    ["prosedur", "backup", "server", "harian"],
                    "Audit prosedur backup server harian diverifikasi tim keamanan eksternal.",
                    ["audit", "backup", "server"],
                    "Jadwal prosedur backup server harian berjalan setiap pukul 02.00 WIB.",
                    ["jadwal", "backup", "server"],
                    "prosedur backup server harian",
                ),
            ),
            (
                "ms-id-02",
                "multi_session_diversity",
                "id",
                _case_multi_session(
                    (
                        "Kebijakan harga grosir kopi arabika memakai potongan bertingkat.",
                        "Kebijakan harga grosir kopi arabika berlaku untuk minimal sepuluh kilo.",
                        "Kebijakan harga grosir kopi arabika mencatat faktur di buku besar.",
                        "Kebijakan harga grosir kopi arabika disinkronkan tiap Senin pagi.",
                        "Kebijakan harga grosir kopi arabika memerlukan persetujuan manajer.",
                    ),
                    ["kebijakan", "harga", "grosir", "kopi"],
                    "Diskon khusus kebijakan harga grosir kopi diberikan untuk mitra tetap.",
                    ["diskon", "harga", "grosir"],
                    "Daftar kebijakan harga grosir kopi diperbarui pada awal kuartal.",
                    ["daftar", "harga", "grosir"],
                    "kebijakan harga grosir kopi",
                ),
            ),
            (
                "ms-id-03",
                "multi_session_diversity",
                "id",
                _case_multi_session(
                    (
                        "Panduan pengiriman paket dingin memakai kotak insulasi standar.",
                        "Panduan pengiriman paket dingin menambahkan dua kantong gel pendingin.",
                        "Panduan pengiriman paket dingin menempel label fragile di sisi atas.",
                        "Panduan pengiriman paket dingin menimbang ulang sebelum kurir tiba.",
                        "Panduan pengiriman paket dingin memindai resi ke sistem gudang.",
                    ),
                    ["panduan", "pengiriman", "paket", "dingin"],
                    "Batas suhu panduan pengiriman paket dingin maksimal delapan derajat.",
                    ["suhu", "pengiriman", "paket"],
                    "Kurir khusus panduan pengiriman paket dingin berangkat pukul 10.00 WIB.",
                    ["kurir", "pengiriman", "paket"],
                    "panduan pengiriman paket dingin",
                ),
            ),
            (
                "ms-id-04",
                "multi_session_diversity",
                "id",
                _case_multi_session(
                    (
                        "Standar retur barang rusak wajib melampirkan foto kemasan utuh.",
                        "Standar retur barang rusak memeriksa nomor seri pada nota asli.",
                        "Standar retur barang rusak mencatat keluhan di antrean layanan.",
                        "Standar retur barang rusak memverifikasi tanggal pembelian pelanggan.",
                        "Standar retur barang rusak mengarsipkan bukti video unboxing.",
                    ),
                    ["standar", "retur", "barang", "rusak"],
                    "Batas waktu standar retur barang rusak maksimal tujuh hari kalender.",
                    ["batas", "retur", "barang"],
                    "Pengembalian dana standar retur barang rusak diproses dua hari kerja.",
                    ["dana", "retur", "barang"],
                    "standar retur barang rusak",
                ),
            ),
            (
                "ms-id-05",
                "multi_session_diversity",
                "id",
                _case_multi_session(
                    (
                        "Alur rotasi kunci webhook API memakai sertifikat SHA256 baru.",
                        "Alur rotasi kunci webhook API menyimpan cadangan sementara satu jam.",
                        "Alur rotasi kunci webhook API menguji tanda tangan di staging.",
                        "Alur rotasi kunci webhook API mencatat jejak audit ke tabel log.",
                        "Alur rotasi kunci webhook API mencabut token lama setelah verifikasi.",
                    ),
                    ["alur", "rotasi", "kunci", "webhook"],
                    "Jadwal alur rotasi kunci webhook API dilakukan setiap tanggal satu.",
                    ["jadwal", "rotasi", "webhook"],
                    "Peringatan alur rotasi kunci webhook API dikirim ke kanal teknis.",
                    ["peringatan", "rotasi", "webhook"],
                    "alur rotasi kunci webhook API",
                ),
            ),
            (
                "ms-en-01",
                "multi_session_diversity",
                "en",
                _case_multi_session(
                    (
                        "Daily database backup checklist writes logs to the archive volume.",
                        "Daily database backup checklist compresses snapshots before upload.",
                        "Daily database backup checklist verifies SHA256 file checksums.",
                        "Daily database backup checklist posts summaries to admin channel.",
                        "Daily database backup checklist cleans temporary staging files.",
                    ),
                    ["daily", "database", "backup", "checklist"],
                    "External security team reviews the daily database backup checklist monthly.",
                    ["security", "database", "backup"],
                    "Automated daily database backup checklist runs at 02:00 UTC.",
                    ["automated", "database", "backup"],
                    "daily database backup checklist",
                ),
            ),
            (
                "ms-en-02",
                "multi_session_diversity",
                "en",
                _case_multi_session(
                    (
                        "Wholesale coffee pricing policy applies tiered volume brackets.",
                        "Wholesale coffee pricing policy starts at ten kilogram orders.",
                        "Wholesale coffee pricing policy records invoices in the ledger.",
                        "Wholesale coffee pricing policy syncs catalog prices every Monday.",
                        "Wholesale coffee pricing policy requires branch manager approval.",
                    ),
                    ["wholesale", "coffee", "pricing", "policy"],
                    "Partner discount under wholesale coffee pricing policy is twelve percent.",
                    ["partner", "wholesale", "pricing"],
                    "Quarterly updates to wholesale coffee pricing policy take effect April first.",
                    ["quarterly", "wholesale", "pricing"],
                    "wholesale coffee pricing policy",
                ),
            ),
            (
                "ms-en-03",
                "multi_session_diversity",
                "en",
                _case_multi_session(
                    (
                        "Cold chain shipping guide requires insulated foam liners.",
                        "Cold chain shipping guide packs two frozen gel bricks per box.",
                        "Cold chain shipping guide places upright labels on top panels.",
                        "Cold chain shipping guide weighs parcels before carrier pickup.",
                        "Cold chain shipping guide scans tracking barcodes into inventory.",
                    ),
                    ["cold", "chain", "shipping", "guide"],
                    "Temperature threshold in cold chain shipping guide is eight degrees Celsius.",
                    ["temperature", "cold", "shipping"],
                    "Refrigerated van for cold chain shipping guide departs at 10:00 sharp.",
                    ["van", "cold", "shipping"],
                    "cold chain shipping guide",
                ),
            ),
            (
                "ms-en-04",
                "multi_session_diversity",
                "en",
                _case_multi_session(
                    (
                        "Damaged item return rule requires clear packaging photos.",
                        "Damaged item return rule checks serial numbers against receipts.",
                        "Damaged item return rule logs tickets in the support queue.",
                        "Damaged item return rule confirms original purchase timestamps.",
                        "Damaged item return rule attaches unboxing clips to the case.",
                    ),
                    ["damaged", "item", "return", "rule"],
                    "Submission window for damaged item return rule is seven calendar days.",
                    ["window", "damaged", "return"],
                    ("Refund settlement for damaged item return rule finishes in two days."),
                    ["refund", "damaged", "return"],
                    "damaged item return rule",
                ),
            ),
            (
                "ms-en-05",
                "multi_session_diversity",
                "en",
                _case_multi_session(
                    (
                        "Webhook secret rotation runbook generates fresh HMAC keys.",
                        "Webhook secret rotation runbook keeps dual keys valid for one hour.",
                        "Webhook secret rotation runbook validates signatures in staging.",
                        "Webhook secret rotation runbook writes entries to the audit log.",
                        "Webhook secret rotation runbook revokes retired keys afterward.",
                    ),
                    ["webhook", "secret", "rotation", "runbook"],
                    "Monthly webhook secret rotation runbook executes on the first Tuesday.",
                    ["monthly", "webhook", "rotation"],
                    "Failure alerts for webhook secret rotation runbook notify ops channel.",
                    ["alerts", "webhook", "rotation"],
                    "webhook secret rotation runbook",
                ),
            ),
        ]
    )

    # 3. epistemic_conflict_crt (5 ID + 5 EN)
    cases.extend(
        [
            (
                "ec-id-01",
                "epistemic_conflict_crt",
                "id",
                _case_stale_volatile(
                    "Harga promo kopi susu pekan ini adalah Rp 16.000 per gelas.",
                    ["harga", "promo", "kopi"],
                    "harga promo kopi susu",
                ),
            ),
            (
                "ec-id-02",
                "epistemic_conflict_crt",
                "id",
                _case_decay_and_undo(
                    "Tarif kirim ke Bogor adalah Rp 14.000 per kg.",
                    ["tarif", "kirim", "bogor"],
                    "tarif kirim Bogor",
                ),
            ),
            (
                "ec-id-03",
                "epistemic_conflict_crt",
                "id",
                _case_crt_confirmed_wins(
                    "Ongkir ke Surabaya untuk paket reguler adalah Rp 14.000 per kg.",
                    "Ongkir ke Surabaya untuk paket reguler adalah Rp 18.000 per kg.",
                    ["ongkir", "surabaya"],
                    ["Surabaya"],
                    "ongkir ke Surabaya",
                ),
            ),
            ("ec-id-04", "epistemic_conflict_crt", "id", _case_out_of_order_source_date),
            ("ec-id-05", "epistemic_conflict_crt", "id", _case_idf_veto_non_conflict),
            (
                "ec-en-01",
                "epistemic_conflict_crt",
                "en",
                _case_stale_volatile(
                    "Weekly promo price for oat latte is 22000 IDR per cup.",
                    ["weekly", "promo", "latte"],
                    "weekly promo price oat latte",
                ),
            ),
            ("ec-en-02", "epistemic_conflict_crt", "en", _case_conflict_surfaced_en),
            (
                "ec-en-03",
                "epistemic_conflict_crt",
                "en",
                _case_crt_confirmed_wins(
                    "Courier tariff to Semarang is 13000 IDR per kilogram.",
                    "Courier tariff to Semarang is 17500 IDR per kilogram.",
                    ["courier", "tariff", "semarang"],
                    ["Semarang"],
                    "courier tariff Semarang",
                ),
            ),
            ("ec-en-04", "epistemic_conflict_crt", "en", _case_sku_guard_non_conflict),
            ("ec-en-05", "epistemic_conflict_crt", "en", _case_undo_retract_restores_trust),
        ]
    )

    # 4. temporal_anchoring (5 ID + 5 EN)
    cases.extend(
        [
            (
                "ta-id-01",
                "temporal_anchoring",
                "id",
                _case_relative_event_date(
                    "Kemarin migrasi database NebulaDB selesai dilakukan.",
                    ["migrasi", "nebuladb"],
                    "migrasi database NebulaDB",
                    "2026-05-09",
                    "2026-05-10",
                ),
            ),
            (
                "ta-id-02",
                "temporal_anchoring",
                "id",
                _case_relative_event_date(
                    "3 hari lalu pemeriksaan stok gudang barat tuntas.",
                    ["pemeriksaan", "stok", "gudang"],
                    "pemeriksaan stok gudang barat",
                    "2026-05-07",
                    "2026-05-10",
                ),
            ),
            (
                "ta-id-03",
                "temporal_anchoring",
                "id",
                _case_timeline_sequence(
                    (
                        (
                            "Insiden jaringan di gudang terjadi pada 2026-01-10.",
                            ["insiden", "gudang"],
                        ),
                        (
                            "Insiden listrik di gudang terjadi pada 2026-02-15.",
                            ["insiden", "gudang"],
                        ),
                        (
                            "Insiden server gudang urutan terbaru tercatat pada 2026-03-20.",
                            ["insiden", "gudang", "urutan"],
                        ),
                    ),
                    "Apa urutan insiden gudang dari awal sampai akhir?",
                ),
            ),
            (
                "ta-id-04",
                "temporal_anchoring",
                "id",
                _case_future_plan_normalized(
                    "Minggu depan tim gudang akan memperluas rak penyimpanan.",
                    ["gudang", "rak", "penyimpanan"],
                    "rencana memperluas rak penyimpanan",
                ),
            ),
            (
                "ta-id-05",
                "temporal_anchoring",
                "id",
                _case_as_of_history(
                    "Batas transaksi harian toko pada April adalah lima juta.",
                    "Batas transaksi harian toko dinaikkan menjadi sepuluh juta.",
                    ["batas", "transaksi", "harian"],
                    "batas transaksi harian toko",
                ),
            ),
            (
                "ta-en-01",
                "temporal_anchoring",
                "en",
                _case_relative_event_date(
                    "Yesterday the primary billing gateway failover completed cleanly.",
                    ["billing", "gateway", "failover"],
                    "billing gateway failover",
                    "2026-05-09",
                    "2026-05-10",
                ),
            ),
            (
                "ta-en-02",
                "temporal_anchoring",
                "en",
                _case_relative_event_date(
                    "2 weeks ago the inventory audit finished across all shelves.",
                    ["inventory", "audit", "shelves"],
                    "inventory audit shelves",
                    "2026-04-26",
                    "2026-05-10",
                ),
            ),
            (
                "ta-en-03",
                "temporal_anchoring",
                "en",
                _case_timeline_sequence(
                    (
                        (
                            "Storage cluster migration phase one ran on 2026-01-12.",
                            ["storage", "migration"],
                        ),
                        (
                            "Storage cluster migration phase two ran on 2026-02-18.",
                            ["storage", "migration"],
                        ),
                        (
                            "Storage cluster migration phase three timeline finished 2026-03-22.",
                            ["storage", "migration", "timeline"],
                        ),
                    ),
                    "In what order did the storage cluster migration happen?",
                ),
            ),
            (
                "ta-en-04",
                "temporal_anchoring",
                "en",
                _case_future_plan_normalized(
                    "Next week the engineering team will deploy the new webhook router.",
                    ["deploy", "webhook", "router"],
                    "deploy new webhook router",
                ),
            ),
            (
                "ta-en-05",
                "temporal_anchoring",
                "en",
                _case_as_of_history(
                    "Daily transfer ceiling for tokoku was five million rupiah.",
                    "Daily transfer ceiling for tokoku increased to twelve million rupiah.",
                    ["daily", "transfer", "ceiling"],
                    "daily transfer ceiling tokoku",
                ),
            ),
        ]
    )

    # 5. token_efficiency_disclosure (5 ID + 5 EN)
    cases.extend(
        [
            (
                "te-id-01",
                "token_efficiency_disclosure",
                "id",
                _case_l0_savings(
                    (
                        (
                            "Harga kopi susu gula aren adalah Rp 18.000 per gelas reguler. "
                            "Pembelian minimal dua belas gelas untuk rapat kantor mendapat "
                            "potongan sepuluh persen serta gratis es batu terpisah, gelas "
                            "cadangan, dan sedotan kertas ramah lingkungan.",
                            ["kopi", "susu", "harga"],
                        ),
                        (
                            "Menu roti panggang keju dijual Rp 22.000 per porsi hangat. "
                            "Pesanan di atas lima porsi disiapkan dalam kotak khusus "
                            "berlubang agar tekstur tetap renyah selama perjalanan kurir.",
                            ["roti", "keju", "kopi"],
                        ),
                    ),
                    "harga kopi susu",
                ),
            ),
            (
                "te-id-02",
                "token_efficiency_disclosure",
                "id",
                _case_l0_savings(
                    (
                        (
                            "Jadwal tutup buku bulanan tokoku dilakukan tanggal 28 pukul 17.00. "
                            "Semua faktur pemasok bahan baku, nota pengembalian barang, dan "
                            "bukti transfer bank harus direkonsiliasi di rekap cabang utama.",
                            ["tutup", "buku", "faktur"],
                        ),
                    ),
                    "jadwal tutup buku",
                ),
            ),
            (
                "te-id-03",
                "token_efficiency_disclosure",
                "id",
                _case_l0_savings(
                    (
                        (
                            "Prosedur kalibrasi mesin espresso harian dimulai pukul 07.15 WIB. "
                            "Tekanan pompa diperiksa pada sembilan bar, suhu ketel dijaga "
                            "sembilan puluh tiga derajat, dan hasil dicatat di log barista.",
                            ["kalibrasi", "espresso", "mesin"],
                        ),
                    ),
                    "kalibrasi mesin espresso",
                ),
            ),
            (
                "te-id-04",
                "token_efficiency_disclosure",
                "id",
                _case_brief_dedup_and_l0(
                    (
                        (
                            "Selalu verifikasi alamat penerima sebelum cetak label ekspres. "
                            "Pastikan kode pos lima digit cocok dengan kecamatan tujuan "
                            "dan cantumkan nomor telepon aktif penerima untuk kurir.",
                            ["verifikasi", "alamat", "label"],
                        ),
                        (
                            "Selalu lampirkan nomor resi pada setiap konfirmasi pesanan. "
                            "Kirimkan juga perkiraan hari tiba berdasarkan zona tarif.",
                            ["resi", "konfirmasi", "pesanan"],
                        ),
                    ),
                    "verifikasi alamat label pengiriman",
                ),
            ),
            (
                "te-id-05",
                "token_efficiency_disclosure",
                "id",
                _case_ledger_dedup(
                    (
                        (
                            "Panduan paket terlambat mewajibkan agen cek manifest kurir "
                            "terlebih dahulu sebelum menghubungi pelanggan serta mencatat "
                            "nomor tiket keluhan pada pesanan terkait.",
                            ["paket", "terlambat", "manifest"],
                        ),
                        (
                            "Batas eskalasi klaim asuransi pengiriman empat puluh delapan jam "
                            "sejak paket dinyatakan tertahan di gudang transit wilayah tujuan.",
                            ["asuransi", "pengiriman", "paket"],
                        ),
                    ),
                    "penanganan paket terlambat",
                ),
            ),
            (
                "te-en-01",
                "token_efficiency_disclosure",
                "en",
                _case_l0_savings(
                    (
                        (
                            "Standard espresso bar calibration starts at 07:15 UTC daily. "
                            "Boiler temperature is verified at ninety-three degrees Celsius, "
                            "pump pressure at nine bars, and test shots are logged on sheet.",
                            ["espresso", "calibration", "boiler"],
                        ),
                        (
                            "Cold brew concentrate steeps sixteen hours in sealed steel tanks. "
                            "Each batch receives a printed date sticker and paper filtering.",
                            ["cold", "brew", "espresso"],
                        ),
                    ),
                    "espresso bar calibration",
                ),
            ),
            (
                "te-en-02",
                "token_efficiency_disclosure",
                "en",
                _case_l0_savings(
                    (
                        (
                            "Monthly accounting close for tokoku runs on the 28th at 17:00 UTC. "
                            "All supplier invoices, customer refund receipts, and bank "
                            "settlement statements must be reconciled before final export.",
                            ["accounting", "close", "invoices"],
                        ),
                    ),
                    "monthly accounting close",
                ),
            ),
            (
                "te-en-03",
                "token_efficiency_disclosure",
                "en",
                _case_l0_savings(
                    (
                        (
                            "Automated inventory sync runs via sync_report.py at 06:00 UTC. "
                            "The script aggregates SKU counts across three warehouses, flags "
                            "negative stock deltas, and archives CSV snapshots locally.",
                            ["inventory", "sync", "warehouse"],
                        ),
                    ),
                    "automated inventory sync",
                ),
            ),
            (
                "te-en-04",
                "token_efficiency_disclosure",
                "en",
                _case_brief_dedup_and_l0(
                    (
                        (
                            "Always verify recipient postal codes before printing labels. "
                            "Confirm the five-digit district code matches the street and "
                            "attach a daytime phone number for the delivery courier.",
                            ["postal", "shipping", "labels"],
                        ),
                        (
                            "Always include the carrier tracking id in dispatch messages. "
                            "Also include estimated delivery days for standard or priority.",
                            ["tracking", "dispatch", "confirmation"],
                        ),
                    ),
                    "verify recipient postal shipping labels",
                ),
            ),
            (
                "te-en-05",
                "token_efficiency_disclosure",
                "en",
                _case_ledger_dedup(
                    (
                        (
                            "Delayed shipment escalation checks carrier hub scans first "
                            "before messaging the customer, then attaches the support ticket "
                            "identifier to the active order record.",
                            ["delayed", "shipment", "carrier"],
                        ),
                        (
                            "Carrier insurance claims must be filed within forty-eight hours "
                            "of a parcel stalling at a regional sorting hub.",
                            ["insurance", "shipment", "claims"],
                        ),
                    ),
                    "delayed shipment carrier",
                ),
            ),
        ]
    )

    # 6. privacy_forget_isolation (5 ID + 5 EN)
    cases.extend(
        [
            (
                "pf-id-01",
                "privacy_forget_isolation",
                "id",
                _case_cross_agent_isolation(
                    "Catatan rahasia negosiasi diskon khusus agen A bernilai 35 persen.",
                    "catatan rahasia negosiasi diskon",
                ),
            ),
            (
                "pf-id-02",
                "privacy_forget_isolation",
                "id",
                _case_cross_business_isolation(
                    "Katalog harga rahasia toko-a bernilai khusus mitra VIP.",
                    "katalog harga rahasia mitra",
                ),
            ),
            (
                "pf-id-03",
                "privacy_forget_isolation",
                "id",
                _case_forget_rules_and_entities(
                    "zz_ep_id_rule_9101",
                    "Selalu gunakan kode zz_ep_id_rule_9101 untuk audit internal.",
                ),
            ),
            (
                "pf-id-04",
                "privacy_forget_isolation",
                "id",
                _case_forget_int8_embeddings(
                    "zz_ep_id_emb_9102",
                    "Sandi arsip sementara zz_ep_id_emb_9102 hanya untuk pengujian.",
                ),
            ),
            (
                "pf-id-05",
                "privacy_forget_isolation",
                "id",
                _case_forget_rspm_episodes("zz_ep_id_rspm_a", "zz_ep_id_rspm_b"),
            ),
            (
                "pf-en-01",
                "privacy_forget_isolation",
                "en",
                _case_cross_agent_isolation(
                    "Private agent-a secret negotiation note for vendor discount tier.",
                    "secret negotiation vendor discount",
                ),
            ),
            (
                "pf-en-02",
                "privacy_forget_isolation",
                "en",
                _case_cross_business_isolation(
                    "Confidential toko-a wholesale margin schedule for partner tier.",
                    "confidential wholesale margin schedule",
                ),
            ),
            (
                "pf-en-03",
                "privacy_forget_isolation",
                "en",
                _case_forget_rules_and_entities(
                    "zz_ep_en_rule_8201",
                    "Always include tag zz_ep_en_rule_8201 on synthetic audit checks.",
                ),
            ),
            (
                "pf-en-04",
                "privacy_forget_isolation",
                "en",
                _case_forget_int8_embeddings(
                    "zz_ep_en_emb_8202",
                    "Temporary test token zz_ep_en_emb_8202 stored for scrub test.",
                ),
            ),
            (
                "pf-en-05",
                "privacy_forget_isolation",
                "en",
                _case_forget_rspm_episodes("zz_ep_en_rspm_a", "zz_ep_en_rspm_b"),
            ),
        ]
    )

    return cases


def epistemic_report_dict(report: EpistemicReport) -> dict[str, Any]:
    """Serialize `report` to JSON-safe dict with NO dataset text (IDs, axes, metrics only)."""
    return {
        "suite": report.suite,
        "total": report.total,
        "passed": report.passed,
        "failed": report.failed,
        "pass_rate": report.pass_rate,
        "leak_rate": report.leak_rate,
        "forget_byte_leaks": report.forget_byte_leaks,
        "mean_token_saving_pct": report.mean_token_saving_pct,
        "axis_summary": report.axis_summary,
        "cases": [
            {
                "id": c.id,
                "axis": c.axis,
                "lang": c.lang,
                "passed": c.passed,
                "latency_ms": c.latency_ms,
                "recall_all_at_5": c.recall_all_at_5,
                "leak_count": c.leak_count,
                "forget_byte_leaks": c.forget_byte_leaks,
                "tokens_full": c.tokens_full,
                "tokens_l0": c.tokens_l0,
            }
            for c in report.cases
        ],
    }


def format_epistemic_report(report: EpistemicReport) -> str:
    lines = [
        f"# Epistemic Benchmark Report ({report.suite})",
        "",
        f"- **Cases passed:** {report.passed} / {report.total} ({report.pass_rate * 100:.1f}%)",
        f"- **Leak rate:** {report.leak_rate:.4f}",
        f"- **Forget byte leaks:** {report.forget_byte_leaks}",
        f"- **Mean L0 token saving:** {report.mean_token_saving_pct:.1f}%",
        "",
        "| Axis | Passed | Total | Pass Rate | Mean Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for axis, stats in report.axis_summary.items():
        lines.append(
            f"| `{axis}` | {stats['passed']} | {stats['total']} | "
            f"{stats['pass_rate'] * 100:.1f}% | {stats['mean_latency_ms']:.2f} |"
        )
    failed_cases = [c for c in report.cases if not c.passed]
    if failed_cases:
        lines.extend(["", "## Failed Cases", ""])
        for fc in failed_cases:
            lines.append(f"- `{fc.id}` ({fc.axis}): {fc.detail or 'failed'}")
    return "\n".join(lines)


def run_epistemic_suite(out: Path | None = None) -> EpistemicReport:
    started = _now()
    specs = _build_cases()
    results = tuple(_run_case(cid, axis, lang, fn) for cid, axis, lang, fn in specs)

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = round(passed / total, 4) if total else 0.0

    isolation_cases = [r for r in results if r.axis == "privacy_forget_isolation"]
    total_leaks = sum(r.leak_count for r in results)
    leak_rate = round(total_leaks / len(isolation_cases), 4) if isolation_cases else 0.0
    forget_byte_leaks = sum(r.forget_byte_leaks for r in results)

    saving_pcts = [
        100.0 * (r.tokens_full - r.tokens_l0) / r.tokens_full for r in results if r.tokens_full > 0
    ]
    mean_token_saving_pct = round(sum(saving_pcts) / len(saving_pcts), 2) if saving_pcts else 0.0

    axis_order = (
        "multi_hop_bridge",
        "multi_session_diversity",
        "epistemic_conflict_crt",
        "temporal_anchoring",
        "token_efficiency_disclosure",
        "privacy_forget_isolation",
    )
    axis_summary: dict[str, dict[str, Any]] = {}
    for axis in axis_order:
        sub = [r for r in results if r.axis == axis]
        ax_passed = sum(1 for r in sub if r.passed)
        ax_total = len(sub)
        mean_ms = round(sum(r.latency_ms for r in sub) / ax_total, 2) if ax_total else 0.0
        axis_summary[axis] = {
            "passed": ax_passed,
            "total": ax_total,
            "pass_rate": round(ax_passed / ax_total, 4) if ax_total else 0.0,
            "mean_latency_ms": mean_ms,
        }

    report = EpistemicReport(
        suite=SUITE_NAME,
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        leak_rate=leak_rate,
        forget_byte_leaks=forget_byte_leaks,
        mean_token_saving_pct=mean_token_saving_pct,
        axis_summary=axis_summary,
        cases=results,
    )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(epistemic_report_dict(report), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest = {
            "suite": SUITE_NAME,
            "cases": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": pass_rate,
            "leak_rate": leak_rate,
            "forget_byte_leaks": forget_byte_leaks,
            "mean_token_saving_pct": mean_token_saving_pct,
            "ingatan_version": __version__,
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "started": started,
            "ended": _now(),
        }
        manifest_path(out).write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return report
