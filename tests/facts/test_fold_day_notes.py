"""Tests for P0.3: lossless fold_day_notes clustering, size gate, and metadata inheritance."""

from __future__ import annotations

from datetime import datetime, timezone

from ingatan import audit, facts, search, timeutil
from ingatan.facts.consolidate import FOLD_MAX_CHARS, fold_day_notes
from ingatan.scope import Context


def _today_str() -> str:
    return timeutil.now().strftime("%Y-%m-%d")


def test_fold_day_notes_never_folds_entity_free_or_generic_only_facts(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    today = _today_str()

    # Entity-free facts must NEVER be folded into `__day_{date}`.
    ids_no_ent = [
        facts.remember(
            ctx,
            f"Pengiriman paket kopi arabika jalur reguler kloter {i}.",
            tier="business",
            check_conflicts=False,
        ).fact_id
        for i in range(4)
    ]
    assert all(ids_no_ent)

    # Facts whose only entity is the business name (`tokoku`) must NOT be folded either.
    ids_generic = [
        facts.remember(
            ctx,
            f"Aktivitas gudang harian cabang utara catatan {i}.",
            entities=["tokoku"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        for i in range(4)
    ]
    assert all(ids_generic)

    assert fold_day_notes(ctx, today) == 0
    for fid in [*ids_no_ent, *ids_generic]:
        row = ctx.business.execute(
            "SELECT superseded_by FROM facts WHERE id = ?", (fid,)
        ).fetchone()
        assert row is not None and row["superseded_by"] is None


def test_fold_day_notes_is_lossless_and_inherits_evidence_and_confidence(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    today = _today_str()

    # 5 overlapping volatile facts sharing entity `Budi` (tests #4 and #5 are NOT dropped!).
    snippets = [
        "Budi memesan kopi arabika gayo sangrai medium 2 kg.",
        "Budi memesan kopi arabika gayo sangrai medium untuk acara kantor.",
        "Budi memesan kopi arabika gayo sangrai medium dengan kirim pagi.",
        "Budi memesan kopi arabika gayo sangrai medium pakai dus tebal.",
        "Budi memesan kopi arabika gayo sangrai medium bayar transfer.",
    ]
    fids: list[str] = []
    for idx, text in enumerate(snippets):
        res = facts.remember(
            ctx,
            text,
            entities=["Budi"],
            tier="business",
            kind="volatile",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        fids.append(res.fact_id)
        if idx == 1:
            ctx.business.execute(
                "UPDATE facts SET evidence = 'tool_verified', confidence = 0.70 WHERE id = ?",
                (res.fact_id,),
            )
        elif idx == 4:
            ctx.business.execute(
                "UPDATE facts SET evidence = 'user_confirmed', confidence = 0.92 WHERE id = ?",
                (res.fact_id,),
            )
        else:
            ctx.business.execute(
                "UPDATE facts SET confidence = 0.65 WHERE id = ?",
                (res.fact_id,),
            )

    folded = fold_day_notes(ctx, today)
    assert folded == 1

    # All 5 members must be superseded by the same new summary fact.
    sup_ids = {
        str(
            ctx.business.execute("SELECT superseded_by FROM facts WHERE id = ?", (fid,)).fetchone()[
                "superseded_by"
            ]
        )
        for fid in fids
    }
    assert len(sup_ids) == 1
    summary_id = next(iter(sup_ids))
    summary = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (summary_id,)).fetchone()
    assert summary is not None
    assert summary["basis"] == "inferred"
    assert summary["evidence"] == "user_confirmed"
    assert abs(float(summary["confidence"]) - 0.92) < 1e-9
    summary_text = str(summary["text"])
    assert summary_text.startswith(f"[{today} | Budi (5 notes)] ")
    for snip in snippets:
        assert snip in summary_text


def test_fold_day_notes_splits_large_clusters_and_skips_oversized_without_truncation(
    ctx: Context,
) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    today = _today_str()

    # Seed enough background facts with other entities so `Robusta` (7 facts) is < 35% of total.
    for i in range(15):
        facts.remember(
            ctx,
            f"Catatan operasional latar belakang nomor {i}.",
            entities=[f"EntitasLatar{i}"],
            tier="business",
            valid_from="2026-11-10T09:00:00Z",
            check_conflicts=False,
        )

    # 7 short overlapping facts -> split into 4 + 3 (never 6 + 1 orphan).
    short_ids: list[str] = []
    for i in range(7):
        res = facts.remember(
            ctx,
            f"Pesanan kopi robusta paket ke-{i} dikirim sore.",
            entities=["Robusta"],
            tier="business",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        short_ids.append(res.fact_id)

    # 3 very long overlapping facts whose combined lossless summary exceeds 600 chars -> skipped!
    long_base = (
        "Catatan inspeksi kualitas gudang kopi arabika cabang selatan dengan rincian "
        "kelembaban ruang simpan, suhu rak atas, dan kondisi segel karung nomor "
    )
    long_ids: list[str] = []
    for i in range(3):
        text = f"{long_base}{i} " + ("detail " * 20) + "selesai."
        assert len(text) > 210
        res = facts.remember(
            ctx,
            text,
            entities=["InspeksiGudang"],
            tier="business",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        long_ids.append(res.fact_id)

    folded = fold_day_notes(ctx, today)
    assert folded == 2  # only the two chunks [4, 3] of Robusta

    # Oversized group remained untouched (not truncated, not superseded).
    for fid in long_ids:
        row = ctx.business.execute(
            "SELECT superseded_by FROM facts WHERE id = ?", (fid,)
        ).fetchone()
        assert row is not None and row["superseded_by"] is None

    # Check chunk sizes via derived_from edges on the 2 created summaries.
    sup_ids = [
        str(
            ctx.business.execute("SELECT superseded_by FROM facts WHERE id = ?", (fid,)).fetchone()[
                "superseded_by"
            ]
        )
        for fid in short_ids
    ]
    unique_sums = list(dict.fromkeys(sup_ids))
    assert len(unique_sums) == 2
    sizes = sorted(sup_ids.count(sid) for sid in unique_sums)
    assert sizes == [3, 4]
    for sid in unique_sums:
        txt = str(
            ctx.business.execute("SELECT text FROM facts WHERE id = ?", (sid,)).fetchone()["text"]
        )
        assert len(txt) <= FOLD_MAX_CHARS


def test_fold_day_notes_respects_jaccard_and_variant_veto(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    today = _today_str()

    # 3 facts sharing entity `Gudang` but with distinct SKU codes -> must NOT fold together.
    sku_ids = [
        facts.remember(
            ctx,
            f"Stok SKU-B10{i} di rak utama tersisa {10 + i} dus.",
            entities=["Gudang"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        for i in range(1, 4)
    ]
    assert all(sku_ids)

    # 3 facts sharing entity `ProyekA` but completely disjoint topics (Jaccard < 0.40).
    disjoint_texts = [
        "Jadwal rapat desain arsitektur gedung utama hari Senin.",
        "Pengadaan kabel listrik panel kontrol lantai tiga.",
        "Pembayaran termin kontraktor sipil lewat rekening giro.",
    ]
    disjoint_ids = [
        facts.remember(
            ctx,
            txt,
            entities=["ProyekA"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        for txt in disjoint_texts
    ]
    assert all(disjoint_ids)

    assert fold_day_notes(ctx, today) == 0


def _notes(ctx: Context, *when: str) -> list[str]:
    ids: list[str] = []
    for part in when:
        result = facts.remember(
            ctx,
            f"Budi mencatat stok beras gudang utama kloter {part}.",
            entities=["Budi"],
            check_conflicts=False,
        )
        assert result.fact_id is not None
        ids.append(result.fact_id)
    return ids


def _open_texts(ctx: Context) -> list[str]:
    rows = ctx.business.execute("SELECT text FROM facts WHERE superseded_by IS NULL ORDER BY seq")
    return [str(r["text"]) for r in rows]


def test_a_summary_is_not_doubted_because_of_the_notes_it_replaces(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    _notes(ctx, "pagi", "siang", "sore")
    assert fold_day_notes(ctx, _today_str()) == 1
    (hit,) = search.recall(ctx, "stok beras Budi", touch=False).facts
    assert "3 notes" in hit.text and hit.status == "valid"


def test_a_later_cycle_folds_only_what_is_new(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    _notes(ctx, "pagi", "siang", "sore")
    assert fold_day_notes(ctx, _today_str()) == 1
    first = _open_texts(ctx)
    _notes(ctx, "malam", "larut")
    assert fold_day_notes(ctx, _today_str()) == 0  # two notes are not enough for a summary
    _notes(ctx, "subuh")
    assert fold_day_notes(ctx, _today_str()) == 1
    assert _open_texts(ctx)[0] == first[0]
    assert all(text.count("notes)]") == 1 for text in _open_texts(ctx))


def test_a_fold_the_user_undid_is_not_made_again(ctx: Context) -> None:
    timeutil.set_now(datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc))
    ids = _notes(ctx, "pagi", "siang", "sore")
    assert fold_day_notes(ctx, _today_str()) == 1
    for entry in audit.entries(ctx, newest_first=True)[:4]:  # three supersedes and the create
        audit.undo(ctx, entry.id)
    assert fold_day_notes(ctx, _today_str()) == 0
    rows = ctx.business.execute("SELECT id FROM facts WHERE valid_to IS NULL ORDER BY seq")
    assert [r["id"] for r in rows] == ids
