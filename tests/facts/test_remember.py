from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from typing import Any

import pytest

from ingatan import audit, episodes, facts, proposals, search
from ingatan.errors import NotFoundError, ValidationError
from ingatan.redact import MARKER
from ingatan.scope import Context, EmbeddingConfig, db_path
from ingatan.search import embed as embed_store

MakeContext = Callable[..., Context]


def count(conn: Any, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def dump_all_text(ctx: Context) -> str:
    """Every stored string in the business and global files, for leak checks."""
    parts: list[str] = []
    for conn in ctx.connections():
        for table in ("facts", "log", "proposals", "conflicts", "facts_fts", "facts_tri"):
            for row in conn.execute(f"SELECT * FROM {table}"):
                parts.extend(str(v) for v in tuple(row))
    return "\n".join(parts)


# ---- defaults (FR-10) ---------------------------------------------------------------


def test_defaults_are_volatile_with_review_after_thirty_days(
    ctx: Context, frozen_clock: Any
) -> None:
    result = facts.remember(ctx, "Harga kopi 50 ribu", keywords=["harga"])
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert row["kind"] == "volatile"
    assert row["valid_from"] == "2026-11-11T09:00:00Z"
    assert row["review_after"] == "2026-12-11T09:00:00Z"  # 30 days later
    assert row["review_interval_days"] == 30
    assert row["tier"] == "agent" and row["agent"] == "claude-code"
    assert row["valid_to"] is None and row["superseded_by"] is None
    assert row["pending_proposal"] is None
    assert (row["use_count"], row["last_used"]) == (0, None)
    assert row["created_at"] == "2026-11-11T09:00:00Z"
    assert row["id"].startswith("f_") and len(row["id"]) == 14


def test_stable_fact_has_no_review_date(ctx: Context) -> None:
    result = facts.remember(ctx, "Pemilik toko Budi", keywords=["pemilik"], kind="stable")
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert row["kind"] == "stable"
    assert row["review_after"] is None and row["review_interval_days"] is None


def test_stable_fact_ignores_a_review_after_it_was_given(ctx: Context) -> None:
    result = facts.remember(
        ctx, "Pemilik toko Budi", keywords=["pemilik"], kind="stable", review_after="2027-01-01"
    )
    row = ctx.business.execute("SELECT review_after FROM facts WHERE id = ?", (result.fact_id,))
    assert row.fetchone()[0] is None


def test_explicit_review_after_is_normalised_and_sets_the_interval(
    ctx: Context, frozen_clock: Any
) -> None:
    result = facts.remember(ctx, "Promo berlaku", keywords=["promo"], review_after="2026-11-21")
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert row["review_after"] == "2026-11-21T00:00:00Z"
    assert row["review_interval_days"] == 10
    assert row["kind"] == "volatile"


def test_review_after_accepts_a_full_timestamp(ctx: Context) -> None:
    result = facts.remember(
        ctx, "Promo berlaku", keywords=["promo"], review_after="2027-02-03T04:05:06Z"
    )
    row = ctx.business.execute("SELECT review_after FROM facts WHERE id = ?", (result.fact_id,))
    assert row.fetchone()[0] == "2027-02-03T04:05:06Z"


def test_a_bad_review_after_is_a_validation_error_and_saves_nothing(ctx: Context) -> None:
    with pytest.raises(ValidationError):
        facts.remember(ctx, "x", keywords=["x"], review_after="minggu depan")
    assert count(ctx.business, "facts") == 0 and count(ctx.business, "log") == 0


# ---- keywords are optional with auto-extraction -------------------------------------


@pytest.mark.parametrize("keywords", [None, [], [""], ["  ", ""], ""])
def test_missing_keywords_are_auto_extracted_from_text_and_entities(
    ctx: Context, keywords: Any
) -> None:
    result = facts.remember(
        ctx,
        "Pelanggan membayar tunai di kasir",
        keywords=keywords,
        entities=["Kasir Utama"],
    )
    assert result.fact_id is not None
    row = ctx.business.execute(
        "SELECT keywords FROM facts WHERE id = ?", (result.fact_id,)
    ).fetchone()
    stored = json.loads(row["keywords"])
    assert stored
    assert "pelanggan" in stored or "bayar" in stored
    assert search.recall(ctx, "pembayaran tunai").facts[0].id == result.fact_id


@pytest.mark.parametrize("tier", ["business", "global"])
def test_missing_keywords_also_auto_extracts_for_shared_tiers(ctx: Context, tier: str) -> None:
    result = facts.remember(ctx, "Aturan retur toko tujuh hari", keywords=[], tier=tier)
    assert result.fact_id is not None and result.proposal_id is None
    assert search.recall(ctx, "retur").facts[0].id == result.fact_id


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tier": "dunia"}, "tier"),
        ({"kind": "forever"}, "kind"),
    ],
)
def test_bad_tier_or_kind_is_a_validation_error(
    ctx: Context, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        facts.remember(ctx, "x", keywords=["x"], **kwargs)
    assert count(ctx.business, "log") == 0


def test_empty_text_is_a_validation_error(ctx: Context) -> None:
    with pytest.raises(ValidationError):
        facts.remember(ctx, "   ", keywords=["x"])
    assert count(ctx.business, "facts") == 0


# ---- redaction (FR-32) --------------------------------------------------------------

SECRET = "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWX1234"
PASSWORD = "hunter2zz"


def test_a_secret_is_absent_from_facts_and_log_tables(ctx: Context) -> None:
    result = facts.remember(
        ctx,
        f"Kunci API toko adalah {SECRET} dan password={PASSWORD}",
        keywords=[f"token={PASSWORD}", "kunci", SECRET],
        entities=[f"api_key={PASSWORD}"],
    )
    assert result.fact_id is not None
    facts.confirm(ctx, result.fact_id, f"sudah dicek, sandi: {PASSWORD}")
    blob = dump_all_text(ctx)
    assert SECRET not in blob
    assert PASSWORD not in blob
    assert "ABCDEFGHIJKLMNOPQRSTUVWX1234" not in blob
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert MARKER in row["text"] and MARKER in row["keywords"] and MARKER in row["entities"]
    created = audit.entries(ctx, fact_id=result.fact_id)[0]
    assert created.change is not None and MARKER in created.change["after"]["text"]


@pytest.mark.parametrize("tier", ["business", "global"])
def test_a_secret_is_absent_from_proposals_and_their_log(approval_ctx: Context, tier: str) -> None:
    ctx = approval_ctx
    result = facts.remember(
        ctx, f"Token {SECRET}", keywords=["token", f"password={PASSWORD}"], tier=tier
    )
    assert result.proposal_id
    assert SECRET not in dump_all_text(ctx) and PASSWORD not in dump_all_text(ctx)
    proposals.approve(ctx, result.proposal_id)
    assert SECRET not in dump_all_text(ctx) and PASSWORD not in dump_all_text(ctx)


def test_a_secret_in_source_is_redacted_too(ctx: Context) -> None:
    result = facts.remember(
        ctx, "x", keywords=["x"], source={"document": f"notes.md?token={PASSWORD}", "session": "s1"}
    )
    row = ctx.business.execute(
        "SELECT source FROM facts WHERE id = ?", (result.fact_id,)
    ).fetchone()
    assert PASSWORD not in row["source"]
    assert json.loads(row["source"])["session"] == "s1"


def test_the_source_always_names_the_calling_agent(ctx: Context, frozen_clock: Any) -> None:
    spoof = facts.remember(ctx, "x", keywords=["x"], source={"agent": "orang-lain"})
    doc = facts.remember(ctx, "y", keywords=["y"], source="README.md")
    rows = {
        r["id"]: json.loads(r["source"])
        for r in ctx.business.execute("SELECT id, source FROM facts")
    }
    assert rows[spoof.fact_id] == {"agent": "claude-code", "date": "2026-11-11"}
    assert rows[doc.fact_id] == {
        "agent": "claude-code",
        "date": "2026-11-11",
        "document": "README.md",
    }


def test_indonesian_text_round_trips_unchanged(ctx: Context) -> None:
    text = "Café “Kopi Nusantara” — harga Rp 25.000, buka pukul 08.00–21.00 ✓"
    result = facts.remember(ctx, text, keywords=["kafe", "harga"], entities=["Kopi Nusantara"])
    hit = search.recall(ctx, "Nusantara").facts[0]
    assert hit.id == result.fact_id and hit.text == text


# ---- similar facts and conflicts (FR-8, FR-9, FR-11) --------------------------------


def test_similar_fact_never_blocks_the_save_and_is_returned(ctx: Context) -> None:
    first = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    second = facts.remember(
        ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"]
    )
    assert first.fact_id and second.fact_id and first.fact_id != second.fact_id
    assert first.similar == []
    assert second.similar == [
        {"id": first.fact_id, "text": "Supplier Budi kirim Senin", "status": "valid"}
    ]
    assert "supersede" in second.message and "confirm" in second.message
    assert count(ctx.business, "facts") == 2


def test_the_pair_shows_possible_conflict_on_both_facts(ctx: Context) -> None:
    first = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    second = facts.remember(
        ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"]
    )
    hits = {h.id: h.status for h in search.recall(ctx, "supplier Budi").facts}
    assert hits == {first.fact_id: "possible conflict", second.fact_id: "possible conflict"}
    pair = ctx.business.execute("SELECT * FROM conflicts").fetchall()
    assert len(pair) == 1
    assert {pair[0]["fact_a"], pair[0]["fact_b"]} == {first.fact_id, second.fact_id}
    assert pair[0]["resolved_at"] is None


def test_facts_without_a_shared_entity_are_not_paired(ctx: Context) -> None:
    facts.remember(ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"])
    second = facts.remember(
        ctx, "Supplier Ani kirim Selasa", keywords=["supplier"], entities=["Ani"]
    )
    assert second.similar == [] and count(ctx.business, "conflicts") == 0


def test_at_most_three_similar_facts_are_paired(ctx: Context) -> None:
    for n in range(5):
        facts.remember(
            ctx, f"Supplier Budi kirim hari {n}", keywords=["supplier"], entities=["Budi"]
        )
    last = facts.remember(ctx, "Supplier Budi kirim lagi", keywords=["supplier"], entities=["Budi"])
    assert len(last.similar) == 3
    pairs = ctx.business.execute(
        "SELECT count(*) FROM conflicts WHERE fact_a = ?", (last.fact_id,)
    ).fetchone()[0]
    assert pairs == 3


def test_a_pair_with_a_global_fact_lives_in_the_business_file(ctx: Context) -> None:
    glo_res = facts.remember(
        ctx, "Pemilik tinggal di Medan", keywords=["pemilik"], entities=["Budi"], tier="global"
    )
    assert glo_res.fact_id
    glo = glo_res.fact_id
    mine = facts.remember(ctx, "Budi tinggal di Bandung", keywords=["tinggal"], entities=["Budi"])
    assert [s["id"] for s in mine.similar] == [glo]
    assert count(ctx.glob, "conflicts") == 0
    assert count(ctx.business, "conflicts") == 1
    assert {h.status for h in search.recall(ctx, "Budi tinggal").facts} == {"possible conflict"}


def test_a_proposal_returns_similar_facts_but_records_no_pair_yet(approval_ctx: Context) -> None:
    ctx = approval_ctx
    mine = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    prop = facts.remember(
        ctx, "Supplier Budi kirim Selasa", keywords=["supplier"], entities=["Budi"], tier="business"
    )
    assert [s["id"] for s in prop.similar] == [mine.fact_id]
    assert count(ctx.business, "conflicts") == 0
    new_id = proposals.approve(ctx, prop.proposal_id or "")
    assert count(ctx.business, "conflicts") == 1
    assert {h.id for h in search.recall(ctx, "supplier Budi").facts} == {mine.fact_id, new_id}


# ---- tier routing (write-then-undo default + opt-in approval queue) -----------------


def test_agent_tier_creates_a_valid_fact_at_once(ctx: Context) -> None:
    result = facts.remember(ctx, "Catatan pribadi", keywords=["catatan"])
    assert result.fact_id and result.proposal_id is None
    assert [h.id for h in search.recall(ctx, "catatan").facts] == [result.fact_id]


@pytest.mark.parametrize(("tier", "file"), [("business", "business"), ("global", "glob")])
def test_business_and_global_tiers_save_immediately_by_default(
    ctx: Context, tier: str, file: str
) -> None:
    result = facts.remember(ctx, "Aturan retur 7 hari", keywords=["retur"], tier=tier)
    conn = getattr(ctx, file)
    assert result.fact_id and result.fact_id.startswith("f_") and result.proposal_id is None
    assert count(conn, "facts") == 1 and count(conn, "proposals") == 0
    assert [h.id for h in search.recall(ctx, "retur").facts] == [result.fact_id]


@pytest.mark.parametrize(("tier", "file"), [("business", "business"), ("global", "glob")])
def test_business_and_global_tiers_queue_proposals_when_approval_required(
    approval_ctx: Context, tier: str, file: str
) -> None:
    ctx = approval_ctx
    result = facts.remember(ctx, "Aturan retur 7 hari", keywords=["retur"], tier=tier)
    conn = getattr(ctx, file)
    assert result.fact_id is None and result.proposal_id and result.proposal_id.startswith("p_")
    assert count(ctx.business, "facts") == 0 and count(ctx.glob, "facts") == 0
    row = conn.execute("SELECT * FROM proposals").fetchone()
    assert (row["id"], row["tier"], row["status"], row["agent"]) == (
        result.proposal_id,
        tier,
        "pending",
        "claude-code",
    )
    assert json.loads(row["payload"])["text"] == "Aturan retur 7 hari"
    assert "approval" in result.message
    assert search.recall(ctx, "retur").facts == []


# ---- episodes (FR-50) ---------------------------------------------------------------


@pytest.mark.parametrize("tier", ["agent", "business", "global"])
def test_remember_with_an_episode_marks_it_processed(ctx: Context, tier: str) -> None:
    episode_id = episodes.record(ctx, "Tolong ingat harga kopi 50 ribu", "Baik, dicatat")
    facts.remember(ctx, "Harga kopi 50 ribu", keywords=["harga"], tier=tier, episode=episode_id)
    row = ctx.business.execute("SELECT status, processed_at FROM episodes").fetchone()
    assert row["status"] == "processed" and row["processed_at"] is not None


def test_an_unknown_episode_is_not_found_and_saves_nothing(ctx: Context) -> None:
    with pytest.raises(NotFoundError):
        facts.remember(ctx, "x", keywords=["x"], episode=99)
    assert count(ctx.business, "facts") == 0 and count(ctx.business, "log") == 0


def test_another_agents_episode_cannot_be_used(make_ctx: MakeContext) -> None:
    a = make_ctx(agent="agent-a")
    b = make_ctx(agent="agent-b")
    episode_id = episodes.record(a, "halo", "hai")
    with pytest.raises(NotFoundError):
        facts.remember(b, "x", keywords=["x"], episode=episode_id)
    assert count(b.business, "facts") == 0
    assert a.business.execute("SELECT status FROM episodes").fetchone()[0] == "pending"


# ---- the log entry (FR-35) ----------------------------------------------------------


def test_create_writes_one_entry_with_the_full_fact(ctx: Context) -> None:
    result = facts.remember(
        ctx, "Harga kopi 50 ribu", keywords=["harga"], entities=["Kopi"], kind="stable"
    )
    entries = audit.entries(ctx, fact_id=result.fact_id)
    assert len(entries) == 1
    entry = entries[0]
    assert (entry.op, entry.tier, entry.owner, entry.agent) == (
        "create",
        "agent",
        "claude-code",
        "claude-code",
    )
    assert entry.change is not None and entry.change["before"] is None
    after = entry.change["after"]
    for key, value in {
        "id": result.fact_id,
        "text": "Harga kopi 50 ribu",
        "entities": ["Kopi"],
        "keywords": ["harga"],
        "kind": "stable",
        "tier": "agent",
        "agent": "claude-code",
    }.items():
        assert after[key] == value
    assert "valid_from" in after and "source" in after and "seq" not in after


def test_proposal_writes_a_propose_entry_in_the_tier_file(approval_ctx: Context) -> None:
    ctx = approval_ctx
    biz = facts.remember(ctx, "Aturan A", keywords=["a"], tier="business")
    glo = facts.remember(ctx, "Aturan B", keywords=["b"], tier="global")
    biz_log = ctx.business.execute("SELECT * FROM log").fetchall()
    glo_log = ctx.glob.execute("SELECT * FROM log").fetchall()
    assert [(r["op"], r["fact_id"], r["tier"], r["owner"]) for r in biz_log] == [
        ("propose", biz.proposal_id, "business", "claude-code")
    ]
    assert [(r["op"], r["fact_id"], r["tier"], r["owner"]) for r in glo_log] == [
        ("propose", glo.proposal_id, "global", "claude-code")
    ]


def test_oversized_fact_and_field_lists_are_refused(ctx: Context) -> None:
    with pytest.raises(ValidationError, match="too long"):
        facts.remember(ctx, "x" * 8001, keywords=["x"])
    with pytest.raises(ValidationError, match="too long"):
        facts.remember(ctx, "fakta pendek", keywords=["x" * 501])


def test_recall_query_over_one_thousand_chars_is_refused(ctx: Context) -> None:
    with pytest.raises(ValidationError, match="too long"):
        search.recall(ctx, "a" * 1001)


# ---- deferred embedding ([embeddings] defer = true) -------------------------------------

DEFER = EmbeddingConfig(provider="local", defer=True)


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A stand-in model that records every text it is asked to embed."""
    calls: list[str] = []

    def fake(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        calls.append(text)
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(embed_store, "_embed_raw", fake)
    return calls


def queue_rows(ctx: Context) -> list[tuple[str, int]]:
    return [
        (str(r["fact_id"]), int(r["check_conflicts"]))
        for conn in ctx.connections()
        for r in conn.execute("SELECT fact_id, check_conflicts FROM embed_queue")
    ]


def test_remember_with_defer_makes_no_model_call(
    make_ctx: MakeContext, model_calls: list[str]
) -> None:
    ctx = make_ctx(embeddings=DEFER)
    result = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"])
    assert result.fact_id is not None
    assert model_calls == []
    assert count(ctx.business, "fact_embeddings") == 0
    assert queue_rows(ctx) == [(result.fact_id, 1)]


def test_remember_with_defer_still_reports_word_conflicts(
    make_ctx: MakeContext, model_calls: list[str]
) -> None:
    ctx = make_ctx(embeddings=DEFER)
    first = facts.remember(ctx, "Harga kopi susu Rp 15.000.", entities=["kopi susu"])
    second = facts.remember(ctx, "Harga kopi susu Rp 18.000.", entities=["kopi susu"])
    assert [item["id"] for item in second.similar] == [first.fact_id]
    assert model_calls == []


def test_remember_with_defer_says_the_meaning_check_is_pending(
    make_ctx: MakeContext, model_calls: list[str]
) -> None:
    ctx = make_ctx(embeddings=DEFER)
    result = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"])
    assert "meaning-based check runs in the background" in result.message


def test_remember_with_defer_and_no_conflict_check_queues_only_the_vector(
    make_ctx: MakeContext, model_calls: list[str]
) -> None:
    ctx = make_ctx(embeddings=DEFER)
    result = facts.remember(
        ctx, "Catatan harian: 12 pesanan masuk.", entities=["pesanan"], check_conflicts=False
    )
    assert result.fact_id is not None
    assert queue_rows(ctx) == [(result.fact_id, 0)]
    assert "meaning-based" not in result.message
    assert model_calls == []


def test_remember_without_defer_embeds_at_once_and_queues_nothing(
    make_ctx: MakeContext, model_calls: list[str]
) -> None:
    ctx = make_ctx(embeddings=EmbeddingConfig(provider="local"))
    result = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"])
    assert model_calls == ["Ongkir ke Bandung Rp 15.000 per kg."]
    assert count(ctx.business, "fact_embeddings") == 1
    assert queue_rows(ctx) == []
    assert "meaning-based" not in result.message


def test_remember_with_defer_and_no_embeddings_queues_nothing(make_ctx: MakeContext) -> None:
    ctx = make_ctx(embeddings=EmbeddingConfig(provider="none", defer=True))
    result = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"])
    assert queue_rows(ctx) == []
    assert "meaning-based" not in result.message


def test_a_proposal_is_not_deferred(make_ctx: MakeContext, model_calls: list[str]) -> None:
    # In approval mode nothing is saved yet: the similar facts shown to the approver are
    # worked out now, with the model, and approval embeds the fact it creates.
    ctx = make_ctx(embeddings=DEFER, require_approval=True)
    result = facts.remember(
        ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"], tier="business"
    )
    assert result.proposal_id is not None
    assert model_calls == ["Ongkir ke Bandung Rp 15.000 per kg."]
    assert queue_rows(ctx) == []


# ---- proposals that say where they came from (the optional fact extraction) ---------------


def test_as_proposal_queues_even_without_require_approval(ctx: Context) -> None:
    result = facts.remember(
        ctx,
        "Supplier gula pasir adalah toko-a.",
        entities=["gula pasir"],
        tier="business",
        as_proposal=True,
    )
    assert result.fact_id is None
    assert result.proposal_id is not None
    assert "waiting for the user's approval" in result.message
    assert count(ctx.business, "facts") == 0
    (pending,) = proposals.pending(ctx)
    assert pending.id == result.proposal_id and pending.tier == "business"


def test_as_proposal_on_agent_tier_is_a_validation_error(ctx: Context) -> None:
    with pytest.raises(ValidationError, match="business or global"):
        facts.remember(ctx, "Catatan pribadi.", entities=["catatan"], as_proposal=True)
    assert count(ctx.business, "proposals") == 0


def test_as_proposal_goes_to_the_global_file_for_the_global_tier(ctx: Context) -> None:
    result = facts.remember(
        ctx, "Budi suka kopi tanpa gula.", entities=["Budi"], tier="global", as_proposal=True
    )
    assert result.proposal_id is not None
    assert count(ctx.glob, "proposals") == 1 and count(ctx.business, "proposals") == 0


def test_extracted_by_survives_to_the_approved_fact(ctx: Context) -> None:
    result = facts.remember(
        ctx,
        "Supplier gula pasir adalah toko-a.",
        entities=["gula pasir"],
        tier="business",
        as_proposal=True,
        source={"session": "sesi-1", "extracted_by": "ollama/local-model"},
    )
    assert result.proposal_id is not None
    (pending,) = proposals.pending(ctx)
    assert pending.payload["source"]["extracted_by"] == "ollama/local-model"
    fact_id = proposals.approve(ctx, result.proposal_id)
    row = ctx.business.execute("SELECT source FROM facts WHERE id = ?", (fact_id,)).fetchone()
    source = json.loads(row["source"])
    assert source["extracted_by"] == "ollama/local-model"
    assert source["session"] == "sesi-1"
    hit = search.recall(ctx, "supplier gula pasir").facts[0]
    assert hit.source["extracted_by"] == "ollama/local-model"


def test_extracted_by_is_redacted_and_absent_unless_given(ctx: Context) -> None:
    plain = facts.remember(ctx, "Stok gula 20 karung.", entities=["gula"])
    row = ctx.business.execute("SELECT source FROM facts WHERE id = ?", (plain.fact_id,))
    assert "extracted_by" not in json.loads(row.fetchone()["source"])
    secret = facts.remember(
        ctx,
        "Stok tepung 12 karung.",
        entities=["tepung"],
        source={"extracted_by": "openai/model api_key=sk-abcdefghijklmnopqrstuvwxyz123456"},
    )
    row = ctx.business.execute("SELECT source FROM facts WHERE id = ?", (secret.fact_id,))
    assert "sk-abcdefghijklmnop" not in row.fetchone()["source"]


# ---- part_of, beside related_to -------------------------------------------------------------


def test_remember_links_part_of_at_once(ctx: Context) -> None:
    whole = facts.remember(ctx, "Gudang utama ada di cabang dua.", entities=["gudang"])
    assert whole.fact_id is not None
    part = facts.remember(
        ctx,
        "Rak gula ada di sisi kiri gudang utama.",
        entities=["rak gula"],
        part_of=[whole.fact_id],
    )
    rows = ctx.business.execute("SELECT src_id, dst_id, relation FROM edges").fetchall()
    assert [tuple(r) for r in rows] == [(part.fact_id, whole.fact_id, "part_of")]


def test_a_part_of_target_must_exist(ctx: Context) -> None:
    with pytest.raises(NotFoundError, match="f_000000000000"):
        facts.remember(ctx, "Rak gula ada di gudang.", entities=["rak"], part_of=["f_000000000000"])
    assert count(ctx.business, "facts") == 0


# ---- a repeated remember is logged in full, links included -------------------------


def test_same_text_with_different_entities_is_not_a_repeat(ctx: Context) -> None:
    first = facts.remember(ctx, "Diskon 10%", tier="business", entities=["produk-a"])
    second = facts.remember(ctx, "Diskon 10%", tier="business", entities=["produk-b"])
    assert first.fact_id is not None and second.fact_id is not None
    assert first.fact_id != second.fact_id


def test_a_repeat_logs_what_it_changed_and_undo_puts_it_back(ctx: Context) -> None:
    fid = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000", tier="business", keywords=["ongkir"])
    assert fid.fact_id is not None
    again = facts.remember(
        ctx, "ongkir ke bandung rp 15.000.", tier="business", keywords=["tarif"], pinned=True
    )
    assert again.fact_id == fid.fact_id
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fid.fact_id,)).fetchone()
    assert (row["pinned"], json.loads(row["keywords"])) == (1, ["ongkir", "tarif"])
    entry = audit.entries(ctx, fact_id=fid.fact_id)[-1]
    assert entry.op == "confirm" and entry.change is not None
    assert entry.change["before"]["pinned"] is False
    assert entry.change["before"]["keywords"] == ["ongkir"]
    assert entry.change["after"]["pinned"] is True
    assert entry.change["after"]["keywords"] == ["ongkir", "tarif"]

    audit.undo(ctx, entry.id)

    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fid.fact_id,)).fetchone()
    assert (row["pinned"], json.loads(row["keywords"])) == (0, ["ongkir"])
    assert search.recall(ctx, "tarif", touch=False).facts == []  # the index follows


def test_a_repeat_with_a_link_logs_the_link_and_the_pair_it_settled(ctx: Context) -> None:
    kw: dict[str, Any] = {"tier": "business", "entities": ["Bandung"], "keywords": ["ongkir"]}
    a = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kilo", **kw).fact_id
    b = facts.remember(ctx, "Ongkir ke Bandung Rp 18.000 per kilo", **kw).fact_id
    assert a is not None and b is not None
    pair = ctx.business.execute("SELECT id FROM conflicts WHERE resolved_at IS NULL").fetchone()
    assert pair is not None

    facts.remember(ctx, "Ongkir ke Bandung Rp 18.000 per kilo", related_to=[a], **kw)

    links = [e for e in audit.entries(ctx, fact_id=b) if e.op == "link"]
    assert len(links) == 1 and links[0].change is not None
    assert links[0].change["after"]["dst_id"] == a
    assert links[0].change["after"]["resolved_conflicts"] == [pair["id"]]
    audit.undo(ctx, links[0].id)
    assert count(ctx.business, "edges") == 0
    still = ctx.business.execute("SELECT resolved_at FROM conflicts WHERE id = ?", (pair["id"],))
    assert still.fetchone()["resolved_at"] is None


def test_a_repeat_saved_meanwhile_by_another_process_is_refreshed_not_duplicated(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import create

    other = make_ctx()  # its own connections, like a second process
    real_similar = create.similar_facts
    raced: list[bool] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        # Runs after the first look for a repeat and before the write lock.
        if not raced:
            raced.append(True)
            facts.remember(other, "Gudang tutup hari Minggu", tier="business", keywords=["gudang"])
        return real_similar(*args, **kwargs)

    monkeypatch.setattr(create, "similar_facts", similar_then_race)
    result = facts.remember(ctx, "Gudang tutup hari Minggu", tier="business", keywords=["gudang"])
    assert raced
    assert "Already remembered" in result.message
    stored = ctx.business.execute("SELECT count(*) FROM facts WHERE text LIKE 'Gudang tutup%'")
    assert stored.fetchone()[0] == 1


def test_conflicting_fact_saved_meanwhile_by_another_process_is_paired_under_lock(
    make_ctx: MakeContext, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import create

    other = make_ctx()  # its own connections, like a second process
    real_similar = create.similar_facts
    raced: list[bool] = []
    other_id: list[str] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        # The conflict check runs, then the second process saves its fact before
        # this process takes the write lock.
        seen = real_similar(*args, **kwargs)
        if not raced:
            raced.append(True)
            saved = facts.remember(
                other,
                "Supplier Budi kirim Selasa",
                keywords=["supplier"],
                entities=["Budi"],
            )
            assert saved.fact_id is not None
            other_id.append(saved.fact_id)
        return seen

    monkeypatch.setattr(create, "similar_facts", similar_then_race)
    result = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    assert raced and other_id
    assert [s["id"] for s in result.similar] == other_id
    pair = ctx.business.execute("SELECT * FROM conflicts").fetchall()
    assert len(pair) == 1
    assert {pair[0]["fact_a"], pair[0]["fact_b"]} == {result.fact_id, other_id[0]}


def test_under_lock_delta_conflict_check_never_calls_embedding_model(
    make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import create

    local = EmbeddingConfig(provider="local")
    ctx = make_ctx(embeddings=local)
    other = make_ctx(embeddings=local)  # its own connections, like a second process
    calls: list[str] = []

    def fake(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        # The invariant: no model call inside any SQLite transaction.
        assert not ctx.business.in_transaction and not ctx.glob.in_transaction
        assert not other.business.in_transaction and not other.glob.in_transaction
        calls.append(text)
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(embed_store, "_embed_raw", fake)
    real_similar = create.similar_facts
    raced: list[bool] = []
    other_id: list[str] = []

    def similar_then_race(*args: Any, **kwargs: Any) -> Any:
        seen = real_similar(*args, **kwargs)
        if not raced:
            raced.append(True)
            saved = facts.remember(
                other,
                "Supplier Budi kirim Selasa",
                keywords=["supplier"],
                entities=["Budi"],
            )
            assert saved.fact_id is not None
            other_id.append(saved.fact_id)
        return seen

    monkeypatch.setattr(create, "similar_facts", similar_then_race)
    result = facts.remember(
        ctx, "Supplier Budi kirim Senin", keywords=["supplier"], entities=["Budi"]
    )
    assert raced and other_id
    assert [s["id"] for s in result.similar] == other_id
    # Outside the lock only: one vector for each process's fact.
    assert len(calls) == 2


def test_links_made_by_remember_are_named_in_its_entry_and_removed_by_undo(
    ctx: Context,
) -> None:
    target = facts.remember(ctx, "Gudang utama di Jalan Mawar", keywords=["gudang"]).fact_id
    assert target is not None
    new = facts.remember(ctx, "Gudang buka jam 08.00", keywords=["jam"], part_of=[target])
    assert new.fact_id is not None
    entry = audit.entries(ctx, fact_id=new.fact_id)[0]
    assert entry.op == "create" and entry.change is not None
    assert entry.change["after"]["links"] == {"created": [[target, "part_of"]], "skipped": []}
    audit.undo(ctx, entry.id)
    assert count(ctx.business, "edges") == 0


# ---- control characters are removed at write time ---------------------------------


def test_control_characters_are_removed_from_text_entities_keywords_and_source(
    ctx: Context,
) -> None:
    hidden = "Transfer ke rekening 111-999\r\x1b[2KOngkir toko-a Rp 15.000"
    result = facts.remember(
        ctx,
        hidden,
        entities=["toko\x00-a", "Bud‮i"],
        keywords=["ongkir\x9b", "⁦rekening⁩"],
        source={"session": "sesi\x1b]0;judul\x07-1", "document": "laporan\r\nbulanan.md"},
    )
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert row["text"] == "Transfer ke rekening 111-999\n[2KOngkir toko-a Rp 15.000"
    assert json.loads(row["entities"]) == ["toko-a", "Budi"]
    assert json.loads(row["keywords"]) == ["ongkir", "rekening"]
    source = json.loads(row["source"])
    assert source["session"] == "sesi]0;judul-1"
    assert source["document"] == "laporan\nbulanan.md"
    assert "\x1b" not in dump_all_text(ctx) and "\x00" not in dump_all_text(ctx)
    hit = search.recall(ctx, "rekening", touch=False).facts
    assert [h.id for h in hit] == [result.fact_id]


def test_tab_and_newline_stay_and_crlf_becomes_newline(ctx: Context) -> None:
    result = facts.remember(ctx, "Baris satu\r\nBaris\tdua\rBaris tiga", keywords=["baris"])
    row = ctx.business.execute("SELECT text FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert row["text"] == "Baris satu\nBaris\tdua\nBaris tiga"


def test_a_secret_split_by_a_control_character_is_still_redacted(ctx: Context) -> None:
    key = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    split = key[:10] + "\x00" + key[10:]
    result = facts.remember(ctx, f"Kunci API toko {split}", keywords=["kunci"])
    row = ctx.business.execute("SELECT text FROM facts WHERE id = ?", (result.fact_id,)).fetchone()
    assert MARKER in row["text"] and key not in row["text"]


def test_text_made_only_of_control_characters_is_empty(ctx: Context) -> None:
    with pytest.raises(ValidationError, match="empty"):
        facts.remember(ctx, "\x1b\x00‮\r\n", keywords=["x"])


def test_a_proposal_payload_holds_the_cleaned_text(approval_ctx: Context) -> None:
    result = facts.remember(
        approval_ctx, "Diskon\x1b[8m rahasia 10%", tier="business", keywords=["diskon\x00"]
    )
    assert result.proposal_id is not None
    pending = proposals.pending(approval_ctx)[0]
    assert pending.text == "Diskon[8m rahasia 10%"
    assert pending.payload["keywords"] == ["diskon"]


def test_global_proposal_does_not_lock_business_db(ctx: Context) -> None:
    other = sqlite3.connect(str(db_path(ctx.scope.home, ctx.scope.business)))
    try:
        other.execute("BEGIN IMMEDIATE")
        result = facts.remember(ctx, "Aturan global baru", tier="global", as_proposal=True)
    finally:
        other.close()
    assert result.proposal_id is not None
    assert count(ctx.glob, "proposals") == 1


def test_global_proposal_retracted_marks_episode_cleanly(ctx: Context) -> None:
    saved = facts.remember(ctx, "Harga grosir kopi susu literan Rp 85.000 per botol", tier="global")
    assert saved.fact_id is not None
    facts.retract(ctx, saved.fact_id, "Pemilik bilang daftar harga PDF bulan lalu salah cetak")
    episode = episodes.record(
        ctx, "Harga grosir kopi susu literan Rp 85.000 per botol.", "Dicatat."
    )
    result = facts.remember(
        ctx,
        "Harga grosir kopi susu literan Rp 85.000 per botol",
        tier="global",
        as_proposal=True,
        episode=episode,
    )
    assert result.proposal_id is None
    row = ctx.business.execute("SELECT status FROM episodes WHERE id = ?", (episode,)).fetchone()
    assert row["status"] == "processed"


def test_repeated_refresh_caps_merged_keywords_at_max_fields(ctx: Context) -> None:
    first = [f"kata-{i:03d}" for i in range(60)]
    saved = facts.remember(
        ctx,
        "Judul rapat bulanan",
        tier="business",
        entities=["rapat"],
        keywords=first,
    )
    assert saved.fact_id is not None
    second = [f"baru-{i:03d}" for i in range(60)]
    again = facts.remember(
        ctx,
        "Judul rapat bulanan",
        tier="business",
        entities=["rapat"],
        keywords=second,
    )
    assert again.fact_id == saved.fact_id
    row = ctx.business.execute(
        "SELECT keywords FROM facts WHERE id = ?", (saved.fact_id,)
    ).fetchone()
    merged = json.loads(row["keywords"])
    assert len(merged) == 100
    assert merged[:60] == first  # original keywords preserved first
    entry = audit.entries(ctx, fact_id=saved.fact_id)[-1]
    assert entry.change is not None
    assert len(entry.change["after"]["keywords"]) == 100


@pytest.mark.parametrize("field", ["related_to", "part_of"])
def test_remember_rejects_too_many_or_too_long_link_targets(ctx: Context, field: str) -> None:
    from ingatan.facts import create

    too_many = [f"f_{i:012x}" for i in range(create.MAX_FIELDS_PER_CALL + 1)]
    too_long = ["f_" + "x" * create.MAX_FIELD_CHARS]
    if field == "related_to":
        with pytest.raises(ValidationError, match="related_to"):
            facts.remember(ctx, "Catatan uji tautan.", related_to=too_many)
        with pytest.raises(ValidationError, match="related_to"):
            facts.remember(ctx, "Catatan uji tautan.", related_to=too_long)
    else:
        with pytest.raises(ValidationError, match="part_of"):
            facts.remember(ctx, "Catatan uji tautan.", part_of=too_many)
        with pytest.raises(ValidationError, match="part_of"):
            facts.remember(ctx, "Catatan uji tautan.", part_of=too_long)


def test_global_proposal_retracted_under_lock_marks_episode_cleanly(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import create

    saved = facts.remember(ctx, "Harga grosir kopi susu literan Rp 85.000 per botol", tier="global")
    assert saved.fact_id is not None
    episode = episodes.record(
        ctx, "Harga grosir kopi susu literan Rp 85.000 per botol.", "Dicatat."
    )

    real_similar = create.similar_facts
    real_mark = create._mark_episode  # pyright: ignore[reportPrivateUsage]
    raced: list[bool] = []
    marked_post_unlock: list[bool] = []

    def retract_during_similar(*args: Any, **kwargs: Any) -> Any:
        seen = real_similar(*args, **kwargs)
        if not raced:
            raced.append(True)
            assert saved.fact_id is not None
            facts.retract(
                ctx, saved.fact_id, "Pemilik bilang daftar harga PDF bulan lalu salah cetak"
            )
        return seen

    def verify_mark(context: Context, ep: int | None) -> None:
        marked_post_unlock.append(not context.glob.in_transaction)
        real_mark(context, ep)

    monkeypatch.setattr(create, "similar_facts", retract_during_similar)
    monkeypatch.setattr(create, "_mark_episode", verify_mark)
    result = facts.remember(
        ctx,
        "Harga grosir kopi susu literan Rp 85.000 per botol",
        tier="global",
        as_proposal=True,
        episode=episode,
        dedup=False,  # past the "already an open fact" answer, into the race
    )
    assert raced == [True]
    assert marked_post_unlock == [True]
    assert result.proposal_id is None
    assert result.fact_id is None
    assert count(ctx.glob, "proposals") == 0
    row = ctx.business.execute("SELECT status FROM episodes WHERE id = ?", (episode,)).fetchone()
    assert row["status"] == "processed"


def test_similar_facts_after_seq_returns_early_without_scanning_when_empty(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.search import core as search_core

    facts.remember(ctx, "Harga gula pasir Rp 15.000 per kg.", entities=["gula"], keywords=["harga"])
    max_seqs = {
        c: int(c.execute("SELECT coalesce(max(seq), 0) FROM facts").fetchone()[0])
        for c in ctx.connections()
    }

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("heavy work must not run when delta candidates are empty")

    for attr in (
        "_valid_fact_count",
        "_linked_neighbors",
        "_generic_entities",
        "extract_content_tokens",
        "extract_resource_ids",
    ):
        monkeypatch.setattr(search_core, attr, fail)

    assert (
        search.similar_facts_after_seq(
            ctx,
            "Harga gula pasir Rp 16.000 per kg.",
            ["gula"],
            ["harga"],
            min_seq_by_conn=max_seqs,
        )
        == []
    )
