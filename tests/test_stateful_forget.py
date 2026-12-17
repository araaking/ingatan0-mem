"""F5: seeded stateful property test of byte-level `forget` and store invariants (D9).

Runs a random sequence of mutations (remember across all tiers with approval on and off,
supersede including promotion, retract, confirm, link/unlink, pin, propose/approve/reject,
capture & digest, ingest, deferred embedding queue & fill, undo, and forget). Every stored
item carries a unique marker word; after every `forget` of a marker with no remaining live
copies, every file under the data folder (including `-wal` and `-shm`) is scanned byte-for-byte
for that marker.

Default: 20 seeds. Set `INGATAN_STATEFUL_SEEDS=1000` for exhaustive stress runs.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import pytest

from ingatan import audit, episodes, facts, ingest, proposals
from ingatan.errors import IngatanError
from ingatan.facts import backfill
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import embed as embed_store

DEFAULT_SEEDS = 20
STEPS_PER_SEED = 45


def _seed_list() -> list[int]:
    raw = os.environ.get("INGATAN_STATEFUL_SEEDS", "").strip()
    count = int(raw) if raw.isdigit() and int(raw) > 0 else DEFAULT_SEEDS
    return list(range(1, count + 1))


def _scan_folder_for_marker(folder: Path, marker: bytes) -> list[str]:
    """Return relative paths of any files in `folder` (including -wal/-shm) containing `marker`."""
    hits: list[str] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(".md"):  # input docs created for ingest outside DB
            continue
        if marker in path.read_bytes():
            hits.append(str(path.relative_to(folder)))
    return hits


def _fake_embed_vector(text: str) -> list[float]:
    val = (sum(text.encode("utf-8")) % 97) / 100.0 + 0.1
    return [val, 1.0 - val, 0.25, 0.5]


def _total_log_rows(ctx: Context) -> int:
    return sum(
        int(conn.execute("SELECT count(*) FROM log").fetchone()[0]) for conn in ctx.connections()
    )


def _check_end_invariants(ctx: Context, seed: int) -> None:
    """No edge, conflict, vector, queue, or entity index row may name a missing fact."""
    fact_ids: set[str] = set()
    for conn in ctx.connections():
        fact_ids.update(str(r["id"]) for r in conn.execute("SELECT id FROM facts").fetchall())

    for row in ctx.business.execute("SELECT src_id, dst_id FROM edges").fetchall():
        assert str(row["src_id"]) in fact_ids, f"seed={seed} orphan edge src {row['src_id']}"
        assert str(row["dst_id"]) in fact_ids, f"seed={seed} orphan edge dst {row['dst_id']}"

    for row in ctx.business.execute("SELECT fact_a, fact_b FROM conflicts").fetchall():
        assert str(row["fact_a"]) in fact_ids, f"seed={seed} orphan conflict a {row['fact_a']}"
        assert str(row["fact_b"]) in fact_ids, f"seed={seed} orphan conflict b {row['fact_b']}"

    for conn in ctx.connections():
        live_seqs = {int(r["seq"]) for r in conn.execute("SELECT seq FROM facts").fetchall()}
        for row in conn.execute("SELECT fact_id FROM fact_embeddings").fetchall():
            assert str(row["fact_id"]) in fact_ids, f"seed={seed} orphan vector {row['fact_id']}"
        for row in conn.execute("SELECT fact_id FROM embed_queue").fetchall():
            assert str(row["fact_id"]) in fact_ids, f"seed={seed} orphan queue {row['fact_id']}"
        for row in conn.execute("SELECT fact_seq FROM fact_entities").fetchall():
            assert int(row["fact_seq"]) in live_seqs, (
                f"seed={seed} orphan fact_entities seq {row['fact_seq']}"
            )


@pytest.mark.parametrize("seed", _seed_list())
def test_stateful_forget_leaves_zero_bytes_and_preserves_invariants(
    seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(seed)
    home = tmp_path / f"home-{seed}"
    docs_dir = tmp_path / f"docs-{seed}"
    docs_dir.mkdir(parents=True)

    # Deterministic offline fake embeddings so deferred queue & fact_embeddings are exercised.
    monkeypatch.setattr(
        embed_store,
        "embed_text",
        lambda cfg, text, is_query=False: _fake_embed_vector(text),
    )

    emb_cfg = EmbeddingConfig(provider="local", model="fake-stateful", defer=True)
    scope_direct = Scope("tokoku", "agent-a", home, require_approval=False, embeddings=emb_cfg)
    scope_approval = Scope("tokoku", "agent-a", home, require_approval=True, embeddings=emb_cfg)

    ctx_direct = open_context(scope_direct)
    ctx_approval = open_context(scope_approval)
    # Track marker -> list of ("fact"|"proposal"|"episode"|"note", id) holding that marker.
    marker_holders: dict[str, set[tuple[str, str]]] = {}
    fact_markers: dict[str, str] = {}
    proposal_markers: dict[str, str] = {}
    episode_markers: dict[int, str] = {}
    note_markers: dict[int, str] = {}
    known_facts: list[str] = []
    known_proposals: list[str] = []
    known_episodes: list[int] = []
    known_notes: list[int] = []

    log_count = _total_log_rows(ctx_direct)

    try:
        for step in range(STEPS_PER_SEED):
            marker = f"zzmark{seed}s{step:03d}zz"
            op = rng.choices(
                [
                    "remember",
                    "remember_approval",
                    "supersede",
                    "retract",
                    "confirm",
                    "link",
                    "pin",
                    "approve",
                    "reject",
                    "capture",
                    "digest",
                    "ingest",
                    "fill_queue",
                    "undo",
                    "forget_fact",
                    "forget_episode",
                ],
                weights=[14, 7, 6, 4, 5, 5, 4, 5, 3, 6, 4, 4, 5, 4, 12, 4],
                k=1,
            )[0]

            try:
                if op in ("remember", "remember_approval"):
                    ctx = ctx_approval if op == "remember_approval" else ctx_direct
                    tier = rng.choice(["agent", "business", "global"])
                    text = f"Fakta uji {marker} nilai {rng.randint(10, 999)} untuk proyek."
                    kw = [marker, "proyek"]
                    ents = [f"ent_{rng.randint(1, 5)}"]
                    derived_from = None
                    if known_facts and rng.random() < 0.25:
                        cand = rng.choice(known_facts)
                        if (
                            hasattr(facts.remember, "__code__")
                            and "derived_from" in facts.remember.__code__.co_varnames
                        ):
                            derived_from = [cand]
                    kwargs: dict[str, Any] = {}
                    if derived_from is not None:
                        kwargs["derived_from"] = derived_from
                    res = facts.remember(
                        ctx,
                        text,
                        keywords=kw,
                        entities=ents,
                        tier=tier,
                        pinned=rng.random() < 0.15,
                        **kwargs,
                    )
                    if res.fact_id:
                        known_facts.append(res.fact_id)
                        fact_markers[res.fact_id] = marker
                        marker_holders.setdefault(marker, set()).add(("fact", res.fact_id))
                    elif res.proposal_id:
                        known_proposals.append(res.proposal_id)
                        proposal_markers[res.proposal_id] = marker
                        marker_holders.setdefault(marker, set()).add(("proposal", res.proposal_id))

                elif op == "supersede" and len(known_facts) >= 2:
                    old_id, new_id = rng.sample(known_facts, 2)
                    sres = facts.supersede(ctx_direct, old_id, new_id)
                    if sres.new_id != new_id and sres.closed:
                        # Promotion created a copy of `new_id`'s text in a shared tier.
                        known_facts.append(sres.new_id)
                        orig_m = fact_markers.get(new_id)
                        if orig_m is not None:
                            fact_markers[sres.new_id] = orig_m
                            marker_holders.setdefault(orig_m, set()).add(("fact", sres.new_id))

                elif op == "retract" and known_facts:
                    fid = rng.choice(known_facts)
                    facts.retract(ctx_direct, fid, f"salah uji {step}", by_user=True)

                elif op == "confirm" and known_facts:
                    fid = rng.choice(known_facts)
                    facts.confirm(ctx_direct, fid, f"benar uji {step}")

                elif op == "link" and len(known_facts) >= 2:
                    a, b = rng.sample(known_facts, 2)
                    facts.link_facts(
                        ctx_direct, a, b, relation=rng.choice(["related_to", "part_of"])
                    )

                elif op == "pin" and known_facts:
                    fid = rng.choice(known_facts)
                    facts.set_pinned(ctx_direct, fid, rng.choice([True, False]))

                elif op == "approve" and known_proposals:
                    pid = known_proposals.pop(rng.randrange(len(known_proposals)))
                    new_fid = proposals.approve(ctx_direct, pid)
                    m = proposal_markers.pop(pid, None)
                    if m is not None:
                        marker_holders.get(m, set()).discard(("proposal", pid))
                        if new_fid:
                            fact_markers[new_fid] = m
                            marker_holders.setdefault(m, set()).add(("fact", new_fid))
                            known_facts.append(new_fid)

                elif op == "reject" and known_proposals:
                    pid = known_proposals.pop(rng.randrange(len(known_proposals)))
                    proposals.reject(ctx_direct, pid)
                    m = proposal_markers.pop(pid, None)
                    if m is not None:
                        marker_holders.get(m, set()).discard(("proposal", pid))

                elif op == "capture":
                    ep_id = episodes.record(
                        ctx_direct, f"Pertanyaan {marker} pelanggan", f"Jawaban {marker} selesai"
                    )
                    known_episodes.append(ep_id)
                    episode_markers[ep_id] = marker
                    marker_holders.setdefault(marker, set()).add(("episode", str(ep_id)))

                elif op == "digest" and known_episodes:
                    ep_id = rng.choice(known_episodes)
                    res = facts.remember(
                        ctx_direct,
                        f"Ringkasan giliran {marker} penting.",
                        keywords=[marker],
                        tier="business",
                        episode=ep_id,
                    )
                    if res.fact_id:
                        known_facts.append(res.fact_id)
                        fact_markers[res.fact_id] = marker
                        marker_holders.setdefault(marker, set()).add(("fact", res.fact_id))

                elif op == "ingest":
                    doc = docs_dir / f"doc_{step}.md"
                    doc.write_text(
                        f"# Catatan {marker}\nIsi dokumen {marker} lengkap.\n", encoding="utf-8"
                    )
                    ingest.ingest_path(ctx_direct, doc)
                    row = ctx_direct.business.execute(
                        "SELECT id FROM notes ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                    if row is not None:
                        nid = int(row["id"])
                        known_notes.append(nid)
                        note_markers[nid] = marker
                        marker_holders.setdefault(marker, set()).add(("note", str(nid)))

                elif op == "fill_queue":
                    backfill.fill_pending(ctx_direct)

                elif op == "undo":
                    recent = audit.entries(ctx_direct, limit=5)
                    undoable = [e for e in recent if e.op not in ("forget", "undo")]
                    if undoable:
                        chosen = undoable[0]
                        audit.undo(ctx_direct, chosen.id)

                elif op == "forget_fact" and known_facts:
                    fid = known_facts.pop(rng.randrange(len(known_facts)))
                    facts.forget(ctx_direct, fid, by_user=True)
                    m = fact_markers.pop(fid, None)
                    if m is not None:
                        marker_holders.get(m, set()).discard(("fact", fid))
                        # Also check if any remaining proposal or episode still holds `m`.
                        if not marker_holders.get(m):
                            # Verify no residual bytes anywhere in home (including -wal / -shm)!
                            # Note: if an undo earlier referenced this fact, forget already scrubbed
                            # every log entry for `fid`.
                            leaked_files = _scan_folder_for_marker(home, m.encode("utf-8"))
                            assert leaked_files == [], (
                                f"seed={seed} step={step}: marker {m} survived forget({fid}) "
                                f"in {leaked_files}"
                            )

                elif op == "forget_episode" and known_episodes:
                    ep_id = known_episodes.pop(rng.randrange(len(known_episodes)))
                    episodes.forget(ctx_direct, ep_id)
                    m = episode_markers.pop(ep_id, None)
                    if m is not None:
                        marker_holders.get(m, set()).discard(("episode", str(ep_id)))
                        if not marker_holders.get(m):
                            leaked_files = _scan_folder_for_marker(home, m.encode("utf-8"))
                            assert leaked_files == [], (
                                f"seed={seed} step={step}: episode marker {m} survived "
                                f"episodes.forget({ep_id}) in {leaked_files}"
                            )

            except IngatanError:
                # Expected domain rejections (e.g. closed fact, already approved, pin cap) are fine.
                pass

            # Audit log only ever grows.
            new_log_count = _total_log_rows(ctx_direct)
            assert new_log_count >= log_count, f"seed={seed} step={step}: audit log shrank"
            log_count = new_log_count

        # End-of-run structural invariants.
        _check_end_invariants(ctx_direct, seed)
    finally:
        ctx_approval.close()
        ctx_direct.close()
