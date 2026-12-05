from __future__ import annotations

from ingatan import facts, search
from ingatan.mcp import server
from ingatan.scope import Context

DOC_PATH = "/home/budi/proyekku/docs/ongkir.md"


def _extracted_fact(ctx: Context) -> None:
    facts.remember(
        ctx,
        "Ongkir ke Bandung Rp 15.000 per kg.",
        keywords=["ongkir"],
        entities=["ongkir Bandung"],
        source={"document": DOC_PATH},
    )


def test_recall_shows_the_document_path_locally_and_the_file_name_remotely(ctx: Context) -> None:
    _extracted_fact(ctx)
    result = search.recall(ctx, "ongkir bandung", limit=3, notes_limit=0)
    local = server._recall_text("ongkir bandung", result, False)  # pyright: ignore[reportPrivateUsage]
    remote = server._recall_text("ongkir bandung", result, False, remote=True)  # pyright: ignore[reportPrivateUsage]
    assert f"document: {DOC_PATH}" in local
    assert "document: ongkir.md" in remote
    assert "budi" not in remote and "proyekku" not in remote


def test_history_hides_document_paths_from_a_remote_client(ctx: Context) -> None:
    _extracted_fact(ctx)
    local = server._exec_history(ctx, "ongkir Bandung")  # pyright: ignore[reportPrivateUsage]
    remote = server._exec_history(ctx, "ongkir Bandung", remote=True)  # pyright: ignore[reportPrivateUsage]
    assert DOC_PATH in local
    assert "budi" not in remote and "ongkir.md" in remote


def test_history_of_an_entity_is_bounded_to_the_newest_entries(ctx: Context) -> None:
    for number in range(server.HISTORY_MAX_ENTRIES + 20):
        facts.remember(
            ctx,
            f"Pelanggan Budi memesan paket nomor {number}.",
            keywords=["pesanan"],
            entities=["Budi"],
            dedup=False,
            check_conflicts=False,
        )
    out = server._exec_history(ctx, "Budi")  # pyright: ignore[reportPrivateUsage]
    assert f"{server.HISTORY_MAX_ENTRIES} change(s) for Budi" in out
    assert "20 older change(s) left out" in out and "fact id" in out
    assert out.count("(log #") == server.HISTORY_MAX_ENTRIES
    everything = facts.history(ctx, "Budi")
    assert f"(log #{everything[-1].id})" in out  # the newest is kept
    assert f"(log #{everything[0].id})" not in out  # the oldest is not


def test_history_of_a_fact_id_is_never_cut(ctx: Context) -> None:
    result = facts.remember(ctx, "Pelanggan Budi suka kopi.", keywords=["kopi"])
    fact_id = result.fact_id
    assert fact_id is not None
    for number in range(server.HISTORY_MAX_ENTRIES + 5):
        facts.confirm(ctx, fact_id, f"dicek ulang {number}")
    out = server._exec_history(ctx, fact_id)  # pyright: ignore[reportPrivateUsage]
    assert "left out" not in out
    assert out.count("(log #") >= server.HISTORY_MAX_ENTRIES + 5
