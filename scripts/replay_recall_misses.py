"""Replay weak searches: how often the gap line fires and whether the offered keywords help.

Each pair is a fact, a first wording that does not share its vocabulary and a second wording
that does. Every pair runs twice on a fresh store holding the facts of all other pairs:
"saved later" (search, then save the fact) and "found later" (search, then search again in
other words). The offered words are added only when the offer is for the right fact, as an
agent that reads the fact would do. The offers made after an unrelated save or search are
counted as wrong offers.

    PYTHONPATH=src python scripts/replay_recall_misses.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ingatan import facts, search
from ingatan.scope import Context, Scope, open_context

# (fact, first wording, second wording)
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Ongkos kirim toko-a ditanggung pembeli.", "biaya pengiriman toko-a", "ongkos kirim toko-a"),
    ("Toko-b libur setiap hari Jumat.", "toko-b tutup kapan", "toko-b libur"),
    ("Gaji karyawan proyekku dibayar tanggal 25.", "upah pegawai proyekku", "gaji proyekku"),
    ("Stok kopi dibeli dari pemasok di Bandung.", "supplier biji kopi", "stok kopi pemasok"),
    (
        "Pelanggan toko-a boleh mengembalikan barang dalam 7 hari.",
        "aturan retur produk toko-a",
        "mengembalikan barang toko-a",
    ),
    ("Budi memegang kunci gudang cadangan.", "siapa penyimpan anak kunci Budi", "kunci gudang"),
    (
        "Laporan penjualan dikirim tiap Senin pagi.",
        "rekapitulasi omzet Senin",
        "laporan penjualan Senin",
    ),
    ("Harga grosir berlaku mulai 12 pcs.", "diskon beli banyak harga", "harga grosir"),
    (
        "Pembayaran toko-b hanya lewat transfer bank.",
        "toko-b terima uang tunai",
        "pembayaran toko-b",
    ),
    ("Kemasan paket wajib pakai bubble wrap.", "pembungkus kiriman paket", "kemasan paket"),
    ("Admin membalas chat paling lambat 2 jam.", "waktu respons admin", "admin membalas chat"),
    ("Server proyekku dicadangkan tiap malam.", "backup otomatis proyekku", "server dicadangkan"),
    ("Iklan toko-a dimatikan saat akhir pekan.", "promosi berbayar toko-a", "iklan toko-a"),
    (
        "Sisa cuti tahunan hangus di bulan Desember.",
        "jatah libur karyawan tahunan",
        "cuti tahunan",
    ),
    (
        "Faktur pajak dibuat oleh bagian keuangan.",
        "siapa menerbitkan invoice pajak",
        "faktur pajak",
    ),
    ("Kurir toko-b mengambil barang jam 4 sore.", "jadwal penjemputan toko-b", "kurir toko-b"),
    ("Desain logo memakai warna hijau tua.", "palet lambang brand logo", "desain logo warna"),
    ("Uang muka pesanan katering sebesar separuh.", "DP katering berapa", "uang muka katering"),
    (
        "Ruang rapat dipesan lewat kalender bersama.",
        "booking tempat meeting rapat",
        "ruang rapat",
    ),
    (
        "Sandi wifi kantor diganti setiap bulan.",
        "password internet kantor",
        "sandi wifi kantor",
    ),
    ("Deploys of proyekku go out on Tuesdays.", "release day for proyekku", "proyekku deploys"),
    ("Refunds at toko-a need a receipt.", "money back proof toko-a", "toko-a refunds"),
    (
        "Budi approves purchases above the limit.",
        "who signs off big spending Budi",
        "Budi approves",
    ),
    ("The sync_report.py job runs at midnight.", "nightly export schedule", "sync_report job"),
    ("Invoices are due within 30 days.", "payment deadline for invoices", "invoices due"),
    ("Toko-b closes early on Sundays.", "toko-b weekend hours", "toko-b closes Sundays"),
    ("The staging database is wiped weekly.", "how often is test data reset", "staging database"),
    ("Customers get free delivery over 200 thousand.", "shipping fee waiver", "free delivery"),
    ("Passwords are kept in the team vault.", "where to store credentials", "team vault"),
    ("Code review needs two approvers.", "merge sign-off count review", "code review approvers"),
    ("The warehouse counts stock every Friday.", "inventory audit cadence", "warehouse stock"),
    ("Support tickets are triaged each morning.", "helpdesk queue sorting", "support tickets"),
    ("The logo uses a dark green colour.", "brand palette logo", "logo colour"),
    ("Holiday requests go through the manager.", "how to book vacation", "holiday requests"),
    ("The newsletter is sent twice a month.", "email campaign frequency", "newsletter sent"),
    ("Spare laptop chargers sit in the blue cabinet.", "extra power adapter", "laptop chargers"),
    ("Wholesale pricing starts at 12 units.", "bulk discount threshold", "wholesale pricing"),
    ("Production alerts page the on-call engineer.", "who is notified on outage", "alerts on-call"),
    ("Meeting notes live in the shared drive.", "where are minutes saved", "meeting notes"),
    ("The API rate limit is 100 calls per minute.", "throttling quota API", "API rate limit"),
)


def _open(folder: Path, skip: int) -> Context:
    ctx = open_context(Scope(business="tokoku", agent="asisten", home=folder))
    for index, (fact, _, _) in enumerate(PAIRS):
        if index != skip:
            _save(ctx, fact)
    return ctx


def _save(ctx: Context, text: str, keywords: list[str] | None = None) -> str:
    result = facts.remember(ctx, text, keywords=keywords, tier="business", check_conflicts=False)
    assert result.fact_id is not None
    return result.fact_id


def _search(ctx: Context, query: str) -> search.RecallResult:
    return search.recall(ctx, query, limit=5, notes_limit=0, touch=False, gap_words=True)


def _found(ctx: Context, query: str, fact_id: str) -> tuple[bool, bool]:
    ids = [hit.id for hit in _search(ctx, query).facts]
    return fact_id in ids, ids[:1] == [fact_id]


def main() -> None:
    total = len(PAIRS)
    failing = fired = second_ok = 0
    wrong_offers = chances = 0
    paths = {name: {"offered": 0, "before": 0, "after": 0, "top": 0} for name in ("saved", "found")}
    for index, (fact, first, second) in enumerate(PAIRS):
        for path, counts in paths.items():
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                ctx = _open(Path(folder), index)
                memory = search.RecallLedger().misses
                if path == "found":
                    fact_id = _save(ctx, fact)
                weak = _search(ctx, first)
                if path == "found":
                    hit, top = _found(ctx, first, fact_id)
                    # A miss here is a first wording that does not put the fact first.
                    if not top:
                        failing += 1
                        fired += bool(weak.unmatched)
                    second_ok += _found(ctx, second, fact_id)[0]
                    counts["before"] += hit
                memory.note(first, weak.unmatched)
                if path == "saved":
                    fact_id = _save(ctx, fact)
                    counts["before"] += _found(ctx, first, fact_id)[0]
                    words = memory.offer(fact, [])
                else:
                    found = _search(ctx, second).facts
                    words = []
                    if found:
                        offered = memory.offer(found[0].text, found[0].keywords, query=second)
                        if found[0].id == fact_id:
                            words = offered
                        else:
                            wrong_offers += bool(offered)
                if words:
                    counts["offered"] += 1
                    _save(ctx, fact, keywords=words)
                hit, top = _found(ctx, first, fact_id)
                counts["after"] += hit
                counts["top"] += top
                # Unrelated work soon after the weak search: another save, another search.
                for step in (1, 7, 13):
                    other_fact, _, other_query = PAIRS[(index + step) % total]
                    for text, query in ((other_fact, None), (other_fact, other_query)):
                        later = search.RecallLedger().misses
                        later.note(first, weak.unmatched)
                        if weak.unmatched:
                            chances += 1
                            wrong_offers += bool(later.offer(text, [], query=query))
                ctx.close()
                search.clear_caches()
    print(f"pairs: {total}; first wording does not rank the fact first: {failing}")
    print(f"  of those, the gap line fired: {fired}")
    print(f"second wording finds the fact: {second_ok}")
    for name, counts in paths.items():
        print(f"{name} later: words offered {counts['offered']}/{total}", end="")
        print(
            f"; first wording in top 5 before {counts['before']}, "
            f"after {counts['after']} (first place {counts['top']})"
        )
    print(f"wrong offers: {wrong_offers} of {chances} unrelated saves and searches")


if __name__ == "__main__":
    main()
