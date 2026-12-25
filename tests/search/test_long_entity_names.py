"""Entity names of hundreds of words must not make a save slow, and still match."""

from __future__ import annotations

import time

from ingatan import facts
from ingatan.scope import Context
from ingatan.search.conflict_sim import _phrase_start


def test_saving_with_many_long_names_stays_fast(ctx: Context) -> None:
    long_name = "/".join("1" for _ in range(240))
    names = [long_name[: 470 - i] for i in range(100)]
    started = time.perf_counter()
    for number in range(4):  # took over 20 seconds before
        facts.remember(ctx, f"Catatan gudang nomor {number} tentang rak", entities=names)
    assert time.perf_counter() - started < 8


def test_a_long_name_still_finds_its_other_fact(ctx: Context) -> None:
    name = "Paket hemat keluarga besar isi dua belas gelas kopi susu gula aren"
    first = facts.remember(ctx, f"Harga {name} Rp 90.000", entities=[name]).fact_id
    second = facts.remember(ctx, f"Harga {name} Rp 95.000", entities=[name])
    assert [item["id"] for item in second.similar] == [first]


def test_a_name_is_never_cut_inside_a_word() -> None:
    assert _phrase_start("satu dua") == "satu dua"
    name = "a b c d e f g cafe\u0301s tutup hari ini"
    assert _phrase_start(name) == "a b c d e f g cafe\u0301s"
