"""Tests for the runtime-free static token-vector provider (`ingatan.search.static_vec`)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from ingatan.search import embed, static_vec


@pytest.fixture(autouse=True)
def _clean_static_cache() -> object:
    static_vec.unload()
    yield
    static_vec.unload()


def test_static_vec_import_does_not_load_optional_packages() -> None:
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {src_dir!r}); "
                "import ingatan.search.static_vec; "
                "bad = [m for m in ('numpy', 'onnxruntime', 'sentencepiece') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_static_profile_is_shared_and_uncalibrated_strict_none() -> None:
    assert isinstance(static_vec.STATIC_PROFILE, embed.SimilarityProfile)
    assert static_vec.STATIC_PROFILE.conflict_strict is None


def test_build_load_and_idf_weighted_mean_pooling(tmp_path: Path) -> None:
    path = tmp_path / "demo.istv"
    payload = static_vec.build_static_table(
        {
            "kopi": [1.0, 0.0, 0.0, 0.0],
            "susu": [0.0, 1.0, 0.0, 0.0],
            "toko": [0.0, 0.0, 1.0, 0.0],
        },
        idf={"kopi": 4.0, "susu": 1.0, "toko": 0.5},
        output_path=path,
    )
    assert path.read_bytes() == payload

    table = static_vec.load_table(path)
    assert table is not None
    assert table.dims == 4
    assert table.vocab_size == 3

    vec = static_vec.embed_text("Kopi susu OOV_TOKEN!", model_name="demo", model_dir=tmp_path)
    assert vec is not None
    norm = math.sqrt(sum(x * x for x in vec))
    assert norm == pytest.approx(1.0, abs=1e-5)
    # IDF 4.0 vs 1.0 -> normalized components should be ~4/sqrt(17) and ~1/sqrt(17).
    assert vec[0] == pytest.approx(4.0 / math.sqrt(17.0), abs=0.02)
    assert vec[1] == pytest.approx(1.0 / math.sqrt(17.0), abs=0.02)
    assert vec[2] == pytest.approx(0.0, abs=1e-5)

    # Direct file path resolution works too.
    direct = static_vec.embed_text("toko", model_dir=path)
    assert direct is not None
    assert direct[2] == pytest.approx(1.0, abs=0.02)

    # All-OOV and blank fail open to None.
    assert static_vec.embed_text("tidakada sama sekali", model_dir=path) is None
    assert static_vec.embed_text("   ", model_dir=path) is None
    assert static_vec.embed_batch(["kopi", "oov"], model_dir=path)[1] is None
    assert static_vec.unload() == 1


def test_missing_corrupt_and_traversal_fail_open(tmp_path: Path) -> None:
    assert static_vec.embed_text("kopi", model_name="missing", model_dir=tmp_path) is None
    assert static_vec.resolve_table_path("../escape", tmp_path) is None
    assert static_vec.resolve_table_path("/etc/passwd", tmp_path) is None

    bad = tmp_path / "bad.istv"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    assert static_vec.load_table(bad) is None
    assert static_vec.embed_text("kopi", model_name="bad", model_dir=tmp_path) is None

    # Truncated valid header fails cleanly.
    valid = static_vec.build_static_table({"satu": [1.0, 0.0]})
    trunc = tmp_path / "trunc.istv"
    trunc.write_bytes(valid[:-2])
    assert static_vec.load_table(trunc) is None

    # Invalid builder input raises ValueError.
    with pytest.raises(ValueError, match="empty"):
        static_vec.build_static_table({})
    with pytest.raises(ValueError, match="Inconsistent"):
        static_vec.build_static_table({"a": [1.0, 0.0], "b": [1.0, 0.0, 0.0]})
