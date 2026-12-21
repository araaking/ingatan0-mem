"""Tests for RaBitQ-family 4-bit randomized WHT quantization (`ingatan.search.rotsq`)."""

from __future__ import annotations

import math
import random
import subprocess
import sys

import pytest

from ingatan.search import local, rotsq


def _rand_unit(rng: random.Random, dims: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_rotsq_import_does_not_load_optional_packages() -> None:
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {src_dir!r}); "
                "import ingatan.search.rotsq; "
                "bad = [m for m in ('numpy', 'onnxruntime', 'sentencepiece') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("in_dim", "expected_pad"),
    [(1, 1), (2, 2), (3, 4), (5, 8), (100, 128), (384, 512), (768, 1024)],
)
def test_padded_dim_and_pack_unpack_roundtrip(in_dim: int, expected_pad: int) -> None:
    rng = random.Random(in_dim)
    vec = _rand_unit(rng, in_dim)
    assert rotsq.padded_dim(in_dim) == expected_pad
    code = rotsq.rotsq_encode(vec)
    assert code.in_dim == in_dim
    assert code.pad_dim == expected_pad
    assert len(code.codes) == (expected_pad + 1) // 2

    hdr_blob = rotsq.rotsq_pack(code, include_header=True)
    raw_blob = rotsq.rotsq_pack(code, include_header=False)
    assert rotsq.rotsq_unpack(hdr_blob) == code
    assert rotsq.rotsq_unpack(raw_blob, in_dim=in_dim) == code
    decoded = rotsq.rotsq_decode(code)
    assert len(decoded) == expected_pad


def test_compression_ratio_vs_float32() -> None:
    rng = random.Random(99)
    for in_dim, min_hdr_ratio, min_raw_ratio in ((384, 5.5, 5.7), (768, 5.7, 5.8)):
        vec = _rand_unit(rng, in_dim)
        code = rotsq.rotsq_encode(vec)
        f32_bytes = in_dim * 4
        hdr_bytes = len(rotsq.rotsq_pack(code, include_header=True))
        raw_bytes = len(rotsq.rotsq_pack(code, include_header=False))
        assert f32_bytes / hdr_bytes >= min_hdr_ratio
        assert f32_bytes / raw_bytes >= min_raw_ratio
        print(
            f"rotsq compression ({in_dim}d): f32={f32_bytes}B raw={raw_bytes}B "
            f"({f32_bytes / raw_bytes:.2f}x) hdr={hdr_bytes}B ({f32_bytes / hdr_bytes:.2f}x)"
        )


def test_numpy_and_pure_python_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(17)
    vec_a = _rand_unit(rng, 384)
    vec_b = _rand_unit(rng, 384)

    code_a_np = rotsq.rotsq_encode(vec_a)
    code_b_np = rotsq.rotsq_encode(vec_b)
    ip_np = rotsq.rotsq_ip(code_a_np, code_b_np)

    monkeypatch.setattr(local, "load_numpy", lambda: None)
    code_a_py = rotsq.rotsq_encode(vec_a)
    code_b_py = rotsq.rotsq_encode(vec_b)
    ip_py = rotsq.rotsq_ip(code_a_py, code_b_py)

    assert ip_py == pytest.approx(ip_np, abs=1e-4)
    assert abs(code_a_py.scale - code_a_np.scale) < 1e-6
    assert abs(code_a_py.offset - code_a_np.offset) < 1e-6


def test_ip_accuracy_and_score_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(2026)
    for dims in (384, 768):
        q = _rand_unit(rng, dims)
        q_code = rotsq.rotsq_encode(q)
        docs = [_rand_unit(rng, dims) for _ in range(120)]
        codes = [rotsq.rotsq_encode(d) for d in docs]
        exact = [_dot(q, d) for d in docs]
        ests = [rotsq.rotsq_ip(q_code, c) for c in codes]
        errs = [abs(e - t) for e, t in zip(ests, exact, strict=True)]
        mae = sum(errs) / len(errs)
        max_err = max(errs)
        # Self-similarity must stay very close to 1.0.
        self_ip = rotsq.rotsq_ip(q_code, q_code)
        print(
            f"rotsq accuracy ({dims}d, n=120): mae={mae:.4f} max_err={max_err:.4f} "
            f"self_ip={self_ip:.4f}"
        )
        assert mae < 0.05
        assert max_err < 0.20
        assert self_ip == pytest.approx(1.0, abs=0.08)

        packed = [rotsq.rotsq_pack(c) for c in codes]
        batch_np = rotsq.rotsq_score_batch(q, packed, top_k=10)
        assert len(batch_np) == 10
        assert [s for _, s in batch_np] == sorted((s for _, s in batch_np), reverse=True)

        monkeypatch.setattr(local, "load_numpy", lambda: None)
        batch_py = rotsq.rotsq_score_batch(q_code, codes, top_k=10)
        assert [i for i, _ in batch_py] == [i for i, _ in batch_np]
        for (_, s_py), (_, s_np) in zip(batch_py, batch_np, strict=True):
            assert s_py == pytest.approx(s_np, abs=1e-4)
        monkeypatch.undo()


def test_zero_vector_and_validation_errors() -> None:
    z = rotsq.rotsq_encode([0.0] * 10)
    assert rotsq.rotsq_ip(z, z) == 0.0

    with pytest.raises(ValueError, match="in_dim"):
        rotsq.padded_dim(0)
    with pytest.raises(ValueError, match="finite"):
        rotsq.rotsq_encode([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="magic"):
        rotsq.rotsq_unpack(b"BAD!" + b"\x00" * 30)
    with pytest.raises(ValueError, match="length"):
        rotsq.rotsq_unpack(b"\x00" * 5, in_dim=4)
    c4 = rotsq.rotsq_encode([1.0, 0.0, 0.0, 0.0])
    c8 = rotsq.rotsq_encode([1.0] + [0.0] * 7)
    with pytest.raises(ValueError, match="Incompatible"):
        rotsq.rotsq_ip(c4, c8)
