"""RaBitQ-family 4-bit randomized Walsh-Hadamard vector quantization (`rotsq`).

Inspired by Extended RaBitQ (Gao et al., SIGMOD 2024/2025; arXiv:2405.12497,
arXiv:2409.09913) and ported from `codebase-memory-mcp`'s `rotsq.h`/`.c`.
This implements the *family core* (randomized ±1 diagonal sign flip + orthonormal
Fast Walsh-Hadamard Transform + per-vector 4-bit uniform scalar quantization +
exact code-expansion inner-product estimator), not the papers' full codebook
construction.

For normalized input vectors of dimension `in_dim`, coordinates are zero-padded
to `pad_dim = 1 << (in_dim - 1).bit_length()` (e.g. 384 -> 512, 768 -> 1024),
rotated orthogonally by `H / sqrt(pad_dim)`, and scalar-quantized into 4-bit
nibbles (0..15) packed two per byte (low nibble first):

    x_i ≈ ox + sx * cx_i
    <x, y> ≈ D * ox * oy + ox * sy * sum(cy) + oy * sx * sum(cx) + sx * sy * sum(cx_i * cy_i)

Compression vs raw float32:
- 384 dims (1536 B float32) -> 256 B codes + 12 B metadata = 268 B (5.73x)
  or 276 B with the 20-byte self-describing header (5.57x).
- 768 dims (3072 B float32) -> 512 B codes + 12 B metadata = 524 B (5.86x)
  or 532 B with the 20-byte self-describing header (5.77x).

No optional package (`numpy`, `onnxruntime`, `sentencepiece`) is imported at
module load time. NumPy is loaded lazily via `ingatan.search.local.load_numpy()`
only when available.
"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ingatan.search import local

__all__ = [
    "ROTSQ_BITS",
    "ROTSQ_HEADER_MAGIC",
    "ROTSQ_LEVELS",
    "RotsqCode",
    "padded_dim",
    "rotsq_decode",
    "rotsq_encode",
    "rotsq_ip",
    "rotsq_pack",
    "rotsq_score_batch",
    "rotsq_unpack",
]

ROTSQ_BITS = 4
ROTSQ_LEVELS = (1 << ROTSQ_BITS) - 1  # 15
ROTSQ_HEADER_MAGIC = b"RSQ4"
_SEED = 0x5BD1E995
_MAX_IN_DIM = 65535

# Self-describing header: magic (4B), in_dim (u16), pad_dim (u16), scale (f32),
# offset (f32), code_sum (u32) = 20 bytes.
_HEADER_STRUCT = struct.Struct("<4sHHffI")
# Raw metadata matching cbm_rsq_code_t: scale (f32), offset (f32), code_sum (u32) = 12 bytes.
_META_STRUCT = struct.Struct("<ffI")

# Precomputed 4-bit nibble product table indexed by (byte_a << 8) | byte_b?
# A 256-entry unpack table avoids per-byte shifting overhead in pure Python.
_UNPACK_LO = tuple(b & 0x0F for b in range(256))
_UNPACK_HI = tuple((b >> 4) & 0x0F for b in range(256))

_diag_lock = threading.Lock()
_diag_cache: dict[int, tuple[float, ...]] = {}
_diag_np_cache: dict[int, Any] = {}


@dataclass(frozen=True)
class RotsqCode:
    """Encoded 4-bit rotated scalar-quantized vector."""

    in_dim: int
    pad_dim: int
    codes: bytes
    scale: float
    offset: float
    code_sum: int


def padded_dim(in_dim: int) -> int:
    """Return the smallest power of two >= `in_dim`."""
    if in_dim <= 0 or in_dim > _MAX_IN_DIM:
        raise ValueError(f"in_dim must be in 1..{_MAX_IN_DIM}, got {in_dim}")
    return 1 << (in_dim - 1).bit_length()


def _code_bytes(pad_dim: int) -> int:
    return (pad_dim + 1) // 2


def _splitmix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _get_diag(pad_dim: int) -> tuple[float, ...]:
    """Deterministic ±1 diagonal sign vector seeded by `_SEED`."""
    with _diag_lock:
        cached = _diag_cache.get(pad_dim)
        if cached is not None:
            return cached
        signs = tuple(
            1.0 if (_splitmix64(_SEED ^ (d * 0x9E3779B1)) & 1) else -1.0 for d in range(pad_dim)
        )
        _diag_cache[pad_dim] = signs
        return signs


def _get_diag_np(np: Any, pad_dim: int) -> Any:
    with _diag_lock:
        cached = _diag_np_cache.get(pad_dim)
        if cached is not None:
            return cached
    signs = _get_diag(pad_dim)
    arr = np.asarray(signs, dtype=np.float32)
    with _diag_lock:
        _diag_np_cache[pad_dim] = arr
    return arr


def _fwht_py(buf: list[float]) -> None:
    """In-place unnormalized Fast Walsh-Hadamard Transform (pure Python)."""
    n = len(buf)
    length = 1
    while length < n:
        step = length << 1
        for i in range(0, n, step):
            mid = i + length
            for j in range(i, mid):
                a = buf[j]
                b = buf[j + length]
                buf[j] = a + b
                buf[j + length] = a - b
        length = step


def _fwht_np(np: Any, arr: Any) -> Any:
    """Vectorized Fast Walsh-Hadamard Transform on a 1D float32 array."""
    n = int(arr.shape[0])
    out = arr.astype(np.float32, copy=True)
    length = 1
    while length < n:
        reshaped = out.reshape(-1, 2, length)
        a = reshaped[:, 0, :].copy()
        b = reshaped[:, 1, :]
        reshaped[:, 0, :] = a + b
        reshaped[:, 1, :] = a - b
        length <<= 1
    return out


def rotsq_encode(vec: Sequence[float]) -> RotsqCode:
    """Rotate `vec` by seeded ±1 signs + orthonormal FWHT and quantize to 4-bit codes."""
    in_dim = len(vec)
    pad_dim = padded_dim(in_dim)
    n_bytes = _code_bytes(pad_dim)
    inv_sqrt_d = 1.0 / math.sqrt(pad_dim)

    np = local.load_numpy()
    if np is not None:
        diag = _get_diag_np(np, pad_dim)
        rot = np.zeros(pad_dim, dtype=np.float32)
        src = np.asarray(vec, dtype=np.float32)
        if not bool(np.all(np.isfinite(src))):
            raise ValueError("rotsq_encode input vector must contain only finite values")
        rot[:in_dim] = src * diag[:in_dim]
        rot = _fwht_np(np, rot) * np.float32(inv_sqrt_d)
        lo = float(rot.min())
        hi = float(rot.max())
        rng = hi - lo
        step = rng / float(ROTSQ_LEVELS) if rng > 0.0 else 1.0
        # Keep float32 semantics aligned with rotsq.c's float scale/offset.
        lo_f32 = struct.unpack("<f", struct.pack("<f", lo))[0]
        step_f32 = struct.unpack("<f", struct.pack("<f", step))[0]
        if step_f32 <= 0.0 or not math.isfinite(step_f32):
            step_f32 = 1.0
        q = np.floor((rot - np.float32(lo_f32)) / np.float32(step_f32) + np.float32(0.5))
        q_u8 = np.clip(q, 0, ROTSQ_LEVELS).astype(np.uint8)
        code_sum = int(q_u8.sum())
        if pad_dim == 1:
            packed_bytes = bytes([int(q_u8[0])])
        else:
            evens = q_u8[0::2]
            odds = q_u8[1::2]
            packed_bytes = (evens | (odds << 4)).astype(np.uint8).tobytes()
        return RotsqCode(
            in_dim=in_dim,
            pad_dim=pad_dim,
            codes=packed_bytes,
            scale=float(step_f32),
            offset=float(lo_f32),
            code_sum=code_sum,
        )

    diag_py = _get_diag(pad_dim)
    rot_py = [0.0] * pad_dim
    for d in range(in_dim):
        val = float(vec[d])
        if not math.isfinite(val):
            raise ValueError("rotsq_encode input vector must contain only finite values")
        rot_py[d] = val * diag_py[d]
    _fwht_py(rot_py)
    for d in range(pad_dim):
        rot_py[d] *= inv_sqrt_d
    lo = min(rot_py)
    hi = max(rot_py)
    rng = hi - lo
    step = rng / float(ROTSQ_LEVELS) if rng > 0.0 else 1.0
    lo_f32 = struct.unpack("<f", struct.pack("<f", lo))[0]
    step_f32 = struct.unpack("<f", struct.pack("<f", step))[0]
    if step_f32 <= 0.0 or not math.isfinite(step_f32):
        step_f32 = 1.0

    packed = bytearray(n_bytes)
    code_sum = 0
    for d in range(pad_dim):
        q = (rot_py[d] - lo_f32) / step_f32
        c = int(q + 0.5)
        if c < 0:
            c = 0
        elif c > ROTSQ_LEVELS:
            c = ROTSQ_LEVELS
        code_sum += c
        if d & 1:
            packed[d >> 1] |= c << 4
        else:
            packed[d >> 1] |= c
    return RotsqCode(
        in_dim=in_dim,
        pad_dim=pad_dim,
        codes=bytes(packed),
        scale=float(step_f32),
        offset=float(lo_f32),
        code_sum=code_sum,
    )


def rotsq_ip(a: RotsqCode, b: RotsqCode) -> float:
    """Estimate the inner product of two original vectors from their encoded codes."""
    if a.pad_dim != b.pad_dim or len(a.codes) != len(b.codes):
        raise ValueError(
            f"Incompatible rotsq dimensions: pad_dim {a.pad_dim} vs {b.pad_dim}, "
            f"bytes {len(a.codes)} vs {len(b.codes)}"
        )
    lo_tbl = _UNPACK_LO
    hi_tbl = _UNPACK_HI
    dot = 0
    for ba, bb in zip(a.codes, b.codes, strict=True):
        dot += lo_tbl[ba] * lo_tbl[bb] + hi_tbl[ba] * hi_tbl[bb]
    d = float(a.pad_dim)
    return float(
        d * a.offset * b.offset
        + a.offset * b.scale * b.code_sum
        + b.offset * a.scale * a.code_sum
        + a.scale * b.scale * dot
    )


def rotsq_decode(code: RotsqCode) -> list[float]:
    """Dequantize a `RotsqCode` into the rotated basis (`pad_dim` floats)."""
    out: list[float] = []
    offset = code.offset
    scale = code.scale
    for byte in code.codes:
        out.append(offset + scale * float(byte & 0x0F))
        if len(out) < code.pad_dim:
            out.append(offset + scale * float(byte >> 4))
    return out


def rotsq_pack(code: RotsqCode, *, include_header: bool = True) -> bytes:
    """Serialize a `RotsqCode` to bytes.

    With `include_header=True` (default), prepends the 20-byte self-describing `RSQ4`
    header. With `include_header=False`, writes the 12-byte metadata (`scale`, `offset`,
    `code_sum`) followed immediately by the packed nibble codes (matching `cbm_rsq_code_t`).
    """
    expected_pad = padded_dim(code.in_dim)
    expected_bytes = _code_bytes(expected_pad)
    if code.pad_dim != expected_pad or len(code.codes) != expected_bytes:
        raise ValueError("RotsqCode dimensions do not match packed code length")
    if not (math.isfinite(code.scale) and math.isfinite(code.offset)) or code.scale <= 0.0:
        raise ValueError("RotsqCode scale/offset must be finite and scale > 0")
    if not (0 <= code.code_sum <= ROTSQ_LEVELS * code.pad_dim):
        raise ValueError("RotsqCode code_sum is out of bounds")
    if include_header:
        return (
            _HEADER_STRUCT.pack(
                ROTSQ_HEADER_MAGIC,
                code.in_dim,
                code.pad_dim,
                code.scale,
                code.offset,
                code.code_sum,
            )
            + code.codes
        )
    return _META_STRUCT.pack(code.scale, code.offset, code.code_sum) + code.codes


def rotsq_unpack(blob: bytes, *, in_dim: int | None = None) -> RotsqCode:
    """Deserialize a packed `RotsqCode` (self-describing header or raw with `in_dim`)."""
    raw = blob if isinstance(blob, bytes) else bytes(blob)
    if in_dim is None:
        if len(raw) < _HEADER_STRUCT.size:
            raise ValueError("Packed rotsq blob is shorter than the RSQ4 header")
        magic, hdr_in_dim, hdr_pad_dim, scale, offset, code_sum = _HEADER_STRUCT.unpack_from(raw, 0)
        if magic != ROTSQ_HEADER_MAGIC:
            raise ValueError(f"Invalid rotsq magic bytes: {magic!r}")
        expected_pad = padded_dim(hdr_in_dim)
        if hdr_pad_dim != expected_pad:
            raise ValueError(f"Invalid rotsq pad_dim {hdr_pad_dim} for in_dim {hdr_in_dim}")
        codes = raw[_HEADER_STRUCT.size :]
        in_dim_out = int(hdr_in_dim)
        pad_dim_out = int(hdr_pad_dim)
    else:
        pad_dim_out = padded_dim(in_dim)
        expected_len = _META_STRUCT.size + _code_bytes(pad_dim_out)
        if len(raw) != expected_len:
            raise ValueError(
                f"Raw rotsq blob length {len(raw)} does not match expected {expected_len}"
            )
        scale, offset, code_sum = _META_STRUCT.unpack_from(raw, 0)
        codes = raw[_META_STRUCT.size :]
        in_dim_out = int(in_dim)

    expected_bytes = _code_bytes(pad_dim_out)
    if len(codes) != expected_bytes:
        raise ValueError(f"Invalid rotsq code length {len(codes)}, expected {expected_bytes}")
    if not (math.isfinite(scale) and math.isfinite(offset)) or scale <= 0.0:
        raise ValueError("Corrupt rotsq scale or offset")
    if not (0 <= code_sum <= ROTSQ_LEVELS * pad_dim_out):
        raise ValueError("Corrupt rotsq code_sum")
    return RotsqCode(
        in_dim=in_dim_out,
        pad_dim=pad_dim_out,
        codes=codes,
        scale=float(scale),
        offset=float(offset),
        code_sum=int(code_sum),
    )


def _unpack_nibbles_np(np: Any, packed_rows: bytes, n_rows: int, n_bytes: int, pad_dim: int) -> Any:
    raw = np.frombuffer(packed_rows, dtype=np.uint8).reshape(n_rows, n_bytes)
    if pad_dim == 1:
        return (raw[:, :1] & 0x0F).astype(np.float32)
    unpacked = np.empty((n_rows, n_bytes * 2), dtype=np.uint8)
    unpacked[:, 0::2] = raw & 0x0F
    unpacked[:, 1::2] = raw >> 4
    return unpacked[:, :pad_dim].astype(np.float32)


def rotsq_score_batch(
    query: RotsqCode | Sequence[float],
    items: Sequence[RotsqCode | bytes],
    *,
    in_dim: int | None = None,
    min_similarity: float | None = None,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """Score a batch of encoded `RotsqCode` objects or packed blobs against `query`.

    Returns `[(index, estimated_ip), ...]` sorted descending by score, optionally filtered
    by `min_similarity` and truncated to `top_k`.
    """
    if not items or (top_k is not None and top_k <= 0):
        return []
    q_code = query if isinstance(query, RotsqCode) else rotsq_encode(query)
    decoded: list[RotsqCode] = []
    for item in items:
        code = item if isinstance(item, RotsqCode) else rotsq_unpack(item, in_dim=in_dim)
        if code.pad_dim != q_code.pad_dim or len(code.codes) != len(q_code.codes):
            raise ValueError(
                f"Incompatible rotsq dimensions: query pad_dim={q_code.pad_dim}, "
                f"item pad_dim={code.pad_dim}"
            )
        decoded.append(code)

    np = local.load_numpy()
    if np is not None and len(decoded) >= 4:
        n_rows = len(decoded)
        n_bytes = len(q_code.codes)
        pad_dim = q_code.pad_dim
        q_vec = _unpack_nibbles_np(np, q_code.codes, 1, n_bytes, pad_dim)[0].astype(np.float64)
        mat = _unpack_nibbles_np(
            np, b"".join(c.codes for c in decoded), n_rows, n_bytes, pad_dim
        ).astype(np.float64)
        dots = mat @ q_vec
        scales = np.asarray([c.scale for c in decoded], dtype=np.float64)
        offsets = np.asarray([c.offset for c in decoded], dtype=np.float64)
        sums = np.asarray([c.code_sum for c in decoded], dtype=np.float64)
        d = float(pad_dim)
        ips = (
            d * q_code.offset * offsets
            + q_code.offset * scales * sums
            + offsets * q_code.scale * float(q_code.code_sum)
            + q_code.scale * scales * dots
        )
        scored = [
            (idx, float(ips[idx]))
            for idx in range(n_rows)
            if min_similarity is None or float(ips[idx]) >= min_similarity
        ]
    else:
        scored = []
        for idx, code in enumerate(decoded):
            score = rotsq_ip(q_code, code)
            if min_similarity is None or score >= min_similarity:
                scored.append((idx, score))

    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    if top_k is not None:
        return scored[:top_k]
    return scored
