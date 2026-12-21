"""Runtime-free static token-vector embeddings (`model2vec`-style lookup table).

Zero ONNX Runtime, zero SentencePiece, and zero NumPy are imported or required —
everything runs on Python's stdlib (`array`, `memoryview`, `math`, `re`, `struct`).

Binary format (`ISTV` v1):
- Header (`<4sHHII`, 16 bytes): magic `b"ISTV"`, version `1`, `dims`, `vocab_size`, `flags`.
- `vocab_bytes_len` (`<I`, 4 bytes).
- `token_offsets`: `vocab_size + 1` little-endian `uint32` offsets into `token_bytes`.
- `token_bytes`: UTF-8 concatenated token strings.
- `idf_weights`: `vocab_size` little-endian `float32` weights.
- `scales`: `vocab_size` little-endian `float32` per-token int8 quantization scales.
- `vectors`: `vocab_size * dims` signed `int8` values laid out contiguously.

The server NEVER downloads a table automatically. If the table file is absent or
corrupt, `embed_text` returns `None` so callers fail open to SQLite FTS5.
"""

from __future__ import annotations

import array
import math
import os
import re
import struct
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ingatan.search import local

__all__ = [
    "DEFAULT_STATIC_MODEL",
    "MAX_TABLE_BYTES",
    "STATIC_PROFILE",
    "TABLE_MAGIC",
    "TABLE_VERSION",
    "SimilarityProfile",
    "StaticVectorTable",
    "build_static_table",
    "embed_batch",
    "embed_text",
    "load_table",
    "resolve_table_path",
    "tokenize",
    "unload",
]


@dataclass(frozen=True)
class SimilarityProfile:
    """Cosine cut-offs for one embedding model family.

    `recall_floor`: a query-to-fact score below this is noise, so a fact that matches a
    query only semantically must reach it to be returned.
    `conflict`: two facts that share a specific entity and score at least this are shown to
    the agent as a possible conflict.
    `conflict_strict`: two facts this close are shown as a possible conflict even without a
    shared entity. None means never: similarity alone is not evidence for this family.

    There is deliberately no "duplicate" cut-off. For every model measured, two statements
    that differ only in a value ("Rp 15.000" against "Rp 18.000") score higher than two true
    paraphrases, so a cosine score can never tell an update from a repeat.
    """

    recall_floor: float
    conflict: float
    conflict_strict: float | None


DEFAULT_STATIC_MODEL = "static-bilingual-int8"
TABLE_MAGIC = b"ISTV"
TABLE_VERSION = 1
MAX_TABLE_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

# Tentative, UNCALIBRATED cut-offs for static token-vector tables.
# Run `scripts/calibrate_embeddings.py` against a real table and record the measured
# distributions in docs/EMBEDDINGS.md before relying on these thresholds in production.
# `conflict_strict` stays None so entity-free conflict warnings never fire uncalibrated.
STATIC_PROFILE = SimilarityProfile(recall_floor=0.35, conflict=0.82, conflict_strict=None)

_HEADER_STRUCT = struct.Struct("<4sHHII")
_U32_STRUCT = struct.Struct("<I")
_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u00c0-\u024f]+")
_CACHE_MAX = 4

_cache_lock = threading.Lock()
_table_cache: dict[tuple[str, int, int], StaticVectorTable] = {}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/Latin word tokenizer for bilingual static lookup."""
    return [m.group(0).casefold() for m in _TOKEN_RE.finditer(text)]


def _validate_model_name(name: str) -> str:
    clean = name.strip()
    if not clean:
        return DEFAULT_STATIC_MODEL
    if ".." in clean or "\\" in clean or "\x00" in clean or clean.startswith("/"):
        return ""
    if len(clean) >= 2 and clean[1] == ":":  # Windows drive prefix
        return ""
    return clean.casefold()


def resolve_table_path(model_name: str = "", model_dir: Path | str = "") -> Path | None:
    """Resolve a static vector table path without touching the network.

    If `model_dir` points directly to a file, that file is used. Otherwise looks for
    `<model_dir>/<model_name>.istv` (defaulting `model_dir` to `<INGATAN_HOME>/models`).
    """
    raw_dir = str(model_dir).strip()
    if raw_dir:
        candidate_dir = Path(raw_dir)
        if candidate_dir.is_file():
            return candidate_dir
        base = candidate_dir
    else:
        base = local.default_model_dir()
    safe_name = _validate_model_name(model_name)
    if not safe_name:
        return None
    file_stem = safe_name.replace("/", "--")
    if not file_stem.endswith(".istv"):
        file_stem = f"{file_stem}.istv"
    path = base / file_stem
    return path if path.is_file() else None


class StaticVectorTable:
    """In-memory compact int8 token-vector table backed by stdlib `array` / `memoryview`."""

    def __init__(
        self,
        *,
        dims: int,
        token_to_id: dict[str, int],
        idf_weights: array.array[float],
        scales: array.array[float],
        vectors_buf: bytes,
    ) -> None:
        self.dims = dims
        self.vocab_size = len(token_to_id)
        self._token_to_id = token_to_id
        self._idf = idf_weights
        self._scales = scales
        # Keep immutable bytes owner alive so the signed-byte memoryview stays valid.
        self._vectors_buf = vectors_buf
        self._vectors = memoryview(vectors_buf).cast("b")

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(self._token_to_id.keys())

    def lookup(self, token: str) -> list[float] | None:
        """Dequantized vector for a single token (casefolded), or None if OOV."""
        idx = self._token_to_id.get(token.casefold())
        if idx is None:
            return None
        scale = self._scales[idx]
        start = idx * self.dims
        end = start + self.dims
        view = self._vectors[start:end]
        return [q * scale for q in view]

    def embed(self, text: str) -> list[float] | None:
        """IDF-weighted mean-pooled, L2-normalized vector, or None if no tokens match."""
        tokens = tokenize(text)
        if not tokens:
            return None
        dims = self.dims
        acc = [0.0] * dims
        matched = 0
        token_to_id = self._token_to_id
        idf_arr = self._idf
        scale_arr = self._scales
        vec_view = self._vectors
        for tok in tokens:
            idx = token_to_id.get(tok)
            if idx is None:
                continue
            weight = idf_arr[idx]
            scale = scale_arr[idx]
            if (
                not (math.isfinite(weight) and math.isfinite(scale))
                or weight <= 0.0
                or scale <= 0.0
            ):
                continue
            factor = weight * scale
            base = idx * dims
            for d in range(dims):
                acc[d] += factor * vec_view[base + d]
            matched += 1
        if matched == 0:
            return None
        norm_sq = sum(x * x for x in acc)
        if norm_sq <= 0.0 or not math.isfinite(norm_sq):
            return None
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [x * inv_norm for x in acc]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float] | None]:
        return [self.embed(t) for t in texts]


def _load_le_float_array(buf: memoryview, offset: int, count: int) -> array.array[float]:
    byte_len = count * 4
    arr: array.array[float] = array.array("f")
    arr.frombytes(buf[offset : offset + byte_len])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _load_le_u32_array(buf: memoryview, offset: int, count: int) -> array.array[int]:
    byte_len = count * 4
    arr: array.array[int] = array.array("I")
    arr.frombytes(buf[offset : offset + byte_len])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _parse_table_bytes(raw: bytes) -> StaticVectorTable | None:
    if len(raw) < _HEADER_STRUCT.size + _U32_STRUCT.size:
        return None
    magic, version, dims, vocab_size, flags = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != TABLE_MAGIC or version != TABLE_VERSION or flags != 0:
        return None
    if dims <= 0 or vocab_size <= 0:
        return None
    pos = _HEADER_STRUCT.size
    (token_bytes_len,) = _U32_STRUCT.unpack_from(raw, pos)
    pos += _U32_STRUCT.size

    offsets_len = (vocab_size + 1) * 4
    idf_len = vocab_size * 4
    scales_len = vocab_size * 4
    vectors_len = vocab_size * dims
    expected_total = pos + offsets_len + token_bytes_len + idf_len + scales_len + vectors_len
    if len(raw) != expected_total:
        return None

    mv = memoryview(raw)
    offsets = _load_le_u32_array(mv, pos, vocab_size + 1)
    pos += offsets_len
    tok_bytes = raw[pos : pos + token_bytes_len]
    pos += token_bytes_len
    idf_arr = _load_le_float_array(mv, pos, vocab_size)
    pos += idf_len
    scales_arr = _load_le_float_array(mv, pos, vocab_size)
    pos += scales_len
    vectors_buf = raw[pos : pos + vectors_len]

    if offsets[0] != 0 or offsets[-1] != token_bytes_len:
        return None
    token_to_id: dict[str, int] = {}
    for idx in range(vocab_size):
        start = offsets[idx]
        end = offsets[idx + 1]
        if end < start or end > token_bytes_len:
            return None
        if not (math.isfinite(idf_arr[idx]) and math.isfinite(scales_arr[idx])):
            return None
        if idf_arr[idx] < 0.0 or scales_arr[idx] < 0.0:
            return None
        try:
            tok = tok_bytes[start:end].decode("utf-8").casefold()
        except UnicodeDecodeError:
            return None
        if tok and tok not in token_to_id:
            token_to_id[tok] = idx

    if not token_to_id:
        return None
    return StaticVectorTable(
        dims=dims,
        token_to_id=token_to_id,
        idf_weights=idf_arr,
        scales=scales_arr,
        vectors_buf=vectors_buf,
    )


def load_table(path: Path | str) -> StaticVectorTable | None:
    """Load and cache a static token-vector table from disk; returns `None` on failure."""
    target = Path(path)
    try:
        st = target.stat()
    except OSError:
        return None
    if not target.is_file() or st.st_size <= 0 or st.st_size > MAX_TABLE_BYTES:
        return None
    key = (str(target.resolve()), st.st_mtime_ns, st.st_size)
    with _cache_lock:
        cached = _table_cache.get(key)
        if cached is not None:
            return cached
    try:
        raw = target.read_bytes()
    except OSError:
        return None
    if len(raw) > MAX_TABLE_BYTES:
        return None
    table = _parse_table_bytes(raw)
    if table is None:
        return None
    with _cache_lock:
        if len(_table_cache) >= _CACHE_MAX:
            _table_cache.pop(next(iter(_table_cache)))
        _table_cache[key] = table
    return table


def build_static_table(
    vectors: Mapping[str, Sequence[float]],
    *,
    idf: Mapping[str, float] | None = None,
    output_path: Path | str | None = None,
) -> bytes:
    """Build a compact `ISTV` v1 binary table from `{token: vector}` (for tests/offline prep).

    Vectors are L2-normalized and symmetrically quantized to int8 with per-token float32 scale.
    If `output_path` is provided, writes atomically via a sibling temp file and `os.replace`.
    """
    if not vectors:
        raise ValueError("vectors mapping must not be empty")
    normalized_items: list[tuple[str, list[float], float]] = []
    dims = 0
    seen: set[str] = set()
    for raw_tok, raw_vec in vectors.items():
        tok = raw_tok.strip().casefold()
        if not tok or tok in seen:
            continue
        vec = [float(x) for x in raw_vec]
        if not vec:
            raise ValueError(f"Empty vector for token {raw_tok!r}")
        if dims == 0:
            dims = len(vec)
        elif len(vec) != dims:
            raise ValueError(f"Inconsistent vector dims for {raw_tok!r}: {len(vec)} vs {dims}")
        norm_sq = sum(x * x for x in vec)
        if norm_sq <= 0.0 or not math.isfinite(norm_sq):
            raise ValueError(f"Zero or non-finite vector for token {raw_tok!r}")
        inv_norm = 1.0 / math.sqrt(norm_sq)
        normed = [x * inv_norm for x in vec]
        weight = float(idf.get(raw_tok, idf.get(tok, 1.0))) if idf is not None else 1.0
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Invalid IDF weight for token {raw_tok!r}: {weight!r}")
        normalized_items.append((tok, normed, weight))
        seen.add(tok)

    if not normalized_items or dims <= 0 or dims > 65535:
        raise ValueError("No valid tokens or invalid vector dimension")

    normalized_items.sort(key=lambda item: item[0])
    vocab_size = len(normalized_items)
    offsets: array.array[int] = array.array("I", [0])
    tok_buf = bytearray()
    idf_arr: array.array[float] = array.array("f")
    scales_arr: array.array[float] = array.array("f")
    vec_buf = bytearray(vocab_size * dims)

    for row_idx, (tok, normed, weight) in enumerate(normalized_items):
        encoded = tok.encode("utf-8")
        tok_buf.extend(encoded)
        offsets.append(len(tok_buf))
        idf_arr.append(weight)
        max_abs = max(abs(x) for x in normed)
        scale = max_abs / 127.0 if max_abs > 0.0 else 0.0
        scales_arr.append(scale)
        base = row_idx * dims
        if scale > 0.0:
            for d, val in enumerate(normed):
                q = max(-127, min(127, round(val / scale)))
                vec_buf[base + d] = q & 0xFF

    if sys.byteorder != "little":
        offsets.byteswap()
        idf_arr.byteswap()
        scales_arr.byteswap()

    header = _HEADER_STRUCT.pack(TABLE_MAGIC, TABLE_VERSION, dims, vocab_size, 0)
    payload = b"".join(
        (
            header,
            _U32_STRUCT.pack(len(tok_buf)),
            offsets.tobytes(),
            bytes(tok_buf),
            idf_arr.tobytes(),
            scales_arr.tobytes(),
            bytes(vec_buf),
        )
    )
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
    return payload


def embed_text(
    text: str,
    *,
    model_name: str = "",
    model_dir: Path | str = "",
) -> list[float] | None:
    """Embed `text` via the local static table; fails open (`None`) when missing."""
    if not text.strip():
        return None
    path = resolve_table_path(model_name, model_dir)
    if path is None:
        return None
    table = load_table(path)
    if table is None:
        return None
    return table.embed(text)


def embed_batch(
    texts: Sequence[str],
    *,
    model_name: str = "",
    model_dir: Path | str = "",
) -> list[list[float] | None]:
    """Batch-embed `texts` via the local static table; fails open (`None`) when missing."""
    if not texts:
        return []
    path = resolve_table_path(model_name, model_dir)
    if path is None:
        return [None for _ in texts]
    table = load_table(path)
    if table is None:
        return [None for _ in texts]
    return table.embed_batch(texts)


def unload() -> int:
    """Drop all cached static token-vector tables from memory."""
    with _cache_lock:
        count = len(_table_cache)
        _table_cache.clear()
    return count
