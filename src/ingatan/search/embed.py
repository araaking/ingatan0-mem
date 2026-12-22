"""Optional semantic embeddings stored as L2-normalized float32 BLOBs in SQLite.

Providers:
- `none` (default): no embeddings, pure SQLite FTS5.
- `local`: offline ONNX Runtime + SentencePiece (`ingatan.search.local`). The model files
  are fetched once with `ingatan embeddings pull`, never during a tool call.
- `static`: offline runtime-free static token-vector table (`ingatan.search.static_vec`).
  Zero ONNX Runtime and zero NumPy required; never downloads automatically.
- `ollama`: local Ollama `/api/embed` via Python stdlib `urllib`.
- `openai`: OpenAI or any OpenAI-compatible `/embeddings` endpoint via stdlib `urllib`.
- `gemini`: Google Generative Language `embedContent` via stdlib `urllib`.

All vectors live inside `<business>.db` / `global.db` so single-file isolation and byte-level
`forget` (`PRAGMA secure_delete = ON`) remain intact. Runtime embedding calls fail gracefully
(returning `None`) so `recall` and `remember` never break when a model is unavailable.

Cosine scores are not comparable between model families, so every cut-off comes from a
`SimilarityProfile` chosen by model name (`similarity_profile`), never from a bare constant.
"""

from __future__ import annotations

import array
import dataclasses
import hashlib
import json
import math
import os
import sqlite3
import struct
import threading
import urllib.parse
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import urllib.request

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.errors import IngatanError
from ingatan.redact import redact
from ingatan.scope import (
    Context,
    Deadline,
    EmbeddingConfig,
    RedirectRefused,
    build_opener,
    is_private_or_loopback_host,
    validate_api_base,
)
from ingatan.search import local, rotsq, shared, static_vec
from ingatan.search._fence import DELETE_FENCE, conn_fence_key
from ingatan.search.dates import DateWindow

SimilarityProfile = static_vec.SimilarityProfile

__all__ = [
    "DEFAULT_MODELS",
    "E5_PROFILE",
    "EMBED_CHUNK_CHARS",
    "EMBED_CHUNK_OVERLAP",
    "GENERIC_PROFILE",
    "MATRIX_CACHE_MAX_BYTES",
    "MATRIX_CACHE_MAX_ENTRIES",
    "MAX_EMBED_CHUNKS",
    "MAX_SEMANTIC_CANDIDATES",
    "REINDEX_BATCH_SIZE",
    "ReindexReport",
    "SimilarityProfile",
    "clear_matrix_cache",
    "content_hash_text",
    "cosine_similarity",
    "cosine_similarity_any",
    "drop_matrix_cache",
    "effective_model",
    "embed_batch",
    "embed_fact_chunks",
    "embed_text",
    "encode_and_pack_rotsq",
    "fact_similarities",
    "is_enabled",
    "last_embed_error",
    "local_runtime_available",
    "matrix_cache_stats",
    "pack_vector",
    "pack_vector_int8",
    "pool_chunk_scores",
    "probe_embedding",
    "reindex",
    "score_blobs",
    "score_blobs_any",
    "semantic_fact_scores",
    "semantic_fact_scores_split",
    "semantic_note_scores",
    "semantic_prf_scores",
    "similarity_profile",
    "split_embed_chunks",
    "store_fact_chunks",
    "store_fact_embedding",
    "store_note_chunks",
    "store_note_embedding",
    "unload_local_models",
    "unpack_vector",
    "unpack_vector_any",
]

DEFAULT_MODELS: dict[str, str] = {
    "local": local.DEFAULT_LOCAL_MODEL,
    "static": static_vec.DEFAULT_STATIC_MODEL,
    "ollama": "nomic-embed-text",
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
}

DEFAULT_BASES: dict[str, str] = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

DEFAULT_KEY_ENVS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

# Upper bound on semantic candidates returned to RRF (keeps memory & hydration small).
MAX_SEMANTIC_CANDIDATES = 50
# Texts handed to the provider, and rows written, per `reindex` step.
REINDEX_BATCH_SIZE = 32
# Texts per request to the shared model process (`[embeddings] shared`).
SHARED_BATCH_SIZE = 8
# Bounded LRU cache of query vectors, kept packed (about 1.5 KiB per 384-dim entry).
_QUERY_CACHE_MAX = 128
# Bounded LRU cache of contiguous float32 vector matrices per `(conn, model, dims, version)`.
MATRIX_CACHE_MAX_BYTES = 64 * 1024 * 1024
MATRIX_CACHE_MAX_ENTRIES = 16
# Stored vectors scored per step of a semantic scan. The scan reads the whole table, but it
# never holds more than this many vectors at once (1.5 MiB at 384 dims).
SCAN_CHUNK_ROWS = 1024
# Sliding-window chunking parameters for long texts (> EMBED_CHUNK_CHARS).
EMBED_CHUNK_CHARS = 1200
EMBED_CHUNK_OVERLAP = 200
MAX_EMBED_CHUNKS = 8

_K = TypeVar("_K")


# For models with no measurement of their own. Suits models whose scores spread over most of
# the 0 to 1 range; override per project with `[embeddings] recall_floor = ...` and friends.
GENERIC_PROFILE = SimilarityProfile(recall_floor=0.35, conflict=0.82, conflict_strict=0.88)
# The E5 family is trained with a very low contrastive temperature, so its scores sit in a
# narrow band near the top: two unrelated Indonesian facts score 0.73 to 0.90.
# Measured with `scripts/calibrate_embeddings.py`; the tables are in docs/EMBEDDINGS.md.
# At 0.83 an off-topic question gets no semantic hit 92% of the time. At 0.90, 97% of
# changed values and 94% of paraphrases are flagged, against 3% of same-topic facts.
# There is no entity-free cut-off: two facts built on one template about different subjects
# ("stok gula ..." and "stok tepung ...") score 0.92 to 0.98, the same as a real update of
# one fact (0.94 to 0.98). Only a shared entity says that two facts are about one thing.
E5_PROFILE = SimilarityProfile(recall_floor=0.83, conflict=0.90, conflict_strict=None)

_state_lock = threading.Lock()
_query_cache: OrderedDict[tuple[int, str, str, str], bytes] = OrderedDict()
_last_error: str = ""

_MatrixKey = tuple[int, str, int, int, int, str]


@dataclass
class _MatrixEntry:
    conn: sqlite3.Connection
    conn_id: int
    table: str
    model: str
    dims: int
    data_version: int
    total_changes: int
    ids: list[Any]
    chunk_indices: list[int]
    id_to_rows: dict[Any, list[int]]
    mat: Any | None
    nbytes: int


_matrix_lock = threading.Lock()
_matrix_cache: OrderedDict[_MatrixKey, _MatrixEntry] = OrderedDict()
_matrix_cache_bytes = 0
_matrix_hits = 0
_matrix_misses = 0


def _is_conn_closed(conn: sqlite3.Connection) -> bool:
    """Return True if `conn` is closed; ignores cross-thread SQLite errors."""
    try:
        _ = conn.total_changes
    except sqlite3.ProgrammingError as exc:
        return "closed" in str(exc).lower()
    return False


def _prune_closed_entries_locked() -> int:
    global _matrix_cache_bytes
    removed = 0
    for key in list(_matrix_cache):
        entry = _matrix_cache[key]
        if _is_conn_closed(entry.conn):
            _matrix_cache.pop(key, None)
            _matrix_cache_bytes = max(0, _matrix_cache_bytes - entry.nbytes)
            removed += 1
    return removed


def clear_matrix_cache() -> int:
    """Drop all cached contiguous vector matrices and release connection references."""
    global _matrix_cache_bytes
    with _matrix_lock:
        removed = len(_matrix_cache)
        _matrix_cache.clear()
        _matrix_cache_bytes = 0
        return removed


def drop_matrix_cache(conn: sqlite3.Connection) -> int:
    """Drop all cached vector matrices pinned to `conn` (safe on closed connections)."""
    global _matrix_cache_bytes
    removed = 0
    with _matrix_lock:
        for key in list(_matrix_cache):
            if _matrix_cache[key].conn is conn:
                entry = _matrix_cache.pop(key)
                _matrix_cache_bytes = max(0, _matrix_cache_bytes - entry.nbytes)
                removed += 1
        _prune_closed_entries_locked()
    return removed


def matrix_cache_stats() -> dict[str, int]:
    """Snapshot of matrix cache counters (`hits`, `misses`, `entries`, `bytes`)."""
    with _matrix_lock:
        _prune_closed_entries_locked()
        return {
            "hits": _matrix_hits,
            "misses": _matrix_misses,
            "entries": len(_matrix_cache),
            "bytes": _matrix_cache_bytes,
        }


def _matrix_marker(conn: sqlite3.Connection) -> tuple[int, int]:
    version = int(conn.execute("PRAGMA data_version").fetchone()[0])
    return version, int(conn.total_changes)


def _get_matrix_entry(
    conn: sqlite3.Connection,
    table: str,
    id_col: str,
    model: str,
    dims: int,
    np: Any,
    *,
    build_if_missing: bool = True,
) -> _MatrixEntry | None:
    """Fetch or build a contiguous float32 matrix for `(conn, model, dims, version, table)`.

    Returns `None` when caching is skipped (for example, a matrix larger than
    `MATRIX_CACHE_MAX_BYTES`) so callers fall back to the streaming scan path.
    """
    global _matrix_cache_bytes, _matrix_hits, _matrix_misses
    if dims <= 0 or not model:
        return None
    data_version, total_changes = _matrix_marker(conn)
    conn_id = id(conn)
    key: _MatrixKey = (conn_id, model, dims, data_version, total_changes, table)
    with _matrix_lock:
        _prune_closed_entries_locked()
        cached = _matrix_cache.get(key)
        if cached is not None and cached.conn is conn:
            _matrix_cache.move_to_end(key)
            _matrix_hits += 1
            return cached
        if not build_if_missing:
            return None
        _matrix_misses += 1

    # Load raw rows without holding `_matrix_lock`.
    sql = f"SELECT {id_col}, chunk_idx, vec, scale FROM {table} WHERE model = ? AND dims = ?"
    legacy_sql = (
        f"SELECT {id_col}, 0 AS chunk_idx, vec, NULL AS scale FROM {table} "
        "WHERE model = ? AND dims = ?"
    )
    try:
        rows = conn.execute(sql, (model, dims)).fetchall()
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "scale" not in msg and "chunk_idx" not in msg:
            raise
        rows = conn.execute(legacy_sql, (model, dims)).fetchall()

    f32_bytes = dims * 4
    ids: list[Any] = []
    chunk_indices: list[int] = []
    id_to_rows: dict[Any, list[int]] = {}
    f32_pos: list[int] = []
    f32_blobs: list[bytes] = []
    i8_pos: list[int] = []
    i8_blobs: list[bytes] = []
    i8_scales: list[float] = []
    cast_id = int if id_col == "note_id" else str

    for row in rows:
        raw_vec = row["vec"]
        raw = raw_vec if isinstance(raw_vec, bytes) else bytes(raw_vec)
        raw_scale = row["scale"]
        if raw_scale is None:
            if len(raw) != f32_bytes:
                continue
            pos = len(ids)
            f32_pos.append(pos)
            f32_blobs.append(raw)
        else:
            scale = float(raw_scale)
            if not math.isfinite(scale) or scale <= 0.0 or len(raw) != dims:
                continue
            pos = len(ids)
            i8_pos.append(pos)
            i8_blobs.append(raw)
            i8_scales.append(scale)
        item_id = cast_id(row[id_col])
        ids.append(item_id)
        chunk_indices.append(int(row["chunk_idx"]))
        id_to_rows.setdefault(item_id, []).append(pos)

    n_rows = len(ids)
    est_bytes = n_rows * dims * 4
    if est_bytes > MATRIX_CACHE_MAX_BYTES:
        return None

    mat: Any | None
    nbytes = 0
    if n_rows == 0:
        mat = None
    elif not f32_pos:
        raw_i8 = np.frombuffer(b"".join(i8_blobs), dtype=np.int8).reshape(n_rows, dims)
        built = raw_i8.astype(np.float32)
        built *= np.asarray(i8_scales, dtype=np.float32)[:, None]
        mat = built
        nbytes = int(built.nbytes)
    elif not i8_pos:
        built = np.frombuffer(b"".join(f32_blobs), dtype="<f4").reshape(n_rows, dims).copy()
        mat = built
        nbytes = int(built.nbytes)
    else:
        built = np.empty((n_rows, dims), dtype=np.float32)
        built[f32_pos] = np.frombuffer(b"".join(f32_blobs), dtype="<f4").reshape(-1, dims)
        mat_i8 = (
            np.frombuffer(b"".join(i8_blobs), dtype=np.int8).reshape(-1, dims).astype(np.float32)
        )
        mat_i8 *= np.asarray(i8_scales, dtype=np.float32)[:, None]
        built[i8_pos] = mat_i8
        mat = built
        nbytes = int(built.nbytes)

    if nbytes > MATRIX_CACHE_MAX_BYTES:
        return None

    entry = _MatrixEntry(
        conn=conn,
        conn_id=conn_id,
        table=table,
        model=model,
        dims=dims,
        data_version=data_version,
        total_changes=total_changes,
        ids=ids,
        chunk_indices=chunk_indices,
        id_to_rows=id_to_rows,
        mat=mat,
        nbytes=nbytes,
    )
    with _matrix_lock:
        _prune_closed_entries_locked()
        # Evict any superseded version for the exact same (conn, table, model, dims).
        for old_key in list(_matrix_cache):
            old = _matrix_cache[old_key]
            if old.conn is conn and old.table == table and old.model == model and old.dims == dims:
                _matrix_cache.pop(old_key, None)
                _matrix_cache_bytes = max(0, _matrix_cache_bytes - old.nbytes)
        while _matrix_cache and (
            _matrix_cache_bytes + entry.nbytes > MATRIX_CACHE_MAX_BYTES
            or len(_matrix_cache) >= MATRIX_CACHE_MAX_ENTRIES
        ):
            _, evicted = _matrix_cache.popitem(last=False)
            _matrix_cache_bytes = max(0, _matrix_cache_bytes - evicted.nbytes)
        _matrix_cache[key] = entry
        _matrix_cache_bytes += entry.nbytes
    return entry


@dataclass(frozen=True)
class ReindexReport:
    model: str
    facts_indexed: int
    facts_skipped: int
    notes_indexed: int
    notes_skipped: int
    errors: int
    last_error: str = ""


def last_embed_error() -> str:
    """Most recent embedding failure message (empty if the last call succeeded)."""
    with _state_lock:
        return _last_error


def _set_last_error(message: str) -> None:
    global _last_error
    with _state_lock:
        _last_error = message


def is_enabled(cfg: EmbeddingConfig) -> bool:
    return cfg.provider != "none"


def local_runtime_available() -> bool:
    """True when the packages of the `vector` extra are importable."""
    return not local.missing_packages()


def _is_e5(model_name: str) -> bool:
    low = model_name.casefold()
    return "e5-" in low or low.endswith(("-e5", "/e5", ":e5")) or low == "e5"


def _apply_model_prefix(model_name: str, text: str, *, is_query: bool) -> str:
    """Apply model-family retrieval prefixes when expected (E5, EmbeddingGemma)."""
    low_model = model_name.casefold()
    if _is_e5(model_name):
        prefix = "query: " if is_query else "passage: "
        return text if text.casefold().startswith(prefix) else prefix + text
    if "embeddinggemma" in low_model:
        prefix = "task: search result | query: " if is_query else "title: none | text: "
        return text if text.casefold().startswith(prefix) else prefix + text
    return text


def effective_model(cfg: EmbeddingConfig) -> str:
    """The model name vectors are stored under. Local/static names are case-insensitive."""
    if not is_enabled(cfg):
        return ""
    name = cfg.model.strip() or DEFAULT_MODELS.get(cfg.provider, "")
    return name.casefold() if cfg.provider in ("local", "static") else name


def similarity_profile(cfg: EmbeddingConfig) -> SimilarityProfile:
    """The cut-offs for the configured model, with any `[embeddings]` overrides applied."""
    if cfg.provider == "static":
        base = static_vec.STATIC_PROFILE
    elif _is_e5(effective_model(cfg)):
        base = E5_PROFILE
    else:
        base = GENERIC_PROFILE
    floor, conflict, strict = base.recall_floor, base.conflict, base.conflict_strict
    if cfg.recall_floor is not None:
        floor = cfg.recall_floor
    if cfg.conflict_similarity is not None:
        conflict = cfg.conflict_similarity
    if cfg.conflict_strict_similarity is not None:
        strict = cfg.conflict_strict_similarity
    return SimilarityProfile(recall_floor=floor, conflict=conflict, conflict_strict=strict)


def _normalize(vec: Sequence[float]) -> list[float]:
    # A remote reply is untrusted: a null, a nested list, a word or a 400-digit integer in the
    # vector is "no vector" (the caller then answers from the word index), not an exception.
    try:
        values = [float(x) for x in vec]
    except (TypeError, ValueError, OverflowError):
        return []
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 0.0 or not math.isfinite(norm):
        return []
    return [x / norm for x in values]


def content_hash_text(text: str) -> str:
    """Short stable SHA-256 prefix for content-addressable chunk vector reuse."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def pack_vector(vec: Sequence[float]) -> bytes:
    """L2-normalize and pack a vector as little-endian float32 bytes."""
    normed = _normalize(vec)
    if not normed:
        return b""
    return struct.pack(f"<{len(normed)}f", *normed)


def encode_and_pack_rotsq(vec: Sequence[float], *, include_header: bool = True) -> bytes:
    """Encode a vector with 4-bit FWHT rotation quantization and return packed bytes.

    Helper hook only: the SQLite `fact_embeddings` / `note_embeddings` schema stays on
    the shipped `0025` int8/float32 format for full backward compatibility.
    """
    return rotsq.rotsq_pack(rotsq.rotsq_encode(vec), include_header=include_header)


def pack_vector_int8(vec: Sequence[float]) -> tuple[bytes, float]:
    """L2-normalize and pack a vector as symmetric int8 bytes plus float scale."""
    normed = _normalize(vec)
    if not normed:
        return b"", 0.0
    max_abs = max(abs(x) for x in normed)
    if max_abs <= 0.0 or not math.isfinite(max_abs):
        return b"", 0.0
    scale = max_abs / 127.0
    np = local.load_numpy()
    if np is not None:
        arr = np.asarray(normed, dtype=np.float32)
        q = np.rint(arr / scale).clip(-127, 127).astype(np.int8)
        return q.tobytes(), float(scale)
    packed = struct.pack(
        f"<{len(normed)}b",
        *(max(-127, min(127, round(x / scale))) for x in normed),
    )
    return packed, float(scale)


def unpack_vector(blob: bytes, dims: int) -> list[float]:
    if not blob or dims <= 0 or len(blob) != dims * 4:
        return []
    return list(struct.unpack(f"<{dims}f", blob))


def unpack_vector_any(blob: bytes, dims: int, scale: float | None = None) -> list[float]:
    """Unpack either a legacy float32 BLOB (`scale is None`) or symmetric int8 BLOB."""
    if scale is None:
        return unpack_vector(blob, dims)
    if not blob or dims <= 0 or len(blob) != dims or not math.isfinite(scale) or scale <= 0.0:
        return []
    s = float(scale)
    return [q * s for q in struct.unpack(f"<{dims}b", blob)]


def cosine_similarity(query_vec: Sequence[float], blob: bytes, dims: int) -> float:
    """Dot product between an L2-normalized `query_vec` and a packed normalized `blob`."""
    if dims <= 0 or len(query_vec) != dims or len(blob) != dims * 4:
        return 0.0
    np = local.load_numpy()
    if np is not None:
        q = np.asarray(query_vec, dtype=np.float32)
        v = np.frombuffer(blob, dtype="<f4")
        return float(np.dot(q, v))
    arr = array.array("f")
    arr.frombytes(blob)
    sumprod = getattr(math, "sumprod", None)  # Python 3.12 and later
    if sumprod is not None:
        return float(sumprod(query_vec, arr))
    return float(sum(a * b for a, b in zip(query_vec, arr, strict=True)))


def cosine_similarity_any(
    query_vec: Sequence[float], blob: bytes, dims: int, scale: float | None = None
) -> float:
    """Dot product between `query_vec` and either a float32 (`scale=None`) or int8 BLOB."""
    if scale is None:
        return cosine_similarity(query_vec, blob, dims)
    if dims <= 0 or len(query_vec) != dims or len(blob) != dims:
        return 0.0
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    s = float(scale)
    np = local.load_numpy()
    if np is not None:
        q = np.asarray(query_vec, dtype=np.float32)
        v = np.frombuffer(blob, dtype=np.int8).astype(np.float32)
        return float(np.dot(q, v) * s)
    arr = array.array("b")
    arr.frombytes(blob)
    sumprod = getattr(math, "sumprod", None)
    dot = (
        float(sumprod(query_vec, arr))
        if sumprod is not None
        else float(sum(a * b for a, b in zip(query_vec, arr, strict=True)))
    )
    return dot * s


def _top_k_numpy(
    np: Any, keys: Sequence[_K], sims: Any, min_similarity: float, top_k: int
) -> list[tuple[_K, float]]:
    indices = np.flatnonzero(sims >= min_similarity)
    if indices.size == 0:
        return []
    if indices.size > top_k:
        cand_sims = sims[indices]
        part = np.argpartition(cand_sims, -top_k)[-top_k:]
        top_indices = indices[part]
        order = np.argsort(sims[top_indices])[::-1]
        picked = top_indices[order].tolist()
    else:
        order = np.argsort(sims[indices])[::-1]
        picked = indices[order].tolist()
    return [(keys[idx], float(sims[idx])) for idx in picked]


def score_blobs(
    query_vec: Sequence[float],
    items: Sequence[tuple[_K, bytes]],
    dims: int,
    *,
    min_similarity: float,
    top_k: int = MAX_SEMANTIC_CANDIDATES,
) -> list[tuple[_K, float]]:
    """Compute top-k cosine similarities over packed normalized float32 BLOBs.

    Uses a single vectorized matrix-vector multiply when NumPy is installed, avoiding
    per-row Python allocation overhead and skipping hydration of non-matching rows.
    """
    if dims <= 0 or len(query_vec) != dims or not items or top_k <= 0:
        return []
    expected_bytes = dims * 4
    valid_keys: list[_K] = []
    valid_blobs: list[bytes] = []
    for key, blob in items:
        raw = blob if isinstance(blob, bytes) else bytes(blob)
        if len(raw) == expected_bytes:
            valid_keys.append(key)
            valid_blobs.append(raw)
    if not valid_keys:
        return []

    np = local.load_numpy()
    if np is not None:
        q = np.asarray(query_vec, dtype=np.float32)
        mat = np.frombuffer(b"".join(valid_blobs), dtype="<f4").reshape(-1, dims)
        return _top_k_numpy(np, valid_keys, mat @ q, min_similarity, top_k)

    scored: list[tuple[_K, float]] = []
    for key, raw in zip(valid_keys, valid_blobs, strict=True):
        sim = cosine_similarity(query_vec, raw, dims)
        if sim >= min_similarity:
            scored.append((key, sim))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def score_blobs_any(
    query_vec: Sequence[float],
    items: Sequence[tuple[_K, bytes, float | None]],
    dims: int,
    *,
    min_similarity: float,
    top_k: int = MAX_SEMANTIC_CANDIDATES,
) -> list[tuple[_K, float]]:
    """Compute top-k cosine similarities over mixed float32 (`scale=None`) and int8 BLOBs."""
    if dims <= 0 or len(query_vec) != dims or not items or top_k <= 0:
        return []
    f32_keys: list[_K] = []
    f32_blobs: list[bytes] = []
    i8_keys: list[_K] = []
    i8_blobs: list[bytes] = []
    i8_scales: list[float] = []
    f32_bytes = dims * 4
    for key, blob, scale in items:
        raw = blob if isinstance(blob, bytes) else bytes(blob)
        if scale is None:
            if len(raw) == f32_bytes:
                f32_keys.append(key)
                f32_blobs.append(raw)
        elif math.isfinite(scale) and scale > 0.0 and len(raw) == dims:
            i8_keys.append(key)
            i8_blobs.append(raw)
            i8_scales.append(float(scale))
    if not f32_keys and not i8_keys:
        return []

    np = local.load_numpy()
    if np is not None:
        q = np.asarray(query_vec, dtype=np.float32)
        combined: list[tuple[_K, float]] = []
        if f32_keys:
            mat32 = np.frombuffer(b"".join(f32_blobs), dtype="<f4").reshape(-1, dims)
            combined.extend(_top_k_numpy(np, f32_keys, mat32 @ q, min_similarity, top_k))
        if i8_keys:
            mat8 = (
                np.frombuffer(b"".join(i8_blobs), dtype=np.int8)
                .reshape(-1, dims)
                .astype(np.float32)
            )
            scales_arr = np.asarray(i8_scales, dtype=np.float32)
            sims8 = (mat8 @ q) * scales_arr
            combined.extend(_top_k_numpy(np, i8_keys, sims8, min_similarity, top_k))
        if f32_keys and i8_keys:
            combined.sort(key=lambda pair: pair[1], reverse=True)
            return combined[:top_k]
        return combined

    scored: list[tuple[_K, float]] = []
    for key, raw in zip(f32_keys, f32_blobs, strict=True):
        sim = cosine_similarity(query_vec, raw, dims)
        if sim >= min_similarity:
            scored.append((key, sim))
    for key, raw, s in zip(i8_keys, i8_blobs, i8_scales, strict=True):
        sim = cosine_similarity_any(query_vec, raw, dims, s)
        if sim >= min_similarity:
            scored.append((key, sim))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def split_embed_chunks(
    text: str,
    *,
    chunk_chars: int = EMBED_CHUNK_CHARS,
    overlap: int = EMBED_CHUNK_OVERLAP,
    max_chunks: int = MAX_EMBED_CHUNKS,
) -> list[str]:
    """Split long text into overlapping windows snapped to whitespace, preserving the tail."""
    if len(text) <= chunk_chars:
        return [text]
    if max_chunks <= 1:
        return [text[:chunk_chars]]
    chunks: list[str] = []
    pos = 0
    n = len(text)
    while pos < n and len(chunks) < max_chunks:
        if len(chunks) == max_chunks - 1 and pos + chunk_chars < n:
            tail_start = max(pos, n - chunk_chars)
            if tail_start > pos:
                snap_limit = min(n - 1, tail_start + max(1, chunk_chars // 8))
                ws = text.find(" ", tail_start, snap_limit)
                nl = text.find("\n", tail_start, snap_limit)
                candidates = [i for i in (ws, nl) if i != -1]
                if candidates:
                    tail_start = min(candidates) + 1
            piece = text[tail_start:].strip()
            if piece:
                chunks.append(piece)
            break
        end = min(n, pos + chunk_chars)
        if end < n:
            min_end = pos + max(1, (chunk_chars * 4) // 5)
            if min_end < end:
                snap = max(text.rfind("\n", min_end, end), text.rfind(" ", min_end, end))
                if snap > pos:
                    end = snap
        piece = text[pos:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_pos = max(pos + 1, end - overlap)
        if 0 < next_pos < n and not text[next_pos - 1].isspace() and not text[next_pos].isspace():
            fwd_limit = min(end, next_pos + max(1, overlap // 2))
            for idx in range(next_pos, fwd_limit):
                if text[idx].isspace():
                    if idx + 1 < end:
                        next_pos = idx + 1
                    break
        pos = max(pos + 1, next_pos)
    return chunks or [text[:chunk_chars]]


def pool_chunk_scores(chunk_scores: Sequence[float]) -> float:
    """Combine chunk similarities for one document using top-2 weighting."""
    if not chunk_scores:
        return 0.0
    if len(chunk_scores) == 1:
        return float(chunk_scores[0])
    ordered = sorted((float(s) for s in chunk_scores), reverse=True)
    s1, s2 = ordered[0], ordered[1]
    return 0.80 * s1 + 0.20 * ((s1 + s2) / 2.0)


def _scan_top(
    query_vec: Sequence[float],
    rows: Iterable[tuple[_K, bytes]],
    dims: int,
    *,
    min_similarity: float,
    top_k: int = MAX_SEMANTIC_CANDIDATES,
) -> list[tuple[_K, float]]:
    """`score_blobs` over a stream of rows, `SCAN_CHUNK_ROWS` at a time.

    Memory stays at one chunk however large the table is; the result is the same top-k.
    """
    best: list[tuple[_K, float]] = []
    chunk: list[tuple[_K, bytes]] = []

    def take(items: list[tuple[_K, bytes]]) -> None:
        nonlocal best
        found = score_blobs(query_vec, items, dims, min_similarity=min_similarity, top_k=top_k)
        if found:
            best = sorted([*best, *found], key=lambda pair: pair[1], reverse=True)[:top_k]

    for item in rows:
        chunk.append(item)
        if len(chunk) >= SCAN_CHUNK_ROWS:
            take(chunk)
            chunk = []
    if chunk:
        take(chunk)
    return best


def unload_local_models() -> int:
    """Drop local/static models from memory and clear query and vector matrix caches."""
    with _state_lock:
        _query_cache.clear()
    clear_matrix_cache()
    static_vec.unload()
    return local.unload()


# Maximum bytes accepted from a remote embedding endpoint (a single vector JSON).
_MAX_REMOTE_RESPONSE_BYTES = 1_000_000
_MAX_REMOTE_BATCH_RESPONSE_BYTES = 16_000_000


def _validate_remote_url(url: str) -> None:
    """Defence in depth: never POST credentials/text over plain http to a public host.

    Used even when a config was constructed without going through
    `scope.parse_embeddings` (e.g. directly in code or tests).
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.username is not None or parsed.password is not None:
        raise IngatanError("Embedding endpoint must not contain credentials.")
    host = (parsed.hostname or "").casefold()
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http" and is_private_or_loopback_host(host):
        return
    raise IngatanError(
        f"Refusing to send embedding text/keys to {parsed.scheme or 'no-scheme'} endpoint "
        f"{host!r}: use https, except http to a loopback/private address."
    )


def _open(request: urllib.request.Request, deadline: Deadline) -> Any:
    """Send `request` without following redirects, timed by `deadline`.

    A loopback or private address (a local Ollama, say) is reached directly: the proxy
    settings of the environment would otherwise send the text to the proxy first.
    """
    host = urllib.parse.urlparse(request.full_url).hostname or ""
    opener = build_opener(deadline, skip_proxy=is_private_or_loopback_host(host))
    return opener.open(request, timeout=deadline.seconds)


def _validate_model_name(model_name: str) -> str:
    if any(part in model_name for part in ("..", "?", "#", "\\", "\n", "\r")):
        raise IngatanError(f"Invalid embedding model name {model_name!r}.")
    return model_name


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    *,
    max_response_bytes: int = _MAX_REMOTE_RESPONSE_BYTES,
) -> dict[str, Any]:
    import http.client
    import urllib.error
    import urllib.request

    # Loaded here, before the deadline starts: it is for the request, not for imports.
    import ingatan.scope._opener  # noqa: F401  # pyright: ignore[reportUnusedImport]

    _validate_remote_url(url)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with Deadline(timeout) as deadline:
        try:
            with _open(req, deadline) as resp:
                try:
                    raw = resp.read(max_response_bytes + 1)
                except TypeError:  # test doubles that accept no length argument
                    raw = resp.read()
        except (OSError, http.client.HTTPException) as exc:
            if deadline.expired and not isinstance(exc, urllib.error.URLError):
                raise TimeoutError(f"no complete answer within {timeout:g} s") from exc
            raise
        if deadline.expired:
            raise TimeoutError(f"no complete answer within {timeout:g} s")
    if len(raw) > max_response_bytes:
        raise IngatanError("Remote embedding endpoint returned an oversized response.")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except RecursionError as exc:
        raise ValueError("Remote embedding response is nested too deeply to parse.") from exc
    return parsed if isinstance(parsed, dict) else {}


def _embed_local_batch(
    cfg: EmbeddingConfig, model_name: str, texts: Sequence[str], *, is_query: bool
) -> list[list[float] | None]:
    prepared = [_apply_model_prefix(model_name, t, is_query=is_query) for t in texts]
    if cfg.shared:
        # One process holds the model for every server of this data folder. When it cannot
        # be reached this raises an `OSError`, which the callers turn into "no vector": the
        # model is never loaded into this process as a fallback.
        # In small batches: one request then never holds the shared model for long, and
        # another session's query gets its turn between two of them.
        vectors: list[list[float]] = []
        for start in range(0, len(prepared), SHARED_BATCH_SIZE):
            vectors.extend(
                shared.embed(
                    prepared[start : start + SHARED_BATCH_SIZE],
                    model_name=model_name,
                    model_dir=cfg.model_dir,
                    threads=cfg.threads,
                    idle_unload_seconds=cfg.idle_unload_seconds,
                    timeout=cfg.timeout,
                )
            )
    else:
        vectors = local.embed(
            prepared,
            model_name=model_name,
            model_dir=cfg.model_dir,
            threads=cfg.threads,
            idle_unload_seconds=cfg.idle_unload_seconds,
        )
    return [vec if vec else None for vec in vectors]


def _embed_ollama(
    cfg: EmbeddingConfig, model_name: str, text: str, *, is_query: bool
) -> list[float] | None:
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["ollama"]) or DEFAULT_BASES["ollama"]
    ).rstrip("/")
    prepared = _apply_model_prefix(model_name, text, is_query=is_query)
    data = _http_post_json(
        f"{base}/api/embed", {"model": model_name, "input": prepared}, {}, cfg.timeout
    )
    embs = data.get("embeddings")
    if isinstance(embs, list) and embs and isinstance(embs[0], list):
        return _normalize(embs[0])
    single = data.get("embedding")
    if isinstance(single, list) and single:
        return _normalize(single)
    return None


def _embed_openai(cfg: EmbeddingConfig, model_name: str, text: str) -> list[float] | None:
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["openai"]) or DEFAULT_BASES["openai"]
    ).rstrip("/")
    key_env = cfg.api_key_env or DEFAULT_KEY_ENVS["openai"]
    api_key = (os.environ.get(key_env) or "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = _http_post_json(
        f"{base}/embeddings", {"model": model_name, "input": text}, headers, cfg.timeout
    )
    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        emb = items[0].get("embedding")
        if isinstance(emb, list) and emb:
            return _normalize(emb)
    return None


def _embed_gemini(
    cfg: EmbeddingConfig, model_name: str, text: str, *, is_query: bool
) -> list[float] | None:
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["gemini"]) or DEFAULT_BASES["gemini"]
    ).rstrip("/")
    key_env = cfg.api_key_env or DEFAULT_KEY_ENVS["gemini"]
    api_key = (os.environ.get(key_env) or "").strip()
    if not api_key:
        return None
    full_model = model_name if model_name.startswith("models/") else f"models/{model_name}"
    # Quote each path segment so a model name can never inject a query string or traversal.
    quoted_model = "/".join(urllib.parse.quote(part, safe="") for part in full_model.split("/"))
    payload: dict[str, Any] = {
        "model": full_model,
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
    }
    # The key travels in a header, not in the URL: URLs end up in logs and error messages.
    data = _http_post_json(
        f"{base}/{quoted_model}:embedContent", payload, {"x-goog-api-key": api_key}, cfg.timeout
    )
    emb = data.get("embedding")
    if isinstance(emb, dict):
        values = emb.get("values")
        if isinstance(values, list) and values:
            return _normalize(values)
    return None


def _embed_ollama_batch(
    cfg: EmbeddingConfig, model_name: str, texts: Sequence[str], *, is_query: bool
) -> list[list[float] | None] | None:
    """Batch embed via Ollama `/api/embed`. Returns None if the endpoint does not return a batch."""
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["ollama"]) or DEFAULT_BASES["ollama"]
    ).rstrip("/")
    prepared = [_apply_model_prefix(model_name, redact(t), is_query=is_query) for t in texts]
    limit = min(_MAX_REMOTE_BATCH_RESPONSE_BYTES, _MAX_REMOTE_RESPONSE_BYTES * len(prepared))
    data = _http_post_json(
        f"{base}/api/embed",
        {"model": model_name, "input": prepared},
        {},
        cfg.timeout,
        max_response_bytes=limit,
    )
    embs = data.get("embeddings")
    if not isinstance(embs, list) or len(embs) != len(prepared):
        return None
    out: list[list[float] | None] = []
    for item in embs:
        normed = _normalize(item) if isinstance(item, list) else []
        out.append(normed or None)
    return out


def _embed_openai_batch(
    cfg: EmbeddingConfig, model_name: str, texts: Sequence[str]
) -> list[list[float] | None] | None:
    """Batch embed via OpenAI-compatible `/embeddings`. Returns None if shape is unexpected."""
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["openai"]) or DEFAULT_BASES["openai"]
    ).rstrip("/")
    key_env = cfg.api_key_env or DEFAULT_KEY_ENVS["openai"]
    api_key = (os.environ.get(key_env) or "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    prepared = [redact(t) for t in texts]
    limit = min(_MAX_REMOTE_BATCH_RESPONSE_BYTES, _MAX_REMOTE_RESPONSE_BYTES * len(prepared))
    data = _http_post_json(
        f"{base}/embeddings",
        {"model": model_name, "input": prepared},
        headers,
        cfg.timeout,
        max_response_bytes=limit,
    )
    items = data.get("data")
    if not isinstance(items, list) or len(items) != len(prepared):
        return None
    out: list[list[float] | None] = [None for _ in prepared]
    seen: set[int] = set()
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        raw_idx = item.get("index", pos)
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or not 0 <= raw_idx < len(out):
            return None
        if raw_idx in seen:
            return None
        seen.add(raw_idx)
        emb = item.get("embedding")
        normed = _normalize(emb) if isinstance(emb, list) else []
        out[raw_idx] = normed or None
    return out


def _embed_gemini_batch(
    cfg: EmbeddingConfig, model_name: str, texts: Sequence[str], *, is_query: bool
) -> list[list[float] | None] | None:
    """Batch embed via Gemini `:batchEmbedContents`. Returns None if unconfigured or unexpected."""
    model_name = _validate_model_name(model_name)
    base = (
        validate_api_base(cfg.api_base or DEFAULT_BASES["gemini"]) or DEFAULT_BASES["gemini"]
    ).rstrip("/")
    key_env = cfg.api_key_env or DEFAULT_KEY_ENVS["gemini"]
    api_key = (os.environ.get(key_env) or "").strip()
    if not api_key:
        return None
    full_model = model_name if model_name.startswith("models/") else f"models/{model_name}"
    quoted_model = "/".join(urllib.parse.quote(part, safe="") for part in full_model.split("/"))
    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    requests = [
        {
            "model": full_model,
            "content": {"parts": [{"text": redact(t)}]},
            "taskType": task_type,
        }
        for t in texts
    ]
    limit = min(_MAX_REMOTE_BATCH_RESPONSE_BYTES, _MAX_REMOTE_RESPONSE_BYTES * len(requests))
    data = _http_post_json(
        f"{base}/{quoted_model}:batchEmbedContents",
        {"requests": requests},
        {"x-goog-api-key": api_key},
        cfg.timeout,
        max_response_bytes=limit,
    )
    embs = data.get("embeddings")
    if not isinstance(embs, list) or len(embs) != len(requests):
        return None
    out: list[list[float] | None] = []
    for emb in embs:
        values = emb.get("values") if isinstance(emb, dict) else None
        normed = _normalize(values) if isinstance(values, list) else []
        out.append(normed or None)
    return out


def _embed_raw_prepared(
    cfg: EmbeddingConfig, send_text: str, *, is_query: bool
) -> list[float] | None:
    if not is_enabled(cfg) or not send_text.strip():
        return None
    model_name = effective_model(cfg)
    if not model_name:
        return None
    if cfg.provider == "local":
        return _embed_local_batch(cfg, model_name, [send_text], is_query=is_query)[0]
    if cfg.provider == "static":
        return static_vec.embed_text(
            send_text,
            model_name=model_name,
            model_dir=cfg.static_table or cfg.model_dir,
        )
    if cfg.provider == "ollama":
        return _embed_ollama(cfg, model_name, send_text, is_query=is_query)
    if cfg.provider == "openai":
        return _embed_openai(cfg, model_name, send_text)
    if cfg.provider == "gemini":
        return _embed_gemini(cfg, model_name, send_text, is_query=is_query)
    return None


def _embed_raw(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float] | None:
    if not is_enabled(cfg) or not text.strip():
        return None
    # Local/static providers never leave the machine. Anything else is remote: redact
    # secrets from the text before it is POSTed (queries in particular reach
    # recall unredacted, unlike fact text which is cleaned at write time).
    send_text = text if cfg.provider in ("local", "static") else redact(text)
    return _embed_raw_prepared(cfg, send_text, is_query=is_query)


_DEFAULT_EMBED_RAW = _embed_raw


# What a provider can raise at run time. `IngatanError` covers an unknown local model name.
def _embed_errors() -> tuple[type[BaseException], ...]:
    # `URLError` is an `OSError`; `http.client` is only loaded once something went wrong.
    import http.client

    return (
        ImportError,
        OSError,
        ValueError,
        RedirectRefused,
        http.client.HTTPException,
        RuntimeError,
        IngatanError,
    )


def embed_text(cfg: EmbeddingConfig, text: str, *, is_query: bool = False) -> list[float] | None:
    """Compute an L2-normalized embedding vector, returning `None` on any failure.

    Remote providers receive redacted text only (see `_embed_raw`); the query
    cache key uses the same form, so a secret query is never kept in memory in
    clear text.
    """
    if not is_enabled(cfg) or not text.strip():
        return None
    model_name = effective_model(cfg)
    cache_text = text if cfg.provider in ("local", "static") else redact(text)
    cache_key = (id(_embed_raw), cfg.provider, model_name, cache_text)
    if is_query:
        with _state_lock:
            cached = _query_cache.get(cache_key)
            if cached is not None:
                _query_cache.move_to_end(cache_key)
                return unpack_vector(cached, len(cached) // 4)
    try:
        if _embed_raw is _DEFAULT_EMBED_RAW:
            # Reuse `cache_text` directly to avoid calling `redact()` twice on remote queries.
            vec = _embed_raw_prepared(cfg, cache_text, is_query=is_query)
        else:
            vec = _embed_raw(cfg, text, is_query=is_query)
    except _embed_errors() as exc:
        _set_last_error(f"{type(exc).__name__}: {exc}")
        return None
    if not vec:
        _set_last_error(f"Provider '{cfg.provider}' returned an empty embedding vector.")
        return None
    packed = pack_vector(vec)
    if not packed:
        _set_last_error(
            f"Provider '{cfg.provider}' returned a non-finite or zero embedding vector."
        )
        return None
    _set_last_error("")
    if is_query:
        with _state_lock:
            _query_cache[cache_key] = packed
            _query_cache.move_to_end(cache_key)
            while len(_query_cache) > _QUERY_CACHE_MAX:
                _query_cache.popitem(last=False)
    return vec


def probe_embedding(cfg: EmbeddingConfig) -> int:
    """Embed one test sentence and return its vector dimensions, or raise `IngatanError`.

    A health check (`ingatan doctor`, `setup`, `embeddings enable`). With `shared` on it
    still loads the local model in this process: a check that started the shared process
    would leave it running, holding the model, long after the command that asked is gone.
    Whether that process answers is a question of its own (`shared.status`).
    """
    if not is_enabled(cfg):
        return 0
    if cfg.shared:
        cfg = dataclasses.replace(cfg, shared=False)
    model_name = effective_model(cfg)
    try:
        vec = _embed_raw(cfg, "ingatan embedding health check", is_query=True)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _set_last_error(msg)
        raise IngatanError(
            f"Embedding probe failed for {cfg.provider} ({model_name}): {msg}"
        ) from exc
    if not vec:
        msg = f"Provider '{cfg.provider}' ({model_name}) returned an empty embedding vector."
        _set_last_error(msg)
        raise IngatanError(msg)
    _set_last_error("")
    return len(vec)


def embed_batch(
    cfg: EmbeddingConfig, texts: Sequence[str], *, is_query: bool = False
) -> list[list[float] | None]:
    """Embed several texts, in order. Batched for local and remote providers, with safe
    per-item fallback if a remote endpoint does not accept batch requests.

    A text that is empty or fails gets `None`. Never raises.
    """
    if not texts:
        return []
    if not is_enabled(cfg):
        return [None for _ in texts]
    model_name = effective_model(cfg)
    if model_name and _embed_raw is _DEFAULT_EMBED_RAW:
        wanted = [(i, t) for i, t in enumerate(texts) if t.strip()]
        out: list[list[float] | None] = [None for _ in texts]
        if not wanted:
            return out
        if cfg.provider == "local":
            try:
                vecs = _embed_local_batch(
                    cfg, model_name, [t for _, t in wanted], is_query=is_query
                )
            except _embed_errors() as exc:
                _set_last_error(f"{type(exc).__name__}: {exc}")
                return out
            _set_last_error("")
            for (index, _), vec in zip(wanted, vecs, strict=True):
                out[index] = vec if (vec and pack_vector(vec)) else None
            return out
        if cfg.provider == "static":
            vecs = static_vec.embed_batch(
                [t for _, t in wanted],
                model_name=model_name,
                model_dir=cfg.static_table or cfg.model_dir,
            )
            _set_last_error("")
            for (index, _), vec in zip(wanted, vecs, strict=True):
                out[index] = vec if (vec and pack_vector(vec)) else None
            return out
        if len(wanted) > 1 and cfg.provider in ("ollama", "openai", "gemini"):
            batch_texts = [t for _, t in wanted]
            batch_vecs: list[list[float] | None] | None = None
            try:
                if cfg.provider == "ollama":
                    batch_vecs = _embed_ollama_batch(
                        cfg, model_name, batch_texts, is_query=is_query
                    )
                elif cfg.provider == "openai":
                    batch_vecs = _embed_openai_batch(cfg, model_name, batch_texts)
                elif cfg.provider == "gemini":
                    batch_vecs = _embed_gemini_batch(
                        cfg, model_name, batch_texts, is_query=is_query
                    )
            except _embed_errors():
                batch_vecs = None
            if batch_vecs is not None and len(batch_vecs) == len(wanted):
                _set_last_error("")
                for (index, _), vec in zip(wanted, batch_vecs, strict=True):
                    out[index] = vec if (vec and pack_vector(vec)) else None
                return out
    return [embed_text(cfg, t, is_query=is_query) for t in texts]


def embed_fact_chunks(cfg: EmbeddingConfig, text: str) -> list[list[float]]:
    """Embed a fact (or note) text, splitting long inputs into sliding chunks."""
    if not is_enabled(cfg) or not text.strip():
        return []
    chunks = split_embed_chunks(text)
    if not chunks:
        return []
    if len(chunks) == 1:
        vec = embed_text(cfg, chunks[0], is_query=False)
        return [vec] if vec else []
    vecs = embed_batch(cfg, chunks, is_query=False)
    if not vecs or any(not vec for vec in vecs):
        return []
    return [vec for vec in vecs if vec]


# A vector is written only while its row exists. The model runs before the write lock is
# taken, so the row can be forgotten in between; the vector must not outlive it.
_FACT_UPSERT = (
    "INSERT INTO fact_embeddings "
    "(fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
    "SELECT ?, ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM facts WHERE id = ?) "
    "ON CONFLICT(fact_id, chunk_idx, model) DO UPDATE SET "
    "dims = excluded.dims, scale = excluded.scale, vec = excluded.vec, "
    "content_hash = excluded.content_hash, updated_at = excluded.updated_at"
)
_NOTE_UPSERT = (
    "INSERT INTO note_embeddings "
    "(note_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
    "SELECT ?, ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM notes WHERE id = ?) "
    "ON CONFLICT(note_id, chunk_idx, model) DO UPDATE SET "
    "dims = excluded.dims, scale = excluded.scale, vec = excluded.vec, "
    "content_hash = excluded.content_hash, updated_at = excluded.updated_at"
)


def _pack_chunk_vectors(
    vectors: Sequence[Sequence[float] | None],
) -> list[tuple[int, int, float, bytes]]:
    packed: list[tuple[int, int, float, bytes]] = []
    for vec in vectors:
        if not vec:
            return []
        blob, scale = pack_vector_int8(vec)
        if not blob:
            return []
        packed.append((len(packed), len(vec), scale, blob))
    return packed


def store_fact_chunks(
    conn: sqlite3.Connection,
    fact_id: str,
    text: str,
    cfg: EmbeddingConfig,
    *,
    vectors: Sequence[Sequence[float] | None],
    fence_token: int | None = None,
) -> bool:
    """Store int8-quantized chunk vectors for `fact_id`. Respects DeleteFence and row existence."""
    if not is_enabled(cfg) or not vectors:
        return False
    packed = _pack_chunk_vectors(vectors)
    if not packed:
        return False
    model = effective_model(cfg)
    if not model:
        return False
    chash = content_hash_text(text)
    now = timeutil.iso(timeutil.now())
    with transaction(conn):
        if fence_token is not None and DELETE_FENCE.is_blocked(
            fence_token, conn_fence_key(conn), fact_id
        ):
            return False
        stored_any = False
        for chunk_idx, dims, scale, blob in packed:
            cursor = conn.execute(
                _FACT_UPSERT,
                (fact_id, chunk_idx, model, dims, scale, blob, chash, now, fact_id),
            )
            if cursor.rowcount > 0:
                stored_any = True
        if stored_any:
            conn.execute(
                "DELETE FROM fact_embeddings WHERE fact_id = ? AND model = ? AND chunk_idx >= ?",
                (fact_id, model, len(packed)),
            )
    return stored_any


def store_fact_embedding(
    conn: sqlite3.Connection,
    fact_id: str,
    text: str,
    cfg: EmbeddingConfig,
    *,
    vector: Sequence[float] | None = None,
    vectors: Sequence[Sequence[float] | None] | None = None,
    fence_token: int | None = None,
) -> bool:
    """Store (or update) a fact's normalized int8 vector(s) in `fact_embeddings`.

    Pass `vector` or `vectors` when calling inside a write transaction: without them the
    text is embedded here, and a model call must never run while the database is locked.

    Nothing is stored, and False is returned, when the fact row is gone or blocked by
    `DeleteFence`: a vector that arrives after `forget` must not bring a trace back.
    """
    if not is_enabled(cfg):
        return False
    if vectors is not None:
        return store_fact_chunks(conn, fact_id, text, cfg, vectors=vectors, fence_token=fence_token)
    if vector is not None:
        return store_fact_chunks(
            conn, fact_id, text, cfg, vectors=[vector], fence_token=fence_token
        )
    computed = embed_fact_chunks(cfg, text)
    if not computed:
        return False
    return store_fact_chunks(conn, fact_id, text, cfg, vectors=computed, fence_token=fence_token)


def store_note_chunks(
    conn: sqlite3.Connection,
    note_id: int,
    heading: str,
    text: str,
    cfg: EmbeddingConfig,
    *,
    vectors: Sequence[Sequence[float] | None] | None = None,
    packed_chunks: Sequence[tuple[int, int, float | None, bytes]] | None = None,
    content_hash: str | None = None,
    fence_token: int | None = None,
) -> bool:
    """Store int8-quantized (or reused pre-packed) chunk vectors for `note_id`."""
    if not is_enabled(cfg):
        return False
    rows: list[tuple[int, int, float | None, bytes]]
    if packed_chunks is not None:
        rows = list(packed_chunks)
    elif vectors is not None:
        rows = [
            (chunk_idx, dims, scale, blob)
            for chunk_idx, dims, scale, blob in _pack_chunk_vectors(vectors)
        ]
    else:
        return False
    if not rows:
        return False
    model = effective_model(cfg)
    if not model:
        return False
    combined = f"{heading}\n{text}".strip()
    chash = content_hash if content_hash is not None else content_hash_text(combined)
    now = timeutil.iso(timeutil.now())
    item_key = f"note:{note_id}"
    with transaction(conn):
        if fence_token is not None and DELETE_FENCE.is_blocked(
            fence_token, conn_fence_key(conn), item_key
        ):
            return False
        stored_any = False
        for chunk_idx, dims, scale, blob in rows:
            cursor = conn.execute(
                _NOTE_UPSERT,
                (note_id, chunk_idx, model, dims, scale, blob, chash, now, note_id),
            )
            if cursor.rowcount > 0:
                stored_any = True
        if stored_any:
            conn.execute(
                "DELETE FROM note_embeddings WHERE note_id = ? AND model = ? AND chunk_idx >= ?",
                (note_id, model, len(rows)),
            )
    return stored_any


def store_note_embedding(
    conn: sqlite3.Connection,
    note_id: int,
    heading: str,
    text: str,
    cfg: EmbeddingConfig,
    *,
    vector: Sequence[float] | None = None,
    vectors: Sequence[Sequence[float] | None] | None = None,
    fence_token: int | None = None,
) -> bool:
    """Store (or update) a document note's normalized int8 vector(s) in `note_embeddings`.

    Pass `vector` or `vectors` when calling inside a write transaction (see
    `store_fact_embedding`). Nothing is stored, and False is returned, when the note row is gone.
    """
    if not is_enabled(cfg):
        return False
    if vectors is not None:
        return store_note_chunks(
            conn, note_id, heading, text, cfg, vectors=vectors, fence_token=fence_token
        )
    if vector is not None:
        return store_note_chunks(
            conn, note_id, heading, text, cfg, vectors=[vector], fence_token=fence_token
        )
    combined = f"{heading}\n{text}".strip()
    computed = embed_fact_chunks(cfg, combined)
    if not computed:
        return False
    return store_note_chunks(
        conn, note_id, heading, text, cfg, vectors=computed, fence_token=fence_token
    )


_IN_WINDOW_SQL = (
    "((f.valid_from >= :w_start AND f.valid_from <= :w_end) OR "
    "EXISTS (SELECT 1 FROM fact_dates fd "
    "WHERE fd.fact_seq = f.seq AND fd.d_start <= :d_end AND fd.d_end >= :d_start))"
)


def _trim_best(best: dict[_K, float], cap: int) -> None:
    if len(best) <= cap:
        return
    keep = sorted(best.items(), key=lambda pair: pair[1], reverse=True)[:cap]
    best.clear()
    best.update(keep)


def _apply_chunk_pooling(
    conn: sqlite3.Connection,
    query_vec: Sequence[float],
    dims: int,
    model: str,
    best_max: dict[_K, float],
    seen_multi: set[_K],
    *,
    table: str,
    id_col: str,
    min_similarity: float,
) -> None:
    """Re-score all chunks for multi-chunk candidates via `pool_chunk_scores`."""
    to_pool = [key for key in best_max if key in seen_multi]
    if not to_pool:
        return
    for start in range(0, len(to_pool), 500):
        batch = to_pool[start : start + 500]
        marks = ",".join("?" for _ in batch)
        try:
            rows = conn.execute(
                f"SELECT {id_col}, vec, scale FROM {table} "
                f"WHERE model = ? AND dims = ? AND {id_col} IN ({marks})",
                (model, dims, *batch),
            ).fetchall()
        except sqlite3.OperationalError:
            continue
        grouped: dict[Any, list[float]] = {}
        for r in rows:
            raw_id = r[id_col]
            scale = float(r["scale"]) if r["scale"] is not None else None
            sim = cosine_similarity_any(query_vec, bytes(r["vec"]), dims, scale)
            grouped.setdefault(raw_id, []).append(sim)
        for key in batch:
            sims = grouped.get(key)
            if not sims:
                continue
            pooled = pool_chunk_scores(sims)
            if pooled >= min_similarity:
                best_max[key] = pooled
            else:
                best_max.pop(key, None)


def _scan_top_pooled(
    conn: sqlite3.Connection,
    query_vec: Sequence[float],
    rows: Iterable[tuple[_K, int, bytes, float | None]],
    dims: int,
    model: str,
    *,
    table: str,
    id_col: str,
    min_similarity: float,
    top_k: int = MAX_SEMANTIC_CANDIDATES,
) -> list[tuple[_K, float]]:
    """Stream-score rows in chunks with dual float32/int8 decoding and top-2 chunk pooling."""
    if top_k <= 0:
        return []
    cap = max(top_k * 4, 200)
    best_max: dict[_K, float] = {}
    seen_multi: set[_K] = set()
    chunk: list[tuple[_K, bytes, float | None]] = []

    def flush() -> None:
        if not chunk:
            return
        found = score_blobs_any(query_vec, chunk, dims, min_similarity=min_similarity, top_k=cap)
        chunk.clear()
        for key, sim in found:
            if sim > best_max.get(key, -2.0):
                best_max[key] = sim
        _trim_best(best_max, cap)

    for key, chunk_idx, blob, scale in rows:
        if chunk_idx > 0:
            seen_multi.add(key)
        chunk.append((key, blob, scale))
        if len(chunk) >= SCAN_CHUNK_ROWS:
            flush()
    flush()
    if not best_max:
        return []
    _apply_chunk_pooling(
        conn,
        query_vec,
        dims,
        model,
        best_max,
        seen_multi,
        table=table,
        id_col=id_col,
        min_similarity=min_similarity,
    )
    return sorted(best_max.items(), key=lambda pair: pair[1], reverse=True)[:top_k]


def _hydrate_matched(
    conn: sqlite3.Connection,
    matched: Sequence[tuple[str, float]],
    scores: dict[str, float],
    rows_out: dict[str, tuple[sqlite3.Connection, sqlite3.Row]],
) -> None:
    if not matched:
        return
    matched_ids = [fid for fid, _ in matched]
    marks = ",".join("?" for _ in matched_ids)
    hydrated = {
        str(r["id"]): r
        for r in conn.execute(f"SELECT * FROM facts WHERE id IN ({marks})", matched_ids)
    }
    for fid, sim in matched:
        row = hydrated.get(fid)
        if row is not None:
            scores[fid] = sim
            rows_out[fid] = (conn, row)


def _pool_from_matrix(
    entry: _MatrixEntry, sims: Any, allowed_ids: Iterable[Any], *, floor: float
) -> list[tuple[Any, float]]:
    scored: list[tuple[Any, float]] = []
    for item_id in allowed_ids:
        row_idxs = entry.id_to_rows.get(item_id)
        if not row_idxs:
            continue
        if len(row_idxs) == 1:
            sim = float(sims[row_idxs[0]])
        else:
            sim = pool_chunk_scores([float(sims[r]) for r in row_idxs])
        if sim >= floor:
            scored.append((item_id, sim))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _scan_fact_vectors(
    ctx: Context,
    vec: Sequence[float],
    *,
    validity_sql: str,
    time_param: str,
    floor: float,
    top_k: int,
    category: str | None = None,
    window: DateWindow | None = None,
) -> tuple[dict[str, float], dict[str, tuple[sqlite3.Connection, sqlite3.Row]]]:
    """Scan stored `fact_embeddings` against `vec` and hydrate matching visible rows."""
    cfg = ctx.scope.embeddings
    model = effective_model(cfg)
    dims = len(vec)
    scores: dict[str, float] = {}
    rows_out: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    in_category = " AND f.category = :category" if category is not None else ""
    in_window = f" AND {_IN_WINDOW_SQL}" if window is not None else ""
    np = local.load_numpy()
    for conn in ctx.connections():
        params: dict[str, Any] = {
            "model": model,
            "dims": dims,
            "now": time_param,
            **ctx.params,
        }
        if category is not None:
            params["category"] = category
        if window is not None:
            params.update(
                w_start=window.start,
                w_end=window.end,
                d_start=window.start_date,
                d_end=window.end_date,
            )

        entry = (
            _get_matrix_entry(conn, "fact_embeddings", "fact_id", model, dims, np)
            if np is not None
            else None
        )
        if entry is not None and np is not None:
            if entry.mat is None or not entry.ids:
                continue
            q = np.asarray(vec, dtype=np.float32)
            sims = entry.mat @ q
            hit_indices = np.flatnonzero(sims >= floor)
            if hit_indices.size == 0:
                continue
            hit_ids = list({str(entry.ids[idx]) for idx in hit_indices.tolist()})
            allowed: list[str] = []
            for start in range(0, len(hit_ids), 500):
                batch = hit_ids[start : start + 500]
                batch_params: dict[str, Any] = {
                    "now": time_param,
                    **ctx.params,
                }
                if category is not None:
                    batch_params["category"] = category
                if window is not None:
                    batch_params.update(
                        w_start=window.start,
                        w_end=window.end,
                        d_start=window.start_date,
                        d_end=window.end_date,
                    )
                marks_parts: list[str] = []
                for idx, fid in enumerate(batch):
                    key = f"_mid_{idx}"
                    batch_params[key] = fid
                    marks_parts.append(f":{key}")
                rows = conn.execute(
                    f"SELECT f.id FROM facts f WHERE f.id IN ({','.join(marks_parts)}) "
                    f"AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')}"
                    f"{in_category}{in_window}",
                    batch_params,
                ).fetchall()
                allowed.extend(str(r["id"]) for r in rows)
            if not allowed:
                continue
            matched = [
                (str(fid), sim)
                for fid, sim in _pool_from_matrix(entry, sims, allowed, floor=floor)[:top_k]
            ]
            _hydrate_matched(conn, matched, scores, rows_out)
            continue

        # Phase 1: lightweight streaming scan of (fact_id, chunk_idx, vec, scale).
        where_clause = (
            f"WHERE e.model = :model AND e.dims = :dims AND {validity_sql} "
            f"AND {ctx.visible_sql(conn, alias='f')}{in_category}{in_window}"
        )
        sql = (
            "SELECT e.fact_id, e.chunk_idx, e.vec, e.scale FROM fact_embeddings e "
            f"JOIN facts f ON f.id = e.fact_id {where_clause}"
        )
        legacy_sql = (
            "SELECT e.fact_id, 0 AS chunk_idx, e.vec, NULL AS scale FROM fact_embeddings e "
            f"JOIN facts f ON f.id = e.fact_id {where_clause}"
        )
        try:
            cursor = conn.execute(sql, params)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "scale" not in msg and "chunk_idx" not in msg:
                raise
            cursor = conn.execute(legacy_sql, params)
        matched = _scan_top_pooled(
            conn,
            vec,
            (
                (
                    str(r["fact_id"]),
                    int(r["chunk_idx"]),
                    r["vec"],
                    float(r["scale"]) if r["scale"] is not None else None,
                )
                for r in cursor
            ),
            dims,
            model,
            table="fact_embeddings",
            id_col="fact_id",
            min_similarity=floor,
            top_k=top_k,
        )
        _hydrate_matched(conn, matched, scores, rows_out)
    return scores, rows_out


def semantic_fact_scores_split(
    ctx: Context,
    query: str,
    *,
    live_sql: str,
    superseded_sql: str,
    time_param: str,
    min_similarity: float | None = None,
    query_vec: Sequence[float] | None = None,
    category: str | None = None,
    window: DateWindow | None = None,
    superseded_top_k: int = 10,
) -> tuple[
    dict[str, float],
    dict[str, tuple[sqlite3.Connection, sqlite3.Row]],
    dict[str, float],
    dict[str, tuple[sqlite3.Connection, sqlite3.Row]],
]:
    """Scan `fact_embeddings` once per DB for both live and superseded facts, avoiding 2x scans."""
    cfg = ctx.scope.embeddings
    if not is_enabled(cfg):
        return {}, {}, {}, {}
    vec = list(query_vec) if query_vec is not None else embed_text(cfg, query, is_query=True)
    if not vec:
        return {}, {}, {}, {}
    floor = similarity_profile(cfg).recall_floor if min_similarity is None else min_similarity
    model = effective_model(cfg)
    dims = len(vec)
    in_category = " AND f.category = :category" if category is not None else ""
    in_window = f" AND {_IN_WINDOW_SQL}" if window is not None else ""

    live_scores: dict[str, float] = {}
    live_rows: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    dead_scores: dict[str, float] = {}
    dead_rows: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}

    live_cap = max(MAX_SEMANTIC_CANDIDATES * 4, 200)
    dead_cap = max(superseded_top_k * 4, 200)
    np = local.load_numpy()

    for conn in ctx.connections():
        params: dict[str, Any] = {
            "model": model,
            "dims": dims,
            "now": time_param,
            **ctx.params,
        }
        if category is not None:
            params["category"] = category
        if window is not None:
            params.update(
                w_start=window.start,
                w_end=window.end,
                d_start=window.start_date,
                d_end=window.end_date,
            )

        entry = (
            _get_matrix_entry(conn, "fact_embeddings", "fact_id", model, dims, np)
            if np is not None
            else None
        )
        if entry is not None and np is not None:
            if entry.mat is None or not entry.ids:
                continue
            q = np.asarray(vec, dtype=np.float32)
            sims = entry.mat @ q
            hit_indices = np.flatnonzero(sims >= floor)
            if hit_indices.size == 0:
                continue
            hit_ids = list({str(entry.ids[idx]) for idx in hit_indices.tolist()})
            allowed_live: list[str] = []
            allowed_dead: list[str] = []
            for start in range(0, len(hit_ids), 500):
                batch = hit_ids[start : start + 500]
                batch_params: dict[str, Any] = {
                    "now": time_param,
                    **ctx.params,
                }
                if category is not None:
                    batch_params["category"] = category
                if window is not None:
                    batch_params.update(
                        w_start=window.start,
                        w_end=window.end,
                        d_start=window.start_date,
                        d_end=window.end_date,
                    )
                marks_parts: list[str] = []
                for idx, fid in enumerate(batch):
                    key = f"_mid_{idx}"
                    batch_params[key] = fid
                    marks_parts.append(f":{key}")
                rows = conn.execute(
                    f"SELECT f.id, ({live_sql}) AS is_live FROM facts f "
                    f"WHERE f.id IN ({','.join(marks_parts)}) "
                    f"AND (({live_sql}) OR ({superseded_sql})) "
                    f"AND {ctx.visible_sql(conn, alias='f')}{in_category}{in_window}",
                    batch_params,
                ).fetchall()
                for r in rows:
                    if int(r["is_live"]):
                        allowed_live.append(str(r["id"]))
                    else:
                        allowed_dead.append(str(r["id"]))
            matched_live = [
                (str(fid), sim)
                for fid, sim in _pool_from_matrix(entry, sims, allowed_live, floor=floor)[
                    :MAX_SEMANTIC_CANDIDATES
                ]
            ]
            matched_dead = [
                (str(fid), sim)
                for fid, sim in _pool_from_matrix(entry, sims, allowed_dead, floor=floor)[
                    :superseded_top_k
                ]
            ]
            _hydrate_matched(conn, matched_live, live_scores, live_rows)
            _hydrate_matched(conn, matched_dead, dead_scores, dead_rows)
            continue

        where_clause = (
            f"WHERE e.model = :model AND e.dims = :dims AND (({live_sql}) OR ({superseded_sql})) "
            f"AND {ctx.visible_sql(conn, alias='f')}{in_category}{in_window}"
        )
        sql = (
            f"SELECT e.fact_id, e.chunk_idx, e.vec, e.scale, ({live_sql}) AS is_live "
            f"FROM fact_embeddings e JOIN facts f ON f.id = e.fact_id {where_clause}"
        )
        legacy_sql = (
            f"SELECT e.fact_id, 0 AS chunk_idx, e.vec, NULL AS scale, ({live_sql}) AS is_live "
            f"FROM fact_embeddings e JOIN facts f ON f.id = e.fact_id {where_clause}"
        )
        best_live: dict[str, float] = {}
        best_dead: dict[str, float] = {}
        seen_multi_live: set[str] = set()
        seen_multi_dead: set[str] = set()
        live_chunk: list[tuple[str, bytes, float | None]] = []
        dead_chunk: list[tuple[str, bytes, float | None]] = []

        def flush(
            chunk: list[tuple[str, bytes, float | None]],
            best: dict[str, float],
            cap: int,
        ) -> None:
            if not chunk:
                return
            found = score_blobs_any(vec, chunk, dims, min_similarity=floor, top_k=cap)
            chunk.clear()
            for key, sim in found:
                if sim > best.get(key, -2.0):
                    best[key] = sim
            _trim_best(best, cap)

        try:
            cursor = conn.execute(sql, params)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "scale" not in msg and "chunk_idx" not in msg:
                raise
            cursor = conn.execute(legacy_sql, params)

        for row in cursor:
            fid = str(row["fact_id"])
            cidx = int(row["chunk_idx"])
            scale = float(row["scale"]) if row["scale"] is not None else None
            item = (fid, row["vec"], scale)
            if int(row["is_live"]):
                if cidx > 0:
                    seen_multi_live.add(fid)
                live_chunk.append(item)
                if len(live_chunk) >= SCAN_CHUNK_ROWS:
                    flush(live_chunk, best_live, live_cap)
            else:
                if cidx > 0:
                    seen_multi_dead.add(fid)
                dead_chunk.append(item)
                if len(dead_chunk) >= SCAN_CHUNK_ROWS:
                    flush(dead_chunk, best_dead, dead_cap)
        flush(live_chunk, best_live, live_cap)
        flush(dead_chunk, best_dead, dead_cap)
        _apply_chunk_pooling(
            conn,
            vec,
            dims,
            model,
            best_live,
            seen_multi_live,
            table="fact_embeddings",
            id_col="fact_id",
            min_similarity=floor,
        )
        _apply_chunk_pooling(
            conn,
            vec,
            dims,
            model,
            best_dead,
            seen_multi_dead,
            table="fact_embeddings",
            id_col="fact_id",
            min_similarity=floor,
        )
        matched_live = sorted(best_live.items(), key=lambda p: p[1], reverse=True)[
            :MAX_SEMANTIC_CANDIDATES
        ]
        matched_dead = sorted(best_dead.items(), key=lambda p: p[1], reverse=True)[
            :superseded_top_k
        ]
        _hydrate_matched(conn, matched_live, live_scores, live_rows)
        _hydrate_matched(conn, matched_dead, dead_scores, dead_rows)

    return live_scores, live_rows, dead_scores, dead_rows


def semantic_fact_scores(
    ctx: Context,
    query: str,
    *,
    validity_sql: str,
    time_param: str,
    min_similarity: float | None = None,
    query_vec: Sequence[float] | None = None,
    category: str | None = None,
    window: DateWindow | None = None,
) -> tuple[dict[str, float], dict[str, tuple[sqlite3.Connection, sqlite3.Row]]]:
    """Cosine similarity scores for visible facts matching the active embedding model.

    `min_similarity` defaults to the model's calibrated `recall_floor`. `category` and
    `window`, when given, limit the scan before the top-k cut, not after.
    """
    cfg = ctx.scope.embeddings
    if not is_enabled(cfg):
        return {}, {}
    vec = list(query_vec) if query_vec is not None else embed_text(cfg, query, is_query=True)
    if not vec:
        return {}, {}
    floor = similarity_profile(cfg).recall_floor if min_similarity is None else min_similarity
    return _scan_fact_vectors(
        ctx,
        vec,
        validity_sql=validity_sql,
        time_param=time_param,
        floor=floor,
        top_k=MAX_SEMANTIC_CANDIDATES,
        category=category,
        window=window,
    )


def semantic_prf_scores(
    ctx: Context,
    query_vec: Sequence[float],
    seed_ids: Sequence[str],
    *,
    validity_sql: str,
    time_param: str,
    category: str | None = None,
    window: DateWindow | None = None,
) -> tuple[dict[str, float], dict[str, tuple[sqlite3.Connection, sqlite3.Row]]]:
    """Pseudo-relevance feedback over top semantic anchors (blended unit vector)."""
    cfg = ctx.scope.embeddings
    anchors = list(seed_ids[:2])
    if not is_enabled(cfg) or not query_vec or not anchors:
        return {}, {}
    model = effective_model(cfg)
    dims = len(query_vec)
    anchor_vecs: dict[str, list[float]] = {}
    marks = ",".join("?" for _ in anchors)
    for conn in ctx.connections():
        try:
            cursor = conn.execute(
                "SELECT fact_id, vec, scale FROM fact_embeddings "
                f"WHERE model = ? AND dims = ? AND chunk_idx = 0 AND fact_id IN ({marks})",
                (model, dims, *anchors),
            )
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "scale" not in msg and "chunk_idx" not in msg:
                raise
            cursor = conn.execute(
                "SELECT fact_id, vec, NULL AS scale FROM fact_embeddings "
                f"WHERE model = ? AND dims = ? AND fact_id IN ({marks})",
                (model, dims, *anchors),
            )
        for row in cursor:
            scale = float(row["scale"]) if row["scale"] is not None else None
            unpacked = unpack_vector_any(bytes(row["vec"]), dims, scale)
            if len(unpacked) == dims:
                anchor_vecs[str(row["fact_id"])] = unpacked
    ordered_vecs = [anchor_vecs[fid] for fid in anchors if fid in anchor_vecs]
    if not ordered_vecs:
        return {}, {}

    weights = (0.72, 0.18, 0.10)
    blended = [weights[0] * x for x in query_vec]
    for w, avec in zip(weights[1:], ordered_vecs, strict=False):
        blended = [acc + w * y for acc, y in zip(blended, avec, strict=True)]
    norm = math.sqrt(sum(v * v for v in blended))
    if not math.isfinite(norm) or norm <= 1e-12:
        return {}, {}
    prf_vec = [v / norm for v in blended]
    floor = similarity_profile(cfg).recall_floor
    return _scan_fact_vectors(
        ctx,
        prf_vec,
        validity_sql=validity_sql,
        time_param=time_param,
        floor=floor,
        top_k=15,
        category=category,
        window=window,
    )


def fact_similarities(
    ctx: Context,
    facts: Iterable[tuple[sqlite3.Connection, str]],
    query_vec: Sequence[float],
) -> dict[str, float]:
    """Cosine between `query_vec` and the stored vector(s) of each named fact.

    `facts` are `(connection, fact id)` pairs. A fact without a vector of the active model
    is left out. Multi-chunk facts are aggregated via `pool_chunk_scores`.
    """
    cfg = ctx.scope.embeddings
    if not is_enabled(cfg) or not query_vec:
        return {}
    model = effective_model(cfg)
    dims = len(query_vec)
    grouped: dict[int, tuple[sqlite3.Connection, list[str]]] = {}
    for conn, fact_id in facts:
        grouped.setdefault(id(conn), (conn, []))[1].append(fact_id)
    scores: dict[str, float] = {}
    np = local.load_numpy()
    for conn, ids in grouped.values():
        remaining_ids = ids
        if np is not None:
            entry = _get_matrix_entry(
                conn,
                "fact_embeddings",
                "fact_id",
                model,
                dims,
                np,
                build_if_missing=False,
            )
            if entry is not None:
                if entry.mat is None or not entry.ids:
                    continue
                q = np.asarray(query_vec, dtype=np.float32)
                for fid in ids:
                    row_idxs = entry.id_to_rows.get(fid)
                    if not row_idxs:
                        continue
                    chunk_sims = [float(np.dot(entry.mat[r], q)) for r in row_idxs]
                    scores[fid] = pool_chunk_scores(chunk_sims)
                continue
        for start in range(0, len(remaining_ids), 500):
            chunk = remaining_ids[start : start + 500]
            marks = ",".join("?" for _ in chunk)
            try:
                rows = conn.execute(
                    "SELECT fact_id, vec, scale FROM fact_embeddings "
                    f"WHERE model = ? AND dims = ? AND fact_id IN ({marks})",
                    (model, dims, *chunk),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                if "scale" not in str(exc).lower():
                    raise
                rows = conn.execute(
                    "SELECT fact_id, vec, NULL AS scale FROM fact_embeddings "
                    f"WHERE model = ? AND dims = ? AND fact_id IN ({marks})",
                    (model, dims, *chunk),
                ).fetchall()
            items = [
                (
                    str(r["fact_id"]),
                    bytes(r["vec"]),
                    float(r["scale"]) if r["scale"] is not None else None,
                )
                for r in rows
            ]
            chunk_scores: dict[str, list[float]] = {}
            for fid, sim in score_blobs_any(
                query_vec, items, dims, min_similarity=-2.0, top_k=len(items)
            ):
                chunk_scores.setdefault(fid, []).append(sim)
            for fid, sims in chunk_scores.items():
                scores[fid] = pool_chunk_scores(sims)
    return scores


def semantic_note_scores(
    ctx: Context,
    query: str,
    *,
    min_similarity: float | None = None,
    query_vec: Sequence[float] | None = None,
) -> tuple[dict[int, float], dict[int, sqlite3.Row]]:
    """Cosine similarity scores for ingested document notes matching the active model."""
    cfg = ctx.scope.embeddings
    if not is_enabled(cfg):
        return {}, {}
    vec = list(query_vec) if query_vec is not None else embed_text(cfg, query, is_query=True)
    if not vec:
        return {}, {}
    floor = similarity_profile(cfg).recall_floor if min_similarity is None else min_similarity
    model = effective_model(cfg)
    dims = len(vec)
    np = local.load_numpy()
    entry = (
        _get_matrix_entry(ctx.business, "note_embeddings", "note_id", model, dims, np)
        if np is not None
        else None
    )
    if entry is not None and np is not None:
        if entry.mat is None or not entry.ids:
            return {}, {}
        q = np.asarray(vec, dtype=np.float32)
        sims = entry.mat @ q
        hit_indices = np.flatnonzero(sims >= floor)
        if hit_indices.size == 0:
            return {}, {}
        hit_ids = list({int(entry.ids[idx]) for idx in hit_indices.tolist()})
        matched = [
            (int(nid), sim)
            for nid, sim in _pool_from_matrix(entry, sims, hit_ids, floor=floor)[
                :MAX_SEMANTIC_CANDIDATES
            ]
        ]
    else:
        sql = (
            "SELECT note_id, chunk_idx, vec, scale FROM note_embeddings "
            "WHERE model = :model AND dims = :dims"
        )
        legacy_sql = (
            "SELECT note_id, 0 AS chunk_idx, vec, NULL AS scale FROM note_embeddings "
            "WHERE model = :model AND dims = :dims"
        )
        try:
            cursor = ctx.business.execute(sql, {"model": model, "dims": dims})
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "scale" not in msg and "chunk_idx" not in msg:
                raise
            cursor = ctx.business.execute(legacy_sql, {"model": model, "dims": dims})
        matched = _scan_top_pooled(
            ctx.business,
            vec,
            (
                (
                    int(r["note_id"]),
                    int(r["chunk_idx"]),
                    bytes(r["vec"]),
                    float(r["scale"]) if r["scale"] is not None else None,
                )
                for r in cursor
            ),
            dims,
            model,
            table="note_embeddings",
            id_col="note_id",
            min_similarity=floor,
            top_k=MAX_SEMANTIC_CANDIDATES,
        )
    if not matched:
        return {}, {}
    matched_ids = [nid for nid, _ in matched]
    marks = ",".join("?" for _ in matched_ids)
    hydrated = {
        int(r["id"]): r
        for r in ctx.business.execute(f"SELECT * FROM notes WHERE id IN ({marks})", matched_ids)
    }
    scores: dict[int, float] = {}
    rows_out: dict[int, sqlite3.Row] = {}
    for nid, sim in matched:
        row = hydrated.get(nid)
        if row is not None:
            scores[nid] = sim
            rows_out[nid] = row
    return scores, rows_out


def reindex(ctx: Context, *, force: bool = False) -> ReindexReport:
    """Compute embeddings in batches for all valid visible facts and notes, pruning orphans."""
    cfg = ctx.scope.embeddings
    model = effective_model(cfg)
    if not is_enabled(cfg) or not model:
        return ReindexReport("", 0, 0, 0, 0, 0)

    _set_last_error("")
    now = timeutil.iso(timeutil.now())
    facts_indexed = facts_skipped = notes_indexed = notes_skipped = errors = 0
    error_reason = ""
    valid_clause = (
        "(valid_from <= :now AND (valid_to IS NULL OR valid_to > :now) AND superseded_by IS NULL)"
    )

    for conn in ctx.connections():
        with transaction(conn):
            conn.execute("DELETE FROM fact_embeddings WHERE fact_id NOT IN (SELECT id FROM facts)")
        existing_models: dict[str, set[str]] = {}
        for r in conn.execute("SELECT DISTINCT fact_id, model FROM fact_embeddings"):
            existing_models.setdefault(str(r["fact_id"]), set()).add(str(r["model"]))
        rows = conn.execute(
            f"SELECT id, text FROM facts WHERE {valid_clause} AND {ctx.visible_sql(conn)}",
            {"now": now, **ctx.params},
        ).fetchall()
        pending: list[tuple[str, str]] = []
        for row in rows:
            fid = str(row["id"])
            if not force and model in existing_models.get(fid, ()):
                facts_skipped += 1
            else:
                pending.append((fid, str(row["text"])))
        for start in range(0, len(pending), REINDEX_BATCH_SIZE):
            batch = pending[start : start + REINDEX_BATCH_SIZE]
            with DELETE_FENCE.guard_run() as fence_token:
                chunked: list[tuple[str, str, list[str]]] = [
                    (fid, text, split_embed_chunks(text)) for fid, text in batch
                ]
                flat_texts = [piece for _, _, pieces in chunked for piece in pieces]
                # The model runs before the write lock is taken, never inside it.
                flat_vecs = embed_batch(cfg, flat_texts, is_query=False)
                ts = timeutil.iso(timeutil.now())
                offset = 0
                db_key = conn_fence_key(conn)
                with transaction(conn):
                    for fid, text, pieces in chunked:
                        item_vecs = flat_vecs[offset : offset + len(pieces)]
                        offset += len(pieces)
                        packed = _pack_chunk_vectors(item_vecs)
                        if not packed:
                            errors += 1
                            if not error_reason:
                                error_reason = last_embed_error()
                            continue
                        if DELETE_FENCE.is_blocked(fence_token, db_key, fid):
                            facts_skipped += 1
                            continue
                        chash = content_hash_text(text)
                        stored_any = False
                        for chunk_idx, dims, scale, blob in packed:
                            res = conn.execute(
                                _FACT_UPSERT,
                                (fid, chunk_idx, model, dims, scale, blob, chash, ts, fid),
                            )
                            if res.rowcount > 0:
                                stored_any = True
                        if stored_any:
                            conn.execute(
                                "DELETE FROM fact_embeddings "
                                "WHERE fact_id = ? AND (model != ? OR chunk_idx >= ?)",
                                (fid, model, len(packed)),
                            )
                            facts_indexed += 1
                        else:  # forgotten while the model ran
                            facts_skipped += 1

    with transaction(ctx.business):
        ctx.business.execute(
            "DELETE FROM note_embeddings WHERE note_id NOT IN (SELECT id FROM notes)"
        )
    existing_note_models: dict[int, set[str]] = {}
    for r in ctx.business.execute("SELECT DISTINCT note_id, model FROM note_embeddings"):
        existing_note_models.setdefault(int(r["note_id"]), set()).add(str(r["model"]))
    pending_notes: list[tuple[int, str]] = []
    for row in ctx.business.execute("SELECT id, heading, text FROM notes").fetchall():
        nid = int(row["id"])
        if not force and model in existing_note_models.get(nid, ()):
            notes_skipped += 1
        else:
            pending_notes.append((nid, f"{row['heading']}\n{row['text']}".strip()))
    for start in range(0, len(pending_notes), REINDEX_BATCH_SIZE):
        batch_notes = pending_notes[start : start + REINDEX_BATCH_SIZE]
        with DELETE_FENCE.guard_run() as fence_token:
            chunked_notes: list[tuple[int, str, list[str]]] = [
                (nid, text, split_embed_chunks(text)) for nid, text in batch_notes
            ]
            flat_note_texts = [piece for _, _, pieces in chunked_notes for piece in pieces]
            flat_note_vecs = embed_batch(cfg, flat_note_texts, is_query=False)
            ts = timeutil.iso(timeutil.now())
            offset = 0
            note_db_key = conn_fence_key(ctx.business)
            with transaction(ctx.business):
                for nid, text, pieces in chunked_notes:
                    item_vecs = flat_note_vecs[offset : offset + len(pieces)]
                    offset += len(pieces)
                    packed = _pack_chunk_vectors(item_vecs)
                    if not packed:
                        errors += 1
                        if not error_reason:
                            error_reason = last_embed_error()
                        continue
                    if DELETE_FENCE.is_blocked(fence_token, note_db_key, f"note:{nid}"):
                        notes_skipped += 1
                        continue
                    chash = content_hash_text(text)
                    stored_any = False
                    for chunk_idx, dims, scale, blob in packed:
                        res = ctx.business.execute(
                            _NOTE_UPSERT,
                            (nid, chunk_idx, model, dims, scale, blob, chash, ts, nid),
                        )
                        if res.rowcount > 0:
                            stored_any = True
                    if stored_any:
                        ctx.business.execute(
                            "DELETE FROM note_embeddings "
                            "WHERE note_id = ? AND (model != ? OR chunk_idx >= ?)",
                            (nid, model, len(packed)),
                        )
                        notes_indexed += 1
                    else:  # replaced by a new ingest while the model ran
                        notes_skipped += 1

    return ReindexReport(
        model=model,
        facts_indexed=facts_indexed,
        facts_skipped=facts_skipped,
        notes_indexed=notes_indexed,
        notes_skipped=notes_skipped,
        errors=errors,
        last_error=(error_reason or last_embed_error()) if errors else "",
    )
