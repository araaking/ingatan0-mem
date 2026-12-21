"""Opt-in cross-encoder reranker interface with strict fail-open semantics.

Design notes adapted from:
- `hindsight/.../reranking.py`: score normalization (preserve calibrated `[0, 1]` scores,
  sigmoid logits otherwise) and NaN hygiene.
- `OpenViking/.../rerank_scoring.py`: strict shape/finiteness validation and fallback to
  retrieval order whenever the reranker fails or skips input.
- `basic-memory/.../search_reader.py`: `rerank_cannot_read_query` guard so an English-only
  reranker never corrupts non-Latin (or Indonesian) queries when `multilingual=False`.

Invariants:
- Default off (`RerankConfig.provider == "none"`).
- Bounded head pool (`MAX_RERANK_POOL = 24`); tail rows stay in their original RRF order.
- Hard fail-open wall-clock timeout (`DEFAULT_TIMEOUT_MS = 150`); never blocks shutdown or
  spawns unbounded threads when a backend stalls.
- Zero DB writes and zero model downloads.
- Zero import-time imports of `numpy`, `onnxruntime`, or `sentencepiece`.
"""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from ingatan.search import local

__all__ = [
    "DEFAULT_MAX_DOC_CHARS",
    "DEFAULT_RERANK_POOL",
    "DEFAULT_TIMEOUT_MS",
    "MAX_RERANK_POOL",
    "CallableReranker",
    "LocalOnnxReranker",
    "RerankConfig",
    "RerankResult",
    "rerank_candidates",
    "rerank_cannot_read_query",
    "unload",
]

DEFAULT_RERANK_POOL = 24
MAX_RERANK_POOL = 24
DEFAULT_TIMEOUT_MS = 150
DEFAULT_MAX_DOC_CHARS = 1200
_MAX_INFLIGHT_RERANKS = 4
_RERANK_SLOTS = threading.BoundedSemaphore(_MAX_INFLIGHT_RERANKS)

_T = TypeVar("_T")

# Inclusive codepoint ranges outside Latin (ported from basic-memory script_ngrams.py).
_NON_LATIN_RANGES: tuple[tuple[int, int], ...] = (
    (0x0370, 0x03FF),  # Greek
    (0x0400, 0x04FF),  # Cyrillic
    (0x0500, 0x052F),  # Cyrillic supplement
    (0x0530, 0x058F),  # Armenian
    (0x0590, 0x05FF),  # Hebrew
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic supplement
    (0x08A0, 0x08FF),  # Arabic extended-A
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali
    (0x0A00, 0x0A7F),  # Gurmukhi
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Oriya
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
    (0x0E00, 0x0EFF),  # Thai and Lao
    (0x0F00, 0x0FFF),  # Tibetan
    (0x1000, 0x109F),  # Myanmar
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x1780, 0x17FF),  # Khmer
    (0x19E0, 0x19FF),  # Khmer symbols
    (0x1F00, 0x1FFF),  # Greek extended
    (0x3005, 0x3007),  # CJK iteration/closing marks
    (0x3040, 0x30FF),  # Hiragana and Katakana
    (0x3100, 0x31BF),  # Bopomofo and Hangul compat Jamo
    (0x31F0, 0x31FF),  # Katakana phonetic extensions
    (0x3400, 0x4DBF),  # CJK unified ideographs extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0x20000, 0x2FFFF),  # Supplementary CJK ideographs
)
_NON_LATIN_RE = re.compile(
    "[{}]".format("".join(f"\\U{lo:08x}-\\U{hi:08x}" for lo, hi in _NON_LATIN_RANGES))
)
_WORD_RE = re.compile(r"[a-z]+")

# Unambiguous Indonesian high-frequency function words and domain markers unlikely to
# appear as English words. Conservative so English queries stay rerankable.
_ID_MARKERS = frozenset(
    {
        "adalah",
        "bagaimana",
        "belum",
        "berapa",
        "besok",
        "bisa",
        "bukan",
        "dengan",
        "dimana",
        "dari",
        "harga",
        "jadwal",
        "jangan",
        "jika",
        "juga",
        "kalau",
        "kapan",
        "karena",
        "kemarin",
        "kenapa",
        "kepada",
        "ketika",
        "lagi",
        "lebih",
        "mengapa",
        "mereka",
        "pada",
        "paling",
        "pengiriman",
        "perlu",
        "saja",
        "saya",
        "sebagai",
        "sedang",
        "sekarang",
        "selalu",
        "semua",
        "seperti",
        "setiap",
        "siapa",
        "sudah",
        "tapi",
        "telah",
        "tersebut",
        "tetapi",
        "tidak",
        "untuk",
        "yang",
    }
)


@dataclass(frozen=True)
class RerankConfig:
    """Configuration for optional cross-encoder reranking (disabled by default)."""

    provider: str = "none"  # "none" | "local" | "callable"
    model: str = ""
    model_dir: str = ""
    top_n: int = DEFAULT_RERANK_POOL
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    multilingual: bool = False
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS
    threads: int = 1


@dataclass(frozen=True)
class RerankResult:
    """Result of one rerank pass, preserving input order whenever bypassed or failed."""

    items: list[Any]
    scores: list[float]
    reranked: bool
    provider: str
    elapsed_ms: float
    reason: str = ""


class CallableReranker(Protocol):
    """Protocol for custom or test cross-encoder rerankers."""

    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]: ...


def rerank_cannot_read_query(
    query: str,
    *,
    multilingual: bool = False,
    candidates: Sequence[str] = (),
) -> bool:
    """Return True when an English-only reranker should skip this query/candidate set.

    When `multilingual=True`, returns False unconditionally. Otherwise guards against
    non-Latin scripts (in the query or candidates) and common Indonesian queries so an
    English-only cross-encoder cannot demote valid bilingual matches.
    """
    if multilingual:
        return False
    if _NON_LATIN_RE.search(query):
        return True
    if any(word in _ID_MARKERS for word in _WORD_RE.findall(query.casefold())):
        return True
    return any(_NON_LATIN_RE.search(doc) for doc in candidates)


def _sigmoid(x: float) -> float:
    if x >= 60.0:
        return 1.0
    if x <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _normalize_scores(raw_scores: Sequence[float]) -> list[float] | None:
    """Validate finiteness and normalize logits to `[0, 1]` (preserving calibrated `[0, 1]`)."""
    cleaned: list[float] = []
    for raw in raw_scores:
        if isinstance(raw, bool):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        cleaned.append(val)
    if not cleaned:
        return []
    if min(cleaned) >= 0.0 and max(cleaned) <= 1.0:
        return cleaned
    return [_sigmoid(val) for val in cleaned]


class LocalOnnxReranker:
    """Lazy-loading local ONNX Runtime cross-encoder reranker (never downloads models)."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        model_file: str = "model.onnx",
        tokenizer_file: str = "sentencepiece.bpe.model",
        max_tokens: int = 512,
        threads: int = 1,
        token_shift: int = 1,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._model_file = model_file
        self._tokenizer_file = tokenizer_file
        self._max_tokens = max(8, max_tokens)
        self._threads = max(1, threads)
        self._token_shift = token_shift
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._inputs: set[str] = set()

    def _ensure_loaded(self) -> tuple[Any, Any, set[str]]:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer, self._inputs
            absent = local.missing_packages()
            if absent:
                raise ImportError(
                    f"LocalOnnxReranker requires {', '.join(absent)} ({local.INSTALL_HINT})"
                )
            weights = self._model_dir / self._model_file
            tok_path = self._model_dir / self._tokenizer_file
            for path in (weights, tok_path):
                if not path.is_file():
                    raise FileNotFoundError(f"Reranker model file missing: {path}")
            import onnxruntime  # type: ignore[import-not-found]
            import sentencepiece  # type: ignore[import-not-found]

            opts = onnxruntime.SessionOptions()
            opts.intra_op_num_threads = self._threads
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.log_severity_level = 3
            session = onnxruntime.InferenceSession(
                str(weights), opts, providers=["CPUExecutionProvider"]
            )
            tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tok_path))
            inputs = {entry.name for entry in session.get_inputs()}
            self._session = session
            self._tokenizer = tokenizer
            self._inputs = inputs
            return session, tokenizer, inputs

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Compute one raw relevance logit/score per `(query, doc)` pair."""
        if not documents:
            return []
        session, tokenizer, inputs = self._ensure_loaded()
        np = local.load_numpy()
        if np is None:
            raise ImportError("numpy is not installed")

        # XLM-R style special tokens: <s>=0, </s>=2, <unk>=3.
        bos, eos, unk = 0, 2, 3
        max_q = max(1, (self._max_tokens - 4) // 3)
        q_pieces = tokenizer.encode(query.strip(), out_type=int)
        q_ids = [p + self._token_shift if p else unk for p in q_pieces[:max_q]]
        scores: list[float] = []
        for doc in documents:
            max_d = max(1, self._max_tokens - 4 - len(q_ids))
            d_pieces = tokenizer.encode(doc.strip(), out_type=int)
            d_ids = [p + self._token_shift if p else unk for p in d_pieces[:max_d]]
            seq = [bos, *q_ids, eos, eos, *d_ids, eos]
            ids = np.asarray([seq], dtype=np.int64)
            type_ids = np.asarray([[0] * (len(q_ids) + 2) + [1] * (len(d_ids) + 2)], dtype=np.int64)
            feed = {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": type_ids,
            }
            output = session.run(None, {k: v for k, v in feed.items() if k in inputs})[0]
            arr = np.asarray(output, dtype=np.float64)
            scores.append(_extract_cross_encoder_score(arr))
        return scores

    def unload(self) -> int:
        with self._lock:
            had = 1 if (self._session is not None or self._tokenizer is not None) else 0
            self._session = None
            self._tokenizer = None
            self._inputs = set()
            return had


def _extract_cross_encoder_score(arr: Any) -> float:
    """Strictly extract one cross-encoder logit, rejecting embedding-shaped outputs."""
    shape = tuple(int(dim) for dim in arr.shape)
    if len(shape) == 1 and shape[0] == 1:
        return float(arr[0])
    if len(shape) == 2 and shape[0] == 1 and shape[1] == 1:
        return float(arr[0, 0])
    if len(shape) == 2 and shape[0] == 1 and shape[1] == 2:
        return float(arr[0, 1])
    raise ValueError(f"Unexpected reranker output shape {shape}; expected (1,), (1, 1), or (1, 2).")


def _safe_model_name(name: str) -> str | None:
    clean = name.strip()
    if not clean:
        return ""
    if ".." in clean or "\\" in clean or "/" in clean or "\x00" in clean:
        return None
    if len(clean) >= 2 and clean[1] == ":":
        return None
    return clean


_local_lock = threading.Lock()
_local_cache: dict[tuple[str, str, int], LocalOnnxReranker] = {}


def _get_local_reranker(cfg: RerankConfig) -> LocalOnnxReranker | None:
    if not cfg.model_dir.strip():
        return None
    safe_model = _safe_model_name(cfg.model)
    if safe_model is None:
        return None
    base = Path(cfg.model_dir).resolve()
    if safe_model:
        candidate = (base / safe_model).resolve()
        if base in candidate.parents and candidate.is_dir():
            target = candidate
        elif base.name == safe_model and base.is_dir():
            target = base
        else:
            return None
    else:
        target = base
    key = (str(target), safe_model, max(1, cfg.threads))
    with _local_lock:
        found = _local_cache.get(key)
        if found is None:
            found = LocalOnnxReranker(target, threads=cfg.threads)
            _local_cache[key] = found
        return found


def unload() -> int:
    """Release any cached local ONNX reranker sessions."""
    with _local_lock:
        count = sum(r.unload() for r in _local_cache.values())
        _local_cache.clear()
        return count


def _run_with_timeout(
    fn: Callable[[], Sequence[float]],
    timeout_ms: int,
) -> tuple[Sequence[float] | None, str]:
    """Execute `fn` on a daemon worker thread with a hard wall-clock fail-open timeout."""
    if timeout_ms <= 0:
        return None, "timeout"
    if not _RERANK_SLOTS.acquire(blocking=False):
        return None, "busy"
    box: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            box.put((True, fn()))
        except Exception as exc:  # fail open on any provider error
            box.put((False, f"error:{type(exc).__name__}"))
        finally:
            _RERANK_SLOTS.release()

    thread = threading.Thread(target=worker, daemon=True, name="ingatan-rerank")
    thread.start()
    try:
        ok, payload = box.get(timeout=timeout_ms / 1000.0)
    except queue.Empty:
        return None, "timeout"
    if not ok:
        return None, str(payload)
    return payload, ""


def rerank_candidates(
    query: str,
    candidates: Sequence[_T],
    *,
    config: RerankConfig | None = None,
    reranker: CallableReranker | Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    text_fn: Callable[[_T], str] = str,
) -> RerankResult:
    """Optionally rerank the top-N `candidates`, failing open to original order on any issue.

    Never writes to any database and never downloads any model.
    """
    cfg = config if config is not None else RerankConfig()
    items = list(candidates)
    provider = cfg.provider.strip().casefold() or "none"
    t0 = time.monotonic()

    def passthrough(reason: str) -> RerankResult:
        return RerankResult(
            items=items,
            scores=[],
            reranked=False,
            provider=provider,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            reason=reason,
        )

    if provider == "none":
        return passthrough("disabled")
    if not query.strip() or not items:
        return passthrough("empty_input")

    pool_size = min(max(1, cfg.top_n), MAX_RERANK_POOL, len(items))
    head = items[:pool_size]
    tail = items[pool_size:]
    max_chars = max(1, cfg.max_doc_chars)
    docs = [text_fn(item)[:max_chars] for item in head]

    if rerank_cannot_read_query(query, multilingual=cfg.multilingual, candidates=docs):
        return passthrough("language_guard")

    scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None
    if reranker is not None:
        scorer = reranker.score if hasattr(reranker, "score") else reranker  # type: ignore[assignment]
    elif provider == "local":
        local_rr = _get_local_reranker(cfg)
        if local_rr is not None:
            scorer = local_rr.score
    elif provider != "callable":
        return passthrough("unknown_provider")

    if scorer is None:
        return passthrough("unavailable")

    raw_scores, err_reason = _run_with_timeout(lambda: scorer(query, docs), cfg.timeout_ms)
    if raw_scores is None:
        return passthrough(err_reason)
    if len(raw_scores) != len(head):
        return passthrough("length_mismatch")
    norm_scores = _normalize_scores(raw_scores)
    if norm_scores is None:
        return passthrough("invalid_score")

    order = sorted(range(len(head)), key=lambda idx: (-norm_scores[idx], idx))
    reranked_head = [head[idx] for idx in order]
    sorted_scores = [norm_scores[idx] for idx in order]
    return RerankResult(
        items=[*reranked_head, *tail],
        scores=sorted_scores,
        reranked=True,
        provider=provider,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
        reason="ok",
    )
