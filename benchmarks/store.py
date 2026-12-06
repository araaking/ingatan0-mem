"""Put one haystack into a throwaway Ingatan data folder.

Every fact is saved the way an agent with no curation would save it: the raw words, no
keywords, no entities. That measures the floor of what Ingatan finds.
"""

from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from ingatan import facts
from ingatan.errors import IngatanError, ValidationError
from ingatan.scope import Context, EmbeddingConfig, Scope, load_embeddings, open_context
from ingatan.search import local

from .datasets import Haystack, Session

__all__ = [
    "BUSINESS",
    "MAX_CHUNK",
    "UNITS",
    "Stored",
    "chunk_text",
    "fact_texts",
    "local_embeddings",
    "open_haystack",
    "remove_folder",
    "store_haystack",
]

BUSINESS = "bench"
AGENT = "bench"
UNITS = ("turn", "session")
MAX_CHUNK = 7_500  # Ingatan refuses a fact over 8,000 characters


@dataclass(frozen=True)
class Stored:
    facts: int  # facts saved
    skipped: int  # pieces Ingatan refused (for example, nothing left after cleaning)


def chunk_text(text: str, limit: int = MAX_CHUNK) -> list[str]:
    """Cut `text` into pieces of at most `limit` characters; `"".join(pieces) == text`.

    A cut falls after the last newline in reach, else after the last whitespace, else (a
    single unbroken run longer than `limit`) at `limit`. Nothing is dropped or repeated.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    pieces: list[str] = []
    position = 0
    while len(text) - position > limit:
        window = text[position : position + limit]
        cut = window.rfind("\n") + 1
        if cut == 0:
            cut = max((i + 1 for i, ch in enumerate(window) if ch.isspace()), default=0)
        if cut == 0:
            cut = limit
        pieces.append(window[:cut])
        position += cut
    if position < len(text) or not pieces:
        pieces.append(text[position:])
    return pieces


def _line(speaker: str, text: str) -> str:
    return f"{speaker}: {text}" if speaker else text


def fact_texts(session: Session, unit: str) -> list[str]:
    """The fact texts one session is stored as, blank ones left out."""
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}; use one of: {', '.join(UNITS)}")
    lines = [_line(t.speaker, t.text) for t in session.turns if t.text.strip()]
    if unit == "turn":
        pieces = [chunk for line in lines for chunk in chunk_text(line)]
    else:
        pieces = chunk_text("\n".join(lines))
    return [piece for piece in pieces if piece.strip()]


def local_embeddings(model_name: str = "", model_dir: Path | None = None) -> EmbeddingConfig:
    """The local model as an explicit config, or `IngatanError` saying what is missing."""
    base = load_embeddings()
    model = local.resolve(model_name or (base.model if base.provider == "local" else ""))
    folder = (model_dir or Path(base.model_dir or local.default_model_dir())).resolve()
    absent = local.missing_packages()
    if absent:
        raise IngatanError(f"--embeddings local needs {', '.join(absent)}: {local.INSTALL_HINT}")
    if local.missing_files(model, folder):
        raise IngatanError(
            f"--embeddings local: {model.name} is not in {folder}. "
            "Run `ingatan embeddings pull` or pass --model-dir."
        )
    return EmbeddingConfig(
        provider="local", model=model.name, model_dir=str(folder), idle_unload_seconds=0
    )


def open_haystack(home: Path, embeddings: EmbeddingConfig | None = None) -> Context:
    """A context on its own data folder. `home` is always passed explicitly."""
    scope = Scope(
        business=BUSINESS,
        agent=AGENT,
        home=home,
        embeddings=embeddings if embeddings is not None else EmbeddingConfig(),
    )
    return open_context(scope)


def store_haystack(ctx: Context, haystack: Haystack, unit: str) -> Stored:
    """Save every session of the haystack as facts of `unit`."""
    saved = skipped = 0
    for session in haystack.sessions:
        source: dict[str, str] = {"session": session.id}
        if session.date is not None:
            source["date"] = session.date
        for text in fact_texts(session, unit):
            try:
                facts.remember(
                    ctx,
                    text,
                    tier="agent",
                    kind="stable",
                    check_conflicts=False,
                    dedup=False,
                    source=source,
                    valid_from=session.date,
                )
            except ValidationError:
                skipped += 1
            else:
                saved += 1
    return Stored(saved, skipped)


def remove_folder(path: Path) -> None:
    """Delete a work folder; a file that is still locked is not an error."""
    with contextlib.suppress(OSError):
        shutil.rmtree(path)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
