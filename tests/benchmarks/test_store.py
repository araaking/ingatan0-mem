from __future__ import annotations

import random

import pytest
from benchmarks.datasets import Session, Turn
from benchmarks.store import MAX_CHUNK, chunk_text, fact_texts


@pytest.mark.parametrize("limit", [1, 2, 5, 10, 37])
def test_chunks_lose_and_repeat_nothing(limit: int) -> None:
    rng = random.Random(limit)
    alphabet = ["a", "b", "word", " ", " ", "\n", "x" * 15, "\t"]
    for _ in range(40):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        pieces = chunk_text(text, limit)
        assert "".join(pieces) == text
        assert all(len(p) <= limit for p in pieces)


def test_chunks_cut_on_line_then_whitespace_boundaries() -> None:
    assert chunk_text("aaa\nbbb ccc", 8) == ["aaa\n", "bbb ccc"]
    assert chunk_text("aaaa bbbb cccc", 9) == ["aaaa ", "bbbb cccc"]
    assert chunk_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]
    assert chunk_text("short", 100) == ["short"]
    assert chunk_text("", 100) == [""]


def test_chunk_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="limit"):
        chunk_text("x", 0)


def _session(*lines: tuple[str, str]) -> Session:
    return Session(
        "s1",
        None,
        tuple(Turn("s1", f"s1:{i}", who, text) for i, (who, text) in enumerate(lines)),
    )


def test_units() -> None:
    session = _session(("Budi", "hello"), ("Sari", "  "), ("Budi", "bye"))
    assert fact_texts(session, "turn") == ["Budi: hello", "Budi: bye"]
    assert fact_texts(session, "session") == ["Budi: hello\nBudi: bye"]
    with pytest.raises(ValueError, match="unit"):
        fact_texts(session, "paragraph")


def test_long_text_is_split_not_truncated() -> None:
    line = "word " * 3000  # 15,000 characters
    session = _session(("Budi", line), ("Sari", "tail"))
    turn_pieces = fact_texts(session, "turn")
    assert all(len(p) <= MAX_CHUNK for p in turn_pieces)
    assert len(turn_pieces) >= 3
    assert "".join(turn_pieces[:-1]) == f"Budi: {line}"
    assert turn_pieces[-1] == "Sari: tail"

    session_pieces = fact_texts(session, "session")
    assert all(len(p) <= MAX_CHUNK for p in session_pieces)
    assert "".join(session_pieces) == f"Budi: {line}\nSari: tail"
