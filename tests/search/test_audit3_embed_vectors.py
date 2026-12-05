"""A malformed vector from a remote provider is "no vector", never an exception."""

from __future__ import annotations

import http.server
import threading
from typing import Any

import pytest

from ingatan.scope import EmbeddingConfig
from ingatan.search import embed


@pytest.mark.parametrize(
    "bad", [[None], [[1.0]], [10**400], ["x"], [float("nan")], [0.0, 0.0], [object()]]
)
def test_normalize_gives_nothing_for_a_malformed_vector(bad: list[Any]) -> None:
    assert embed._normalize(bad) == []  # pyright: ignore[reportPrivateUsage]


def test_normalize_still_normalizes_a_good_vector() -> None:
    assert embed._normalize([3.0, 4.0]) == pytest.approx([0.6, 0.8])  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "body",
    [
        '{"embeddings":[[null]]}',
        '{"embeddings":[[[1]]]}',
        '{"embedding":[1' + "0" * 400 + "]}",
    ],
)
def test_a_malformed_remote_reply_falls_back(body: str) -> None:
    payload = body.encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        cfg = EmbeddingConfig(provider="ollama", model="m", api_base=base, timeout=5.0)
        assert not embed.embed_text(cfg, "teks uji", is_query=False)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
