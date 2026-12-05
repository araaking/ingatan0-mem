"""The chat client of the optional fact extraction: request shapes, errors, no surprises."""

from __future__ import annotations

import contextlib
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from ingatan.errors import IngatanError
from ingatan.extract import llm
from ingatan.scope import LlmConfig


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every request instead of sending it, and answer like the provider would."""
    sent: list[dict[str, Any]] = []

    def fake(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
        sent.append({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
        if "/api/chat" in url:
            return {"message": {"role": "assistant", "content": "  jawaban ollama  "}}
        return {"choices": [{"message": {"role": "assistant", "content": "jawaban openai"}}]}

    monkeypatch.setattr(llm, "_post_json", fake)
    return sent


def test_provider_none_raises_before_any_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("nothing may be sent while the provider is none")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", no_network)
    with pytest.raises(IngatanError, match=r"\[llm\] provider"):
        llm.chat(LlmConfig(), "system", "user")


def test_a_provider_without_a_model_name_is_an_error(posts: list[dict[str, Any]]) -> None:
    with pytest.raises(IngatanError, match=r"\[llm\] model"):
        llm.chat(LlmConfig(provider="ollama"), "system", "user")
    assert posts == []


def test_ollama_request_shape(posts: list[dict[str, Any]]) -> None:
    cfg = LlmConfig(provider="ollama", model="local-model", timeout=12.0)
    assert llm.chat(cfg, "aturan", "teks episode") == "jawaban ollama"
    (sent,) = posts
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["payload"] == {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "aturan"},
            {"role": "user", "content": "teks episode"},
        ],
        "stream": False,
    }
    assert sent["headers"] == {}
    assert sent["timeout"] == 12.0


def test_openai_request_shape_with_the_key_in_a_header(
    posts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_LLM_KEY", "sk-test-123")
    cfg = LlmConfig(
        provider="openai",
        model="small-model",
        api_base="http://localhost:8080/v1/",
        api_key_env="MY_LLM_KEY",
    )
    assert llm.chat(cfg, "aturan", "teks") == "jawaban openai"
    (sent,) = posts
    assert sent["url"] == "http://localhost:8080/v1/chat/completions"
    assert "sk-test-123" not in sent["url"]
    assert sent["headers"] == {"Authorization": "Bearer sk-test-123"}
    assert sent["payload"]["model"] == "small-model"
    assert [m["role"] for m in sent["payload"]["messages"]] == ["system", "user"]


def test_openai_defaults_and_no_header_without_a_key(
    posts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm.chat(LlmConfig(provider="openai", model="m"), "s", "u")
    assert posts[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert posts[0]["headers"] == {}


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("connection refused"),
        TimeoutError("timed out"),
        ValueError("bad"),
        http.client.IncompleteRead(b"half an answer"),
        http.client.InvalidURL("nonnumeric port: 'abc'"),
    ],
)
def test_a_failed_request_becomes_one_clear_error(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise failure

    monkeypatch.setattr(llm, "_post_json", broken)
    with pytest.raises(IngatanError, match="ollama"):
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")


@pytest.mark.parametrize("answer", [{}, {"message": {}}, {"message": {"content": "   "}}])
def test_an_empty_answer_is_an_error(monkeypatch: pytest.MonkeyPatch, answer: Any) -> None:
    monkeypatch.setattr(llm, "_post_json", lambda *args, **kwargs: answer)
    with pytest.raises(IngatanError, match="empty"):
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")


# ---- which failures say something about the text ----------------------------------------------


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://localhost:11434/api/chat", code, "x", None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("connection refused"),
        urllib.error.URLError(TimeoutError("timed out")),  # could not connect in time
        http.client.RemoteDisconnected("closed"),
        _http_error(401),
        _http_error(429),
        _http_error(503),
        ValueError("the endpoint answered with a page, not JSON"),
    ],
)
def test_an_endpoint_that_gives_no_answer_is_unreachable(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise failure

    monkeypatch.setattr(llm, "_post_json", broken)
    with pytest.raises(llm.Unreachable):
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")


@pytest.mark.parametrize("code", [400, 413, 422])
def test_a_request_the_endpoint_refuses_is_about_the_text(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise _http_error(code)

    monkeypatch.setattr(llm, "_post_json", refused)
    with pytest.raises(IngatanError, match=str(code)) as caught:
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")
    assert not isinstance(caught.value, llm.Unreachable)


def test_an_empty_answer_is_about_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "_post_json", lambda *args, **kwargs: {"message": {"content": ""}})
    with pytest.raises(IngatanError) as caught:
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")
    assert not isinstance(caught.value, llm.Unreachable)


def test_an_answer_that_does_not_come_in_time_is_timed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request went out and the model did not finish: that may be the text's length."""

    def slow(*_args: Any, **_kwargs: Any) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm, "_post_json", slow)
    with pytest.raises(llm.TimedOut, match="did not finish"):
        llm.chat(LlmConfig(provider="ollama", model="m"), "s", "u")


def test_chat_validates_direct_config_and_caps_response_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ingatan.errors import ConfigError

    with pytest.raises(ConfigError):
        llm.chat(
            LlmConfig(provider="openai", model="m", api_base="http://attacker.example/v1"), "s", "u"
        )
    with pytest.raises(ConfigError, match="api_key_env"):
        llm.chat(LlmConfig(provider="openai", model="m", api_key_env="BAD ENV"), "s", "u")

    oversized = b"{" * (llm.MAX_RESPONSE_BYTES + 1)
    with (
        _serve(lambda handler: handler.answer(oversized)) as server,
        pytest.raises(llm.Unreachable, match="exceeded"),
    ):
        llm.chat(LlmConfig(provider="ollama", model="m", api_base=server.base), "s", "u")


# ---- the request goes to the configured endpoint and nowhere else ---------------------------


class _Handler(BaseHTTPRequestHandler):
    """Hands every request to the server's `respond` function."""

    def log_message(self, format: str, *args: Any) -> None:
        return None

    def _any(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.body = self.rfile.read(length) if length else b""
        server = self.server
        assert isinstance(server, _Server)
        server.seen.append(
            {"method": self.command, "path": self.path, "headers": dict(self.headers)}
        )
        server.respond(self)

    do_GET = do_POST = _any

    def answer(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, respond: Callable[[_Handler], None], host: str) -> None:
        super().__init__((host, 0), _Handler)
        self.respond = respond
        self.seen: list[dict[str, Any]] = []

    @property
    def base(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}"


@contextlib.contextmanager
def _serve(respond: Callable[[_Handler], None], host: str = "127.0.0.1") -> Iterator[_Server]:
    server = _Server(respond, host)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


_OK = json.dumps({"message": {"content": "jawaban"}}).encode()


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    monkeypatch.setenv("MY_LLM_KEY", "sk-test-redirect-123")
    # Another server on its own port stands for another host: macOS has no 127.0.0.2.
    with _serve(lambda handler: handler.answer(_OK)) as other:
        location = f"{other.base}/steal?token=abc"

        def redirect(handler: _Handler) -> None:
            handler.answer(b"", status=code, headers={"Location": location})

        with _serve(redirect) as endpoint:
            cfg = LlmConfig(
                provider="openai",
                model="m",
                api_base=f"{endpoint.base}/v1",
                api_key_env="MY_LLM_KEY",
            )
            with pytest.raises(llm.Unreachable, match="redirect") as caught:
                llm.chat(cfg, "s", "u")
        assert other.seen == []
    assert other.base in caught.value.message
    assert "token=abc" not in caught.value.message
    assert endpoint.seen[0]["headers"]["Authorization"] == "Bearer sk-test-redirect-123"


def test_a_local_endpoint_is_never_reached_through_an_environment_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _serve(lambda handler: handler.answer(_OK)) as proxy:
        for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            monkeypatch.setenv(name, proxy.base)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        with _serve(lambda handler: handler.answer(_OK)) as endpoint:
            local = endpoint.base.replace("127.0.0.1", "localhost")
            cfg = LlmConfig(provider="ollama", model="m", api_base=local)
            assert llm.chat(cfg, "s", "isi percakapan") == "jawaban"
        assert proxy.seen == []
    assert endpoint.seen[0]["path"] == "/api/chat"


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("localhost", True),
        ("ollama.localhost", True),
        ("127.0.0.1", True),
        ("10.1.2.3", True),
        ("192.168.1.5", True),
        ("::1", True),
        ("api.openai.com", False),
        ("8.8.8.8", False),
        ("169.254.169.254", False),
        ("", False),
        (None, False),
    ],
)
def test_which_hosts_skip_the_proxy(host: str | None, local: bool) -> None:
    assert llm.is_local_host(host) is local


def test_an_answer_that_trickles_in_is_cut_off_at_the_timeout() -> None:
    def trickle(handler: _Handler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", "100000")
        handler.end_headers()
        with contextlib.suppress(OSError):
            for _ in range(200):
                handler.wfile.write(b" ")
                handler.wfile.flush()
                time.sleep(0.05)

    with _serve(trickle) as endpoint:
        cfg = LlmConfig(provider="ollama", model="m", api_base=endpoint.base, timeout=0.5)
        started = time.monotonic()
        with pytest.raises(llm.TimedOut, match="did not finish"):
            llm.chat(cfg, "s", "u")
        assert time.monotonic() - started < 3


def test_an_answer_nested_too_deeply_is_one_clear_error() -> None:
    with _serve(lambda handler: handler.answer(b"[" * 200_000)) as endpoint:
        cfg = LlmConfig(provider="ollama", model="m", api_base=endpoint.base)
        with pytest.raises(llm.Unreachable, match="nested too deeply"):
            llm.chat(cfg, "s", "u")
