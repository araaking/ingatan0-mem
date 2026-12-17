"""Read-only Studio web UI (G13, from OpenViking).

Stdlib-only (`http.server`) page listing visible facts for one context.
No editing, no writes, no daemon: it serves only while the command runs.
"""

from __future__ import annotations

import html
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ingatan.errors import ConfigError
from ingatan.scope import Context, is_loopback_host

__all__ = ["serve_studio", "studio_html"]

_STUDIO_SOCKET_TIMEOUT_SECONDS = 10.0
_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    (
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'",
    ),
    ("Cache-Control", "no-store"),
    ("Referrer-Policy", "no-referrer"),
)


def studio_html(ctx: Context) -> str:
    # List via brief tiers is complex; render valid facts with a broad query.
    # Empty query returns nothing, so use `history` on each tier instead:
    # simplest reliable listing is the brief itself.
    from ingatan import brief

    text = brief.build(ctx, offer_episodes=False)
    parts: list[str] = []
    in_list = False
    for raw_line in text.splitlines():
        if raw_line.startswith("## "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h2>{html.escape(raw_line[3:].strip(), quote=True)}</h2>")
        elif raw_line.startswith("- ["):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{html.escape(raw_line, quote=True)}</li>")
        elif raw_line.startswith("- "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<p>{html.escape(raw_line[2:], quote=True)}</p>")
    if in_list:
        parts.append("</ul>")
    body = "\n".join(parts)
    business = html.escape(ctx.scope.business, quote=True)
    agent = html.escape(ctx.scope.agent, quote=True)
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Ingatan Studio</title></head><body>"
        f"<h1>Ingatan: {business} / {agent}</h1>{body}"
        "</body></html>"
    )


class _StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_studio(
    ctx: Context,
    *,
    port: int = 8766,
    host: str = "127.0.0.1",
    allow_non_loopback: bool = False,
) -> None:
    """Serve the Studio page until interrupted (Ctrl-C)."""
    if not is_loopback_host(host):
        if not allow_non_loopback:
            raise ConfigError(
                f"Studio is unauthenticated and refuses to bind to non-loopback host {host!r} "
                "by default. Pass allow_non_loopback=True to expose it explicitly."
            )
        print(
            f"ingatan: warning: Studio is serving unauthenticated memory on {host}:{port}.",
            file=sys.stderr,
        )

    class Handler(BaseHTTPRequestHandler):
        timeout = _STUDIO_SOCKET_TIMEOUT_SECONDS

        def _send_security_headers(self) -> None:
            for name, value in _SECURITY_HEADERS:
                self.send_header(name, value)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/":
                self.send_response(404)
                self._send_security_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            page = studio_html(ctx).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = _StudioServer((host, port), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
