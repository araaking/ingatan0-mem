"""Read-only Studio web UI (G13, from OpenViking).

Stdlib-only (`http.server`) page listing visible facts for one context.
No editing, no writes, no daemon: it serves only while the command runs.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer

from ingatan.scope import Context

__all__ = ["serve_studio", "studio_html"]


def studio_html(ctx: Context) -> str:
    # List via brief tiers is complex; render valid facts with a broad query.
    # Empty query returns nothing, so use `history` on each tier instead:
    # simplest reliable listing is the brief itself.
    from ingatan import brief

    text = brief.build(ctx, offer_episodes=False)
    lines = "\n".join(f"<li>{ln}</li>" for ln in text.splitlines() if ln.startswith("- ["))
    return (
        "<html><head><title>Ingatan Studio</title></head><body>"
        f"<h1>Ingatan: {ctx.scope.business} / {ctx.scope.agent}</h1><ul>{lines}</ul>"
        "</body></html>"
    )


def serve_studio(ctx: Context, *, port: int = 8766, host: str = "127.0.0.1") -> None:
    """Serve the Studio page until interrupted (Ctrl-C)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/":
                self.send_response(404)
                self.end_headers()
                return
            page = studio_html(ctx).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format: str, *args: object) -> None:
            pass

    HTTPServer((host, port), Handler).serve_forever()
