"""Read-only Studio web UI (G13 / P1.6b).

Stdlib-only (`http.server`) page listing visible facts and notes for one context.
Zero JavaScript, strict CSP, loopback-only by default, strictly read-only (`PRAGMA query_only`).
"""

from __future__ import annotations

import contextlib
import html
import ipaddress
import socket
import sqlite3
import sys
import urllib.parse
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ingatan import brief, search, timeutil
from ingatan.db import was_replaced
from ingatan.errors import ConfigError
from ingatan.scope import Context, is_loopback_host

__all__ = ["serve_studio", "studio_html"]

_STUDIO_SOCKET_TIMEOUT_SECONDS = 10.0
_MAX_QUERY_CHARS = 500
_NOTES_LIMIT = 50
_NOTE_EXCERPT_CHARS = 400
_VALID_FILTERS = ("all", "check_first", "conflict", "notes")
_FILTER_LABELS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("check_first", "Check First"),
    ("conflict", "Conflicts"),
    ("notes", "Notes"),
)

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    (
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'",
    ),
    ("Cache-Control", "no-store"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)

_INLINE_CSS = (
    "body{font-family:system-ui,-apple-system,sans-serif;max-width:920px;margin:2rem auto;"
    "padding:0 1rem;color:#1f2937;line-height:1.5;background:#f9fafb;}"
    "h1{font-size:1.35rem;margin:0 0 1rem;}"
    "h2{font-size:1.05rem;margin:1.5rem 0 0.5rem;border-bottom:1px solid #e5e7eb;"
    "padding-bottom:0.25rem;}"
    ".toolbar{display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;margin-bottom:1.25rem;}"
    ".search-form{display:flex;gap:0.5rem;flex:1;min-width:240px;}"
    ".search-form input[type=search]{flex:1;padding:0.45rem 0.65rem;border:1px solid #d1d5db;"
    "border-radius:6px;font-size:0.95rem;background:#fff;}"
    ".search-form button{padding:0.45rem 0.9rem;border:1px solid #2563eb;background:#2563eb;"
    "color:#fff;border-radius:6px;font-size:0.9rem;cursor:pointer;}"
    ".filters{display:flex;gap:0.4rem;flex-wrap:wrap;}"
    ".filters a{padding:0.35rem 0.7rem;border:1px solid #d1d5db;border-radius:999px;"
    "text-decoration:none;color:#374151;font-size:0.85rem;background:#fff;}"
    ".filters a.active{background:#111827;color:#fff;border-color:#111827;}"
    "ul{padding-left:0;margin:0.5rem 0;}"
    "li{margin:0.45rem 0;background:#fff;padding:0.6rem 0.8rem;border:1px solid #e5e7eb;"
    "border-radius:6px;list-style:none;}"
    ".meta{font-size:0.8rem;color:#6b7280;margin-top:0.2rem;}"
    ".badge{display:inline-block;padding:0.1rem 0.45rem;border-radius:4px;font-size:0.75rem;"
    "font-weight:600;background:#e5e7eb;color:#1f2937;}"
    ".badge-warn{background:#fef3c7;color:#92400e;}"
    ".badge-conflict{background:#fee2e2;color:#991b1b;}"
    ".note-head{font-weight:600;font-size:0.9rem;color:#111827;}"
    ".note-body{margin:0.35rem 0 0;font-size:0.9rem;color:#374151;white-space:pre-wrap;}"
)


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _status_badge(status: str) -> str:
    cls = "badge"
    if "possible conflict" in status:
        cls = "badge badge-conflict"
    elif "check first" in status:
        cls = "badge badge-warn"
    return f'<span class="{cls}">{_esc(status)}</span>'


def _format_date_meta(date_str: str, event_dates: tuple[str, ...]) -> str:
    if event_dates and any(d[:10] != date_str for d in event_dates):
        return f"event_date: {', '.join(event_dates)} | recorded: {date_str}"
    return f"date: {date_str}"


def _render_fact_item(
    fact_id: str,
    status: str,
    tier: str,
    date_meta: str,
    text: str,
) -> str:
    return (
        "<li>"
        f"<div><strong>[{_esc(fact_id)}]</strong> {_esc(text)}</div>"
        f'<div class="meta">{_status_badge(status)} · tier: {_esc(tier)} · {_esc(date_meta)}</div>'
        "</li>"
    )


def _note_excerpt(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) > _NOTE_EXCERPT_CHARS:
        return cleaned[:_NOTE_EXCERPT_CHARS].rstrip() + "…"
    return cleaned


def _render_note_item(path: str, heading: str, text: str) -> str:
    return (
        "<li>"
        f'<div class="note-head">{_esc(path)} &gt; {_esc(heading)}</div>'
        f'<p class="note-body">{_esc(_note_excerpt(text))}</p>'
        "</li>"
    )


def _render_brief_body(ctx: Context) -> str:
    text = brief.build(ctx, offer_episodes=False)
    parts: list[str] = []
    in_list = False
    for raw_line in text.splitlines():
        if raw_line.startswith("## "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h2>{_esc(raw_line[3:].strip())}</h2>")
        elif raw_line.startswith("- ["):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{_esc(raw_line)}</li>")
        elif raw_line.startswith("- "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<p>{_esc(raw_line[2:])}</p>")
    if in_list:
        parts.append("</ul>")
    return "\n".join(parts)


def _render_status_filtered(ctx: Context, filter_mode: str) -> str:
    doubted = search.open_conflict_ids(ctx)
    now = timeutil.iso(timeutil.now())
    items: list[str] = []
    for conn in ctx.connections():
        sql = (
            f"SELECT * FROM facts WHERE {search.is_valid_sql()} "
            f"AND {ctx.visible_sql(conn)} "
            "ORDER BY valid_from DESC, seq DESC"
        )
        rows = conn.execute(sql, {"now": now, **ctx.params}).fetchall()
        for row in rows:
            status = search.status_of(ctx, row, open_conflicts=doubted)
            if filter_mode == "check_first" and "check first" not in status:
                continue
            if filter_mode == "conflict" and "possible conflict" not in status:
                continue
            items.append(
                _render_fact_item(
                    str(row["id"]),
                    status,
                    str(row["tier"]),
                    f"date: {str(row['valid_from'])[:10]}",
                    str(row["text"]),
                )
            )
    title = "Check First" if filter_mode == "check_first" else "Possible Conflicts"
    if not items:
        return f"<h2>{title} (0)</h2><p>No matching facts found.</p>"
    return f"<h2>{title} ({len(items)})</h2><ul>{''.join(items)}</ul>"


def _render_all_notes(ctx: Context) -> str:
    rows: list[sqlite3.Row] = []
    with contextlib.suppress(sqlite3.OperationalError):
        rows = ctx.business.execute(
            "SELECT id, path, heading, text FROM notes ORDER BY id DESC LIMIT ?",
            (_NOTES_LIMIT,),
        ).fetchall()
    if not rows:
        return "<h2>Notes (0)</h2><p>No notes found.</p>"
    items = [_render_note_item(str(r["path"]), str(r["heading"]), str(r["text"])) for r in rows]
    return f"<h2>Notes ({len(items)})</h2><ul>{''.join(items)}</ul>"


def _render_search_results(ctx: Context, query: str, filter_mode: str) -> str:
    result = search.recall(
        ctx,
        query,
        limit=20,
        notes_limit=5,
        touch=False,
        include_related=False,
        record_miss=False,
    )
    sections: list[str] = []
    if filter_mode != "notes":
        if filter_mode == "check_first":
            hits = [h for h in result.facts if "check first" in h.status]
        elif filter_mode == "conflict":
            hits = [h for h in result.facts if "possible conflict" in h.status]
        else:
            hits = list(result.facts)
        if hits:
            fact_items = [
                _render_fact_item(
                    h.id,
                    h.status,
                    h.tier,
                    _format_date_meta(h.date, h.event_dates),
                    h.text,
                )
                for h in hits
            ]
            sections.append(
                f"<h2>Matching Facts ({len(fact_items)})</h2><ul>{''.join(fact_items)}</ul>"
            )
        else:
            sections.append("<h2>Matching Facts (0)</h2><p>No matching facts found.</p>")

    if filter_mode in ("all", "notes") and (result.notes or filter_mode == "notes"):
        if result.notes:
            note_items = [_render_note_item(n.path, n.heading, n.text) for n in result.notes]
            sections.append(
                f"<h2>Matching Notes ({len(note_items)})</h2><ul>{''.join(note_items)}</ul>"
            )
        else:
            sections.append("<h2>Matching Notes (0)</h2><p>No matching notes found.</p>")
    return "\n".join(sections)


def _nav_and_form(query: str, filter_mode: str) -> str:
    links: list[str] = []
    for key, label in _FILTER_LABELS:
        qs_dict: dict[str, str] = {"filter": key}
        if query:
            qs_dict["q"] = query
        href = "/?" + urllib.parse.urlencode(qs_dict)
        active = ' class="active"' if key == filter_mode else ""
        links.append(f'<a href="{_esc(href)}"{active}>{_esc(label)}</a>')
    clear_link = (
        f'<a href="{_esc("/?" + urllib.parse.urlencode({"filter": filter_mode}))}">Clear</a>'
        if query
        else ""
    )
    return (
        '<div class="toolbar">'
        '<form method="get" action="/" class="search-form">'
        f'<input type="search" name="q" value="{_esc(query)}" '
        'placeholder="Search facts and notes...">'
        f'<input type="hidden" name="filter" value="{_esc(filter_mode)}">'
        '<button type="submit">Search</button>'
        f"{clear_link}"
        "</form>"
        f'<nav class="filters">{"".join(links)}</nav>'
        "</div>"
    )


def studio_html(ctx: Context, *, query: str = "", filter_mode: str = "all") -> str:
    """Render the zero-JS Studio HTML page for `ctx`, optionally filtered or searched."""
    norm_filter = filter_mode if filter_mode in _VALID_FILTERS else "all"
    cleaned_query = (query or "").strip()[:_MAX_QUERY_CHARS]

    if cleaned_query:
        body = _render_search_results(ctx, cleaned_query, norm_filter)
    elif norm_filter == "all":
        body = _render_brief_body(ctx)
    elif norm_filter in ("check_first", "conflict"):
        body = _render_status_filtered(ctx, norm_filter)
    else:
        body = _render_all_notes(ctx)

    business = _esc(ctx.scope.business)
    agent = _esc(ctx.scope.agent)
    controls = _nav_and_form(cleaned_query, norm_filter)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>Ingatan Studio</title>"
        f"<style>{_INLINE_CSS}</style>"
        "</head><body>"
        f"<h1>Ingatan: {business} / {agent}</h1>"
        f"{controls}"
        f"{body}"
        "</body></html>"
    )


def _host_allowed(header: str | None, bound: str) -> bool:
    """Whether a `Host` header names this server and not a web site that points here.

    Studio has no login, so a page the user visits must not be able to read it. A site can
    let its own name resolve to 127.0.0.1 after it was loaded (DNS rebinding); the browser
    then treats Studio as part of that site and hands it the answers. The `Host` header
    still carries the site's name. An IP address cannot be rebound, and neither can
    `localhost`, the host Studio was told to bind, or this machine's own name.
    """
    try:
        name = (urllib.parse.urlsplit(f"//{(header or '').strip()}").hostname or "").rstrip(".")
    except ValueError:
        return False
    if is_loopback_host(name):
        return True
    with contextlib.suppress(ValueError):
        ipaddress.ip_address(name)
        return True
    if is_loopback_host(bound):
        return False
    own = {bound.casefold(), socket.gethostname().casefold()}
    return name.casefold() in own


def _from_another_site(headers: Message) -> bool:
    """Whether a browser says that another site made this request.

    The other site cannot read the answer, but it can time it, and the time a search takes
    tells whether a word is in the memory. A typed address or a bookmark sends `none`.
    """
    return (headers.get("Sec-Fetch-Site") or "none").strip().casefold() not in (
        "none",
        "same-origin",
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

        def _refuse(self, text: str) -> None:
            body = text.encode("utf-8")
            self.send_response(403)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not _host_allowed(self.headers.get("Host"), host):
                self._refuse(
                    "Open Studio by IP address or localhost, or start it with --host set to "
                    "the name you use.\n"
                )
                return
            if _from_another_site(self.headers):
                self._refuse("Open Studio from the address bar, not from a link on a page.\n")
                return
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/":
                self.send_response(404)
                self._send_security_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            if any(was_replaced(conn) for conn in ctx.connections()):
                self._refuse("The memory file was moved or replaced. Start Studio again.\n")
                return
            q = params.get("q", [""])[0]
            filt = params.get("filter", ["all"])[0]
            with ctx.lock:
                page = studio_html(ctx, query=q, filter_mode=filt).encode("utf-8")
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
