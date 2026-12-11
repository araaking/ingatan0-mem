"""G3 static rules file."""

from __future__ import annotations

from ingatan import facts
from ingatan.brief.rules_file import MAX_BYTES, MAX_LINES, render_rules, rules_path, sync_rules_file


def test_rules_file_renders_only_stable_rules(ctx) -> None:
    facts.remember(
        ctx,
        "Selalu kirim invoice tanggal 25.",
        keywords=["invoice"],
        category="rule",
        kind="stable",
        tier="business",
    )
    facts.remember(ctx, "Promo volatile biasa.", keywords=["promo"], category="fact")
    text = render_rules(ctx)
    assert "Selalu kirim invoice" in text
    assert "Promo volatile" not in text
    assert len(text.splitlines()) <= MAX_LINES
    assert len(text.encode("utf-8")) <= MAX_BYTES


def test_rules_file_is_atomic_and_written(ctx) -> None:
    facts.remember(
        ctx,
        "Selalu jawab dalam Bahasa Indonesia.",
        keywords=["bahasa"],
        category="preference",
        kind="stable",
        tier="business",
    )
    path = sync_rules_file(ctx)
    assert path == rules_path(ctx)
    assert path.exists()
    body = path.read_text(encoding="utf-8")
    assert "Selalu jawab" in body
    # Re-sync with no changes is byte-identical.
    assert sync_rules_file(ctx).read_text(encoding="utf-8") == body
