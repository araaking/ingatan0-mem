"""`doctor --deep` names facts that hold a secret an older version did not recognise."""

from __future__ import annotations

from ingatan import facts
from ingatan.scope import Context

SECRET = "passwordnya Kopi12345"


def test_an_old_fact_with_a_secret_is_named_without_its_text(ctx: Context) -> None:
    clean = facts.remember(ctx, "Password minimal 12 karakter untuk akun toko", tier="business")
    old = facts.remember(ctx, "Akun kasir toko", tier="business").fact_id
    assert clean.fact_id and facts.inspect_hygiene(ctx).facts_with_secrets == ()
    ctx.business.execute("UPDATE facts SET text = ? WHERE id = ?", (f"Akun: {SECRET}", old))
    report = facts.inspect_hygiene(ctx)
    assert report.facts_with_secrets == (old,) and "Kopi12345" not in repr(report)


def test_a_fact_that_was_redacted_is_not_named(ctx: Context) -> None:
    facts.remember(ctx, f"Akun kasir toko, {SECRET}", tier="business")
    assert facts.inspect_hygiene(ctx).facts_with_secrets == ()
