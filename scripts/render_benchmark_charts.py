"""Draw the README's public-benchmark charts from benchmarks/results/.

Reads the committed retrieval and question-answering result files in `benchmarks/results/`
and writes two charts, each in a light and a dark version (the README picks one with
`<picture>`):

    assets/benchmark-retrieval-light.svg   assets/benchmark-retrieval-dark.svg
    assets/benchmark-qa-light.svg          assets/benchmark-qa-dark.svg

Standard library only. Usage, after updating `benchmarks/results/`:

    python scripts/render_benchmark_charts.py [--results DIR] [--out DIR] [--check]

`--check` writes nothing and exits 1 when a chart in the output folder does not match the
result files.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks import metrics, qa_score  # noqa: E402

RESULTS = REPO / "benchmarks" / "results"
ASSETS = REPO / "assets"

WIDTH = 720
PAD = 24
ROW = 26
BAR = 14
RADIUS = 4
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

# Orientation rows from benchmarks/RESULTS.md ("For orientation only: other projects' own
# figures" — self-published by other projects, not rerun by us).
ORIENTATION_LME: tuple[tuple[str, float, float], ...] = (
    ("Uteke v0.24.0 (local emb)*", 0.983, 0.879),
    ("MemPalace (raw)*", 0.966, 0.857),
    ("agentmemory (BM25)*", 0.962, 0.847),
)
ORIENTATION_LOCOMO: tuple[tuple[str, float, float], ...] = (
    ("Uteke (default fusion)*", 0.840, 0.716),
    ("Uteke (FTS5 only)*", 0.829, 0.710),
)

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "surface": "#ffffff",
        "border": "#d0d7de",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "brand": "#0f766e",
        "brand_soft": "#99f6e4",
        "local": "#257de0",
        "oracle": "#d97706",
        "other": "#9ca3af",
        "none": "#d1d5db",
    },
    "dark": {
        "surface": "#191919",
        "border": "#30363d",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "brand": "#14b8a6",
        "brand_soft": "#115e59",
        "local": "#338ced",
        "oracle": "#f59e0b",
        "other": "#6b7280",
        "none": "#4b5563",
    },
}


@dataclass(frozen=True)
class RetrievalBar:
    label: str
    any5: float
    all5: float
    kind: str  # "brand" | "local" | "other"


@dataclass(frozen=True)
class QaBar:
    label: str
    accuracy: float
    oracle: float | None
    kind: str  # "brand" | "local" | "none"


def _ret_metric(results_dir: Path, stem: str) -> tuple[float, float]:
    path = results_dir / "retrieval" / f"{stem}.jsonl"
    scored = metrics.score(metrics.read_rows(path), ks=(5,))["aggregates"]["answerable"]
    return float(scored["recall_any"]["5"]), float(scored["recall_all"]["5"])


def _qa_metric(results_dir: Path, stem: str) -> float:
    path = results_dir / "qa" / f"{stem}.jsonl"
    return float(qa_score.score(qa_score.read_rows(path))["answerable"]["accuracy"])


def load_data(
    results_dir: Path,
) -> tuple[
    list[RetrievalBar],
    list[RetrievalBar],
    list[QaBar],
    list[QaBar],
]:
    lme_turn_any, lme_turn_all = _ret_metric(results_dir, "longmemeval-s-turn")
    lme_sess_any, lme_sess_all = _ret_metric(results_dir, "longmemeval-s-session")
    lme_e5_any, lme_e5_all = _ret_metric(results_dir, "longmemeval-s-turn-e5")
    loc_sess_any, loc_sess_all = _ret_metric(results_dir, "locomo-session")
    loc_turn_any, loc_turn_all = _ret_metric(results_dir, "locomo-turn")
    loc_e5_any, loc_e5_all = _ret_metric(results_dir, "locomo-turn-e5")

    lme_bars = [
        RetrievalBar("Ingatan + local e5 (turn)", lme_e5_any, lme_e5_all, "local"),
        RetrievalBar("Ingatan word index (session)", lme_sess_any, lme_sess_all, "brand"),
        RetrievalBar("Ingatan word index (turn)", lme_turn_any, lme_turn_all, "brand"),
        *(RetrievalBar(lbl, a5, al5, "other") for lbl, a5, al5 in ORIENTATION_LME),
    ]
    loc_bars = [
        RetrievalBar("Ingatan word index (session)", loc_sess_any, loc_sess_all, "brand"),
        RetrievalBar("Ingatan word index (turn)", loc_turn_any, loc_turn_all, "brand"),
        RetrievalBar("Ingatan + local e5 (turn)", loc_e5_any, loc_e5_all, "local"),
        *(RetrievalBar(lbl, a5, al5, "other") for lbl, a5, al5 in ORIENTATION_LOCOMO),
    ]

    loc_qa = [
        QaBar(
            "muse-ember-1.1 + Ingatan",
            _qa_metric(results_dir, "locomo-session-muse-ember"),
            _qa_metric(results_dir, "locomo-oracle-muse-ember"),
            "brand",
        ),
        QaBar(
            "claude-sonnet-5-5 + Ingatan",
            _qa_metric(results_dir, "locomo-session-sonnet"),
            None,
            "local",
        ),
        QaBar(
            "claude-haiku-5-5 + Ingatan",
            _qa_metric(results_dir, "locomo-session-haiku"),
            _qa_metric(results_dir, "locomo-oracle-haiku"),
            "local",
        ),
        QaBar(
            "claude-haiku-5-5 (no memory)",
            _qa_metric(results_dir, "locomo-none-haiku"),
            None,
            "none",
        ),
    ]
    lme_qa = [
        QaBar(
            "muse-ember-1.1 + Ingatan",
            _qa_metric(results_dir, "longmemeval-s-turn-muse-ember"),
            _qa_metric(results_dir, "longmemeval-s-oracle-muse-ember"),
            "brand",
        ),
        QaBar(
            "claude-haiku-5-5 + Ingatan",
            _qa_metric(results_dir, "longmemeval-s-turn-haiku"),
            _qa_metric(results_dir, "longmemeval-s-oracle-haiku"),
            "local",
        ),
    ]
    return lme_bars, loc_bars, loc_qa, lme_qa


# ---- SVG helpers ---------------------------------------------------------------------------


def _text(x: float, y: float, body: str, *, fill: str, size: int = 12, **attrs: str) -> str:
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}"{extra}>'
        f"{escape(body)}</text>"
    )


def _bar(x: float, y: float, w: float, h: float, fill: str) -> str:
    if w <= 0:
        return ""
    r = min(RADIUS, w, h / 2)
    x2, y2 = x + w, y + h
    return (
        f'<path d="M{x:.1f},{y:.1f}H{x2 - r:.1f}Q{x2:.1f},{y:.1f} {x2:.1f},{y + r:.1f}'
        f'V{y2 - r:.1f}Q{x2:.1f},{y2:.1f} {x2 - r:.1f},{y2:.1f}H{x:.1f}Z" fill="{fill}"/>'
    )


def _frame(height: int, theme: dict[str, str], title: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(title)}" '
            f'font-family="{FONT}">',
            f"<title>{escape(title)}</title>",
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8" '
            f'fill="{theme["surface"]}" stroke="{theme["border"]}"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def _grid(
    theme: dict[str, str], x0: float, x1: float, top: float, bottom: float, ticks: list[float]
) -> list[str]:
    out: list[str] = []
    for frac in ticks:
        x = x0 + frac * (x1 - x0)
        out.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" '
            f'stroke="{theme["grid"] if frac else theme["axis"]}" stroke-width="1"/>'
        )
    return out


def _x_labels(
    theme: dict[str, str], x0: float, x1: float, y: float, ticks: list[float], caption: str
) -> list[str]:
    out: list[str] = []
    for frac in ticks:
        x = x0 + frac * (x1 - x0)
        out.append(
            _text(
                x,
                y,
                f"{round(frac * 100)}%",
                fill=theme["ink2"],
                size=11,
                text_anchor="middle",
                font_variant_numeric="tabular-nums",
            )
        )
    out.append(_text(x1, y + 18, caption, fill=theme["ink2"], size=11, text_anchor="end"))
    return out


def _legend(theme: dict[str, str], y: float, items: list[tuple[str, str, bool]]) -> list[str]:
    out: list[str] = []
    x = float(PAD)
    for color_key, label, is_marker in items:
        if is_marker:
            out.append(
                f'<line x1="{x + 5:.1f}" y1="{y - 10:.1f}" x2="{x + 5:.1f}" y2="{y + 2:.1f}" '
                f'stroke="{theme[color_key]}" stroke-width="2.5" stroke-dasharray="3,2"/>'
            )
        else:
            out.append(
                f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" '
                f'fill="{theme[color_key]}"/>'
            )
        out.append(_text(x + 15, y, label, fill=theme["ink2"], size=11))
        x += 15 + len(label) * 6.0 + 16
    return out


# ---- charts --------------------------------------------------------------------------------


def retrieval_chart(
    lme: list[RetrievalBar], locomo: list[RetrievalBar], theme: dict[str, str]
) -> str:
    title = "Public Retrieval Benchmarks · recall_any@5 (no LLM)"
    subtitle = (
        "Raw uncurated conversations · default word index uses zero embeddings & zero API keys"
    )
    x0 = 228.0
    x1 = WIDTH - PAD - 92.0
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    body: list[str] = [
        _text(PAD, 34, title, fill=theme["ink"], size=16, font_weight="600"),
        _text(PAD, 54, subtitle, fill=theme["ink2"], size=12.5),
    ]
    body.extend(
        _legend(
            theme,
            78.0,
            [
                ("brand", "Ingatan word index (default)", False),
                ("local", "Ingatan + local e5", False),
                ("other", "*other projects (self-published)", False),
            ],
        )
    )

    y = 104.0
    for sec_title, rows in (
        ("LongMemEval-S (470 answerable questions)", lme),
        ("LoCoMo (1,536 answerable questions)", locomo),
    ):
        body.append(_text(PAD, y, sec_title, fill=theme["ink"], size=12.5, font_weight="600"))
        y += 10
        top = y
        bottom = top + len(rows) * ROW
        body.extend(_grid(theme, x0, x1, top, bottom, ticks))
        for idx, item in enumerate(rows):
            ry = top + idx * ROW
            by = ry + (ROW - BAR) / 2
            weight = "600" if item.kind != "other" else "400"
            body.append(
                _text(
                    x0 - 10,
                    ry + ROW / 2 + 4,
                    item.label,
                    fill=theme["ink"] if item.kind != "other" else theme["ink2"],
                    size=11.5,
                    text_anchor="end",
                    font_weight=weight,
                )
            )
            w_any = item.any5 * (x1 - x0)
            body.append(_bar(x0, by, w_any, BAR, theme[item.kind]))
            # Right-hand value: recall_any@5 (all@5)
            val = f"{item.any5 * 100:.1f}% ({item.all5 * 100:.1f}%)"
            body.append(
                _text(
                    x1 + 8,
                    ry + ROW / 2 + 4,
                    val,
                    fill=theme["ink"] if item.kind != "other" else theme["ink2"],
                    size=11,
                    font_weight=weight,
                    font_variant_numeric="tabular-nums",
                )
            )
        y = bottom + 24

    body.extend(
        _x_labels(
            theme,
            x0,
            x1,
            y - 8,
            ticks,
            "bar = recall_any@5 · right = recall_any@5 (recall_all@5)",
        )
    )
    footnote_y = y + 26
    body.append(
        _text(
            PAD,
            footnote_y,
            "*Orientation only (not rerun by us); "
            "full methodology & per-type scores in benchmarks/RESULTS.md",
            fill=theme["ink2"],
            size=10.5,
        )
    )
    return _frame(int(footnote_y + 18), theme, title, body)


def qa_chart(locomo: list[QaBar], lme: list[QaBar], theme: dict[str, str]) -> str:
    title = "End-to-End QA Accuracy vs. Oracle Ceiling (Ingatan word index only)"
    subtitle = (
        "Zero embeddings · 24k-char context budget · "
        "dashed line = same answerer given perfect gold sessions"
    )
    x0 = 216.0
    x1 = WIDTH - PAD - 98.0
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    body: list[str] = [
        _text(PAD, 34, title, fill=theme["ink"], size=16, font_weight="600"),
        _text(PAD, 54, subtitle, fill=theme["ink2"], size=12),
    ]
    body.extend(
        _legend(
            theme,
            78.0,
            [
                ("brand", "muse-ember-1.1 (2026-12-17)", False),
                ("local", "Claude Haiku/Sonnet (2026-12-06)", False),
                ("oracle", "Oracle ceiling (same answerer)", True),
            ],
        )
    )

    y = 104.0
    for sec_title, rows in (
        ("LoCoMo (1,540 answerable · session unit)", locomo),
        ("LongMemEval-S (470 answerable · turn unit)", lme),
    ):
        body.append(_text(PAD, y, sec_title, fill=theme["ink"], size=12.5, font_weight="600"))
        y += 10
        top = y
        bottom = top + len(rows) * ROW
        body.extend(_grid(theme, x0, x1, top, bottom, ticks))
        for idx, item in enumerate(rows):
            ry = top + idx * ROW
            by = ry + (ROW - BAR) / 2
            weight = "600" if item.kind == "brand" else "400"
            body.append(
                _text(
                    x0 - 10,
                    ry + ROW / 2 + 4,
                    item.label,
                    fill=theme["ink"] if item.kind != "none" else theme["ink2"],
                    size=11.5,
                    text_anchor="end",
                    font_weight=weight,
                )
            )
            w_acc = max(item.accuracy * (x1 - x0), 2.0 if item.accuracy == 0 else 0.0)
            body.append(_bar(x0, by, w_acc, BAR, theme[item.kind]))
            if item.oracle is not None:
                ox = x0 + item.oracle * (x1 - x0)
                body.append(
                    f'<line x1="{ox:.1f}" y1="{ry + 2:.1f}" x2="{ox:.1f}" y2="{ry + ROW - 2:.1f}" '
                    f'stroke="{theme["oracle"]}" stroke-width="2.5" stroke-dasharray="3,2"/>'
                )
                val = f"{item.accuracy * 100:.1f}% / {item.oracle * 100:.1f}%"
            else:
                val = f"{item.accuracy * 100:.1f}%"
            body.append(
                _text(
                    x1 + 8,
                    ry + ROW / 2 + 4,
                    val,
                    fill=theme["ink"] if item.kind != "none" else theme["ink2"],
                    size=11,
                    font_weight=weight,
                    font_variant_numeric="tabular-nums",
                )
            )
        y = bottom + 24

    body.extend(
        _x_labels(
            theme,
            x0,
            x1,
            y - 8,
            ticks,
            "bar = Ingatan accuracy · right = Ingatan / Oracle",
        )
    )
    footnote_y = y + 26
    body.append(
        _text(
            PAD,
            footnote_y,
            "No-memory baseline gets 0.0% (0/329) on LoCoMo · "
            "full token & cost breakdown in benchmarks/RESULTS.md",
            fill=theme["ink2"],
            size=10.5,
        )
    )
    return _frame(int(footnote_y + 18), theme, title, body)


def render_all(results_dir: Path) -> dict[str, str]:
    lme_ret, loc_ret, loc_qa, lme_qa = load_data(results_dir)
    out: dict[str, str] = {}
    for name, theme in THEMES.items():
        out[f"benchmark-retrieval-{name}.svg"] = retrieval_chart(lme_ret, loc_ret, theme)
        out[f"benchmark-qa-{name}.svg"] = qa_chart(loc_qa, lme_qa, theme)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render public-benchmark SVG charts.")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ASSETS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    charts = render_all(args.results)
    if args.check:
        stale = [
            name
            for name, svg in charts.items()
            if not (args.out / name).is_file()
            or (args.out / name).read_text(encoding="utf-8") != svg
        ]
        if stale:
            print("stale benchmark charts: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for name, svg in charts.items():
        (args.out / name).write_text(svg, encoding="utf-8")
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
