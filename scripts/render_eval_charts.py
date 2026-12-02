"""Draw the README's eval charts from evals/reports/latest.md.

Reads the scenario table and the brief table of the last default eval run and writes two
charts, each in a light and a dark version (the README picks one with `<picture>`):

    assets/eval-scenarios-light.svg   assets/eval-scenarios-dark.svg
    assets/eval-briefs-light.svg      assets/eval-briefs-dark.svg

Standard library only. Usage, after `python -m evals`:

    python scripts/render_eval_charts.py [--report PATH] [--out DIR] [--check]

`--check` writes nothing and exits 1 when a chart in the output folder does not match the
report. The charts carry no date, so a new run with the same results leaves them unchanged.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPORT = REPO / "evals" / "reports" / "latest.md"
ASSETS = REPO / "assets"

WIDTH = 720
PAD = 24
ROW = 24
BAR = 14
RADIUS = 4
GAP = 2
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

# Two themes from one palette: the dark steps are chosen for the dark surface, not inverted.
THEMES: dict[str, dict[str, str]] = {
    "light": {
        "surface": "#ffffff",
        "border": "#d0d7de",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "pattern": "#257de0",
        "incident": "#f47230",
        "skipped": "#9c9c9c",
        "failing": "#dc3c3d",
    },
    "dark": {
        "surface": "#191919",
        "border": "#30363d",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "pattern": "#338ced",
        "incident": "#e76624",
        "skipped": "#666666",
        "failing": "#dc3c3d",
    },
}

# Stack order and legend text of the scenario chart. A segment with no scenario is left out.
SEGMENTS = (
    ("pattern", "pass: pattern · lulus: pola"),
    ("incident", "pass: incident · lulus: insiden"),
    ("skipped", "skipped · dilewati"),
    ("failing", "fail or xfail · gagal atau xfail"),
)


@dataclass(frozen=True)
class Scenario:
    name: str
    category: str
    source: str
    status: str


@dataclass(frozen=True)
class Brief:
    scenario: str
    caller: str
    tokens: int
    budget: int


def _table(text: str, heading: str) -> list[list[str]]:
    """The body rows of the first Markdown table under `## heading`."""
    section = text.split(f"## {heading}\n", 1)
    if len(section) < 2:
        raise SystemExit(f"report has no '## {heading}' section")
    rows: list[list[str]] = []
    for line in section[1].splitlines():
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if set("".join(cells)) <= set("-: "):
            continue
        rows.append(cells)
    return rows[1:]  # drop the header row


def parse(text: str) -> tuple[list[Scenario], list[Brief]]:
    scenarios = [
        Scenario(name=r[0], category=r[1], source=r[2], status=r[3].upper())
        for r in _table(text, "Scenarios")
    ]
    briefs = [
        Brief(scenario=r[0], caller=r[1], tokens=int(r[2]), budget=int(r[3]))
        for r in _table(text, "Briefs measured")
    ]
    if not scenarios:
        raise SystemExit("report lists no scenario")
    return scenarios, briefs


def _segment(s: Scenario) -> str:
    if s.status in ("PASS", "XPASS"):
        return "incident" if s.source == "incident" else "pattern"
    if s.status == "SKIP":
        return "skipped"
    return "failing"


# ---- drawing -------------------------------------------------------------------------------


def _text(x: float, y: float, body: str, *, fill: str, size: int = 12, **attrs: str) -> str:
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}"{extra}>'
        f"{escape(body)}</text>"
    )


def _bar(x: float, y: float, w: float, h: float, fill: str, *, round_end: bool) -> str:
    """A bar segment, square at its start; the data end gets the 4px corner."""
    if w <= 0:
        return ""
    if not round_end:
        return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" fill="{fill}"/>'
    r = min(RADIUS, w, h / 2)
    x2, y2 = x + w, y + h
    return (
        f'<path d="M{x:.1f},{y:.1f}H{x2 - r:.1f}Q{x2:.1f},{y:.1f} {x2:.1f},{y + r:.1f}'
        f'V{y2 - r:.1f}Q{x2:.1f},{y2:.1f} {x2 - r:.1f},{y2:.1f}H{x:.1f}Z" '
        f'fill="{fill}"/>'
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


def _header(theme: dict[str, str], title: str, lines: list[str]) -> tuple[list[str], float]:
    out = [_text(PAD, 34, title, fill=theme["ink"], size=16, font_weight="600")]
    y = 34.0
    for line in lines:
        y += 20
        out.append(_text(PAD, y, line, fill=theme["ink2"], size=13))
    return out, y


def _x_axis(
    theme: dict[str, str],
    *,
    x0: float,
    x1: float,
    top: float,
    bottom: float,
    ticks: list[tuple[float, str]],
    label: str,
) -> list[str]:
    out: list[str] = []
    for frac, tick in ticks:
        x = x0 + frac * (x1 - x0)
        out.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" '
            f'stroke="{theme["grid"] if frac else theme["axis"]}" stroke-width="1"/>'
        )
        out.append(
            _text(
                x,
                bottom + 16,
                tick,
                fill=theme["ink2"],
                size=11,
                text_anchor="middle",
                font_variant_numeric="tabular-nums",
            )
        )
    out.append(_text(x1, bottom + 34, label, fill=theme["ink2"], size=11, text_anchor="end"))
    return out


def scenario_chart(scenarios: list[Scenario], theme: dict[str, str]) -> str:
    counts: dict[str, Counter[str]] = {}
    for s in scenarios:
        counts.setdefault(s.category, Counter())[_segment(s)] += 1
    order = sorted(counts, key=lambda c: (-sum(counts[c].values()), c))
    used = [(key, text) for key, text in SEGMENTS if any(counts[c][key] for c in order)]

    total = len(scenarios)
    by_status = Counter(_segment(s) for s in scenarios)
    passed = by_status["pattern"] + by_status["incident"]
    incidents = sum(1 for s in scenarios if s.source == "incident")
    title = "Eval scenarios per category · Skenario eval per kategori"
    en = f"{total} scenarios ({incidents} from anonymized incidents): {passed} pass"
    idn = f"{total} skenario ({incidents} dari insiden teranonimisasi): {passed} lulus"
    for key, en_word, id_word in (
        ("skipped", "skipped", "dilewati"),
        ("failing", "fail or xfail", "gagal atau xfail"),
    ):
        if by_status[key]:
            en += f", {by_status[key]} {en_word}"
            idn += f", {by_status[key]} {id_word}"
    body, y = _header(theme, title, [en, idn])

    # Legend: one row of swatches above the plot.
    y += 26
    x = float(PAD)
    for key, text in used:
        body.append(
            f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="2" '
            f'fill="{theme[key]}"/>'
        )
        body.append(_text(x + 18, y, text, fill=theme["ink2"], size=12))
        x += 18 + len(text) * 6.0 + 24

    label_w = 128.0
    x0, x1 = PAD + label_w + 12, WIDTH - PAD - 36
    top = y + 18
    biggest = max(sum(c.values()) for c in counts.values())
    step = 1 if biggest <= 5 else 2 if biggest <= 10 else 5
    scale_max = -(-biggest // step) * step
    unit = (x1 - x0) / scale_max
    bottom = top + len(order) * ROW

    body += _x_axis(
        theme,
        x0=x0,
        x1=x1,
        top=top,
        bottom=bottom,
        ticks=[(v / scale_max, str(v)) for v in range(0, scale_max + 1, step)],
        label="scenarios · skenario",
    )
    for i, category in enumerate(order):
        mid = top + i * ROW + ROW / 2
        body.append(
            _text(x0 - 12, mid + 4, category, fill=theme["ink"], size=12, text_anchor="end")
        )
        parts = [(key, counts[category][key]) for key, _ in used if counts[category][key]]
        x = x0
        for j, (key, n) in enumerate(parts):
            last = j == len(parts) - 1
            w = n * unit - (0 if last else GAP)
            body.append(_bar(x, mid - BAR / 2, w, BAR, theme[key], round_end=last))
            x += n * unit
        body.append(
            _text(
                x + 6,
                mid + 4,
                str(sum(counts[category].values())),
                fill=theme["ink"],
                size=12,
                font_variant_numeric="tabular-nums",
            )
        )
    return _frame(int(bottom + 52), theme, title, body)


def _short(name: str) -> str:
    match = re.match(r"(.+?-\d{2})(?:-|$)", name)
    return match.group(1) if match else name


def brief_chart(briefs: list[Brief], theme: dict[str, str]) -> str:
    title = "Brief size against its token budget · Ukuran brief terhadap anggaran token"
    if not briefs:
        body, y = _header(theme, title, ["No brief was measured · Tidak ada brief yang diukur"])
        return _frame(int(y + 28), theme, title, body)

    seen: Counter[str] = Counter()
    rows: list[tuple[str, Brief]] = []
    for b in briefs:
        label = f"{_short(b.scenario)} · {b.caller}"
        seen[label] += 1
        rows.append((label if seen[label] == 1 else f"{label} (#{seen[label]})", b))
    rows.sort(key=lambda r: (-r[1].tokens / r[1].budget, r[0]))

    tokens = [b.tokens for b in briefs]
    mean = round(sum(tokens) / len(tokens))
    over = sum(1 for b in briefs if b.tokens > b.budget)
    fit_en = "all within budget" if not over else f"{over} over budget"
    fit_id = "semua dalam anggaran" if not over else f"{over} melebihi anggaran"
    en = f"{len(briefs)} briefs, mean {mean} tokens, max {max(tokens)}; {fit_en}"
    idn = f"{len(briefs)} brief, rata-rata {mean} token, maks {max(tokens)}; {fit_id}"
    body, y = _header(theme, title, [en, idn])

    label_w = 236.0
    x0, x1 = PAD + label_w + 12, WIDTH - PAD - 84
    top = y + 22
    bottom = top + len(rows) * ROW
    worst = max(b.tokens / b.budget for b in briefs)
    scale_max = 1.0 if worst <= 1 else -(-worst // 0.25) * 0.25
    ticks = [(v / scale_max, f"{round(v * 100)}%") for v in (0, 0.25, 0.5, 0.75, 1.0)]
    body += _x_axis(
        theme,
        x0=x0,
        x1=x1,
        top=top,
        bottom=bottom,
        ticks=ticks,
        label="share of the brief's token budget · porsi anggaran token brief",
    )
    for i, (label, b) in enumerate(rows):
        mid = top + i * ROW + ROW / 2
        body.append(_text(x0 - 12, mid + 4, label, fill=theme["ink"], size=12, text_anchor="end"))
        w = (b.tokens / b.budget) / scale_max * (x1 - x0)
        fill = theme["pattern"] if b.tokens <= b.budget else theme["failing"]
        body.append(_bar(x0, mid - BAR / 2, w, BAR, fill, round_end=True))
        body.append(
            _text(
                x0 + w + 6,
                mid + 4,
                f"{b.tokens} / {b.budget}",
                fill=theme["ink2"],
                size=12,
                font_variant_numeric="tabular-nums",
            )
        )
    return _frame(int(bottom + 52), theme, title, body)


def render(report_text: str) -> dict[str, str]:
    """Every chart file name mapped to its SVG text."""
    scenarios, briefs = parse(report_text)
    out: dict[str, str] = {}
    for mode, theme in THEMES.items():
        out[f"eval-scenarios-{mode}.svg"] = scenario_chart(scenarios, theme)
        out[f"eval-briefs-{mode}.svg"] = brief_chart(briefs, theme)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--out", type=Path, default=ASSETS)
    parser.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = parser.parse_args(argv)

    charts = render(args.report.read_text(encoding="utf-8"))
    stale = []
    for name, svg in charts.items():
        path = args.out / name
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == svg:
            continue
        stale.append(name)
        if not args.check:
            path.write_bytes(svg.encode("utf-8"))
    if args.check:
        for name in stale:
            print(f"out of date: {args.out / name}")
        if stale:
            print("run: python scripts/render_eval_charts.py")
        return 1 if stale else 0
    print(f"{len(stale)} of {len(charts)} charts written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
