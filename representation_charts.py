"""Build the v0.3 PCA and probe figures directly from their CSV files."""

import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape


RESULTS = Path(__file__).resolve().parent / "results" / "v0.3"
WIDTH = 1080
INK, MUTED, GRID = "#142c45", "#496079", "#dbe4ed"
ANSWER, CLARIFY = "#0a706a", "#bb4910"
PROMPTS = {"baseline": ("Original", "#244cb4"), "instruction": ("With instruction", "#963575")}


class Figure:
    """A fixed light canvas keeps the chart readable in both GitHub themes."""

    def __init__(self, title, description, height):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img">',
            f'<title>{escape(title)}</title>',
            f'<desc>{escape(description)}</desc>',
            f'<rect width="{WIDTH}" height="{height}" rx="14" fill="#f8fafc"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(28, 39, title, 25, INK, "start", 700)
        self.text(WIDTH - 28, 37, "Qwen2.5 1.5B  /  LLM Clarify v0.3", 15, MUTED, "end", 600)

    def text(self, x, y, value, size=15, color=MUTED, anchor="middle", weight=400):
        self.elements.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
                             f'font-size="{size}" font-weight="{weight}" fill="{color}">'
                             f'{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dashed=False):
        pattern = ' stroke-dasharray="6 5"' if dashed else ""
        self.elements.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                             f'stroke="{color}" stroke-width="{width}"{pattern}/>')

    def mark(self, x, y, condition, color, tooltip="", radius=4, opacity=1):
        if condition == "baseline":
            geom = f'circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}"'
            tag = "circle"
        else:
            d = radius * 1.26
            geom = (f'polygon points="{x:.2f},{y-d:.2f} {x+d:.2f},{y:.2f} '
                    f'{x:.2f},{y+d:.2f} {x-d:.2f},{y:.2f}"')
            tag = "polygon"
        tip = f'<title>{escape(tooltip)}</title>' if tooltip else ""
        self.elements.append(f'<{geom} fill="{color}" stroke="white" stroke-width="0.9" '
                             f'opacity="{opacity}">{tip}</{tag}>')

    def svg(self):
        return "\n".join(self.elements + ["</g>", "</svg>", ""])


def ticks(lo, hi):
    """Choose readable steps without altering the projection's aspect ratio."""
    desired = (hi - lo) / 4
    base = 10 ** math.floor(math.log10(desired))
    step = min((base * m for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - desired))
    return [i * step for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def render_pca(rows):
    fig = Figure("Principal components of prompt representations",
                 "Each panel contains both prompt conditions. Color indicates the reference decision. "
                 "Circles are original prompts and diamonds have an added instruction.", 522)
    for x, label, color in [(30, "Answerable", ANSWER), (180, "Needs clarification", CLARIFY)]:
        fig.elements.append(f'<rect x="{x}" y="61" width="14" height="14" rx="3" fill="{color}"/>')
        fig.text(x + 22, 74, label, 16, INK, "start")
    for x, cond in [(437, "baseline"), (571, "instruction")]:
        fig.mark(x, 68, cond, INK, radius=6)
        fig.text(x + 16, 74, PROMPTS[cond][0], 16, INK, "start")
    fig.text(WIDTH - 28, 74, "80 points per layer", 15, MUTED, "end")
    fig.line(28, 91, WIDTH - 28, 91)

    for panel, layer in enumerate((1, 14, 28)):
        subset = [r for r in rows if int(r["layer"]) == layer]
        pairs = {(r["id"], r["condition"]) for r in subset}
        ids = {r["id"] for r in subset}
        if len(subset) != 80 or len(ids) != 40 or pairs != {(i, c) for i in ids for c in PROMPTS}:
            raise ValueError(f"Expected 40 paired prompts for layer {layer}")
        points = [(float(r["pc1"]), float(r["pc2"]), r) for r in subset]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y, _ in points):
            raise ValueError(f"Non-finite coordinates for layer {layer}")
        # One square coordinate system for both conditions, with no jitter.
        xs, ys, _ = zip(*points)
        span = 1.12 * max(max(xs) - min(xs), max(ys) - min(ys)) or 1
        low_x = (max(xs) + min(xs) - span) / 2
        low_y = (max(ys) + min(ys) - span) / 2
        left, top, side = 61 + panel * 360, 147, 272

        def x_pos(x):
            return left + side * (x - low_x) / span

        def y_pos(y):
            return top + side * (1 - (y - low_y) / span)

        pc1 = float(subset[0]["variance_pc1"])
        pc2 = float(subset[0]["variance_pc2"])
        fig.text(left, 123, f"Layer {layer}", 20, INK, "start", 700)
        fig.text(left + side, 123, f"PC2  ·  {pc2:.1%}", 15, MUTED, "end", 600)
        for value in ticks(low_x, low_x + span):
            x = x_pos(value)
            fig.line(x, top, x, top + side, "#a2b6cb" if value == 0 else GRID)
            fig.text(x, top + side + 21, f"{value:.3g}", 14)
        for value in ticks(low_y, low_y + span):
            y = y_pos(value)
            fig.line(left, y, left + side, y, "#a2b6cb" if value == 0 else GRID)
            fig.text(left - 9, y + 5, f"{value:.3g}", 14, MUTED, "end")
        fig.line(left, top, left, top + side, "#b1c2d3")
        fig.line(left, top + side, left + side, top + side, "#b1c2d3")
        fig.text(left + side / 2, 466, f"PC1  ·  {pc1:.1%}", 15, MUTED, "middle", 600)
        # Name the two groups only when their PC1 ranges do not overlap.
        en = [x for x, _, r in points if r["language"] == "en"]
        zh = [x for x, _, r in points if r["language"] == "zh"]
        if max(zh) < min(en) or max(en) < min(zh):
            labels = ("Chinese", "English") if max(zh) < min(en) else ("English", "Chinese")
            fig.text(left, 466, labels[0], 14, INK, "start")
            fig.text(left + side, 466, labels[1], 14, INK, "end")
        for a, b, row in sorted(points, key=lambda p: int(p[2]["needs_clarification"])):
            color = {0: ANSWER, 1: CLARIFY}[int(row["needs_clarification"])]
            tip = f'{row["id"]} · {row["condition"]} · PC1 {a:.4g}, PC2 {b:.4g}'
            fig.mark(x_pos(a), y_pos(b), row["condition"], color, tip, opacity=0.83)

    fig.text(28, 502, "Horizontal axis = PC1. Vertical axis = PC2. Percentages show variance explained. "
             "Each layer has its own PCA fit.", 15, MUTED, "start")
    return fig.svg()


def render_probes(rows, controls):
    fig = Figure("Linear probe performance across 28 layers",
                 "Balanced accuracy by layer for predicting whether a question needs clarification "
                 "and whether the model's answer succeeded. Both panels use the same scale.", 456)
    for x, (cond, (label, color)) in zip((40, 192), PROMPTS.items()):
        fig.line(x - 12, 68, x + 12, 68, color, 2.5)
        fig.mark(x, 68, cond, color, radius=5)
        fig.text(x + 22, 74, label, 16, INK, "start")
    fig.line(410, 68, 442, 68, MUTED, 1.8, True)
    fig.text(453, 74, "50% chance level", 16, INK, "start")
    fig.text(WIDTH - 28, 74, "Balanced accuracy", 16, MUTED, "end", 600)
    length = [float(r["balanced_accuracy"]) for r in controls
              if r["method"] == "tokens" and r["target"] == "clarify"]
    shared_length = len(length) == 2 and length[0] == length[1]
    if shared_length:
        fig.line(620, 68, 652, 68, CLARIFY, 1.8, True)
        fig.text(663, 74, f"Length only · {length[0]:.0%} (left)", 16, INK, "start")
    fig.line(28, 91, WIDTH - 28, 91)
    for panel, (target, title) in enumerate((("clarify", "Does the question need clarification?"),
                                             ("success", "Did the model succeed?"))):
        left, top, width, height = 72 + 535 * panel, 153, 437, 230
        fig.text(left, 126, title, 20, INK, "start", 700)

        def x_pos(layer):
            return left + width * (layer - 1) / 27

        def y_pos(value):
            return top + (1 - value) * height

        for level in (0, 0.25, 0.5, 0.75, 1):
            y = y_pos(level)
            fig.text(left - 11, y + 5, f"{level:.0%}", 14, MUTED, "end")
            fig.line(left, y, left + width, y, MUTED if level == 0.5 else GRID, 1.2, level == 0.5)
        if target == "clarify" and shared_length:
            fig.line(left, y_pos(length[0]), left + width, y_pos(length[0]), CLARIFY, 1.6, True)
        for layer in (1, 5, 10, 15, 20, 25, 28):
            x = x_pos(layer)
            fig.line(x, top + height, x, top + height + 6, "#b1c2d3")
            fig.text(x, top + height + 24, layer, 14)
        fig.text(left + width / 2, 435, "Transformer layer", 16, MUTED, "middle", 600)

        for cond, (label, color) in PROMPTS.items():
            series = sorted((int(r["layer"]), float(r["balanced_accuracy"])) for r in rows
                            if r["target"] == target and r["condition"] == cond)
            if [i for i, _ in series] != list(range(1, 29)) or any(not 0 <= v <= 1 for _, v in series):
                raise ValueError(f"Invalid probe scores for {target} / {cond}")
            coords = " ".join(f"{x_pos(i):.2f},{y_pos(v):.2f}" for i, v in series)
            fig.elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                                'stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
            for i, v in series:
                fig.mark(x_pos(i), y_pos(v), cond, color, f"{label} · layer {i} · {v:.1%}", 3.7)

    return fig.svg()


def render_all(folder: Path):
    """Read a v0.3 results directory and regenerate the two standalone charts."""
    def table(name):
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    (folder / "pca.svg").write_text(render_pca(table("pca")), encoding="utf-8")
    chart = render_probes(table("probes"), table("controls"))
    (folder / "probes.svg").write_text(chart, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS, help="Directory containing the analysis CSVs")
    render_all(parser.parse_args().folder)
