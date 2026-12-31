"""Render the v0.5 probe curves and v0.6 intervention comparisons from saved CSVs."""

import argparse
import csv
import math
from pathlib import Path

from representation_charts import ANSWER, CLARIFY, GRID, INK, MUTED, WIDTH, Figure

BLUE = "#244cb4"
STYLES = {
    "direct": ("Direct", BLUE),
    "synonym": ("Synonym", ANSWER),
    "lure": ("Keyword lure", CLARIFY),
}
ARMS = {
    "base": "No intervention",
    "noop": "No-op control",
    "plus": "Positive steering",
    "minus": "Negative steering",
    "ablate": "Direction ablation",
    "random_plus": "Random steering",
    "random_ablate": "Random ablation",
}


class Chart(Figure):
    """Light background and shared typography for both GitHub themes."""

    def __init__(self, title, description, version, height):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img">',
            f"<title>{title} · LLM Clarify {version} · Qwen2.5 1.5B</title>",
            f"<desc>{description}</desc>",
            f'<rect width="{WIDTH}" height="{height}" rx="14" fill="#f8fafc"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(28, 40, title, 25, INK, "start", 700)
        self.text(WIDTH - 28, 38, f"Qwen2.5 1.5B  /  LLM Clarify {version}", 15, MUTED, "end", 600)

    def box(self, x, y, w, h, fill, radius=4):
        self.elements.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                             f'fill="{fill}" rx="{radius}"/>')

    def point(self, x, y, style, tip=""):
        color = STYLES[style][1]
        if style == "synonym":
            self.box(x - 3.4, y - 3.4, 6.8, 6.8, color, 1)
        else:
            self.mark(x, y, "baseline" if style == "direct" else "instruction", color, tip, 4.1)


def _score(row):
    value = float(row["balanced_accuracy"])
    if not 0 <= value <= 1:
        raise ValueError("Balanced accuracy must be between zero and one")
    return value


def _scale(values, reference):
    """Use the same scale throughout a figure, leaving room above and below the data."""
    low = max(0, 10 * math.floor(min(*values, reference) * 10 - .35))
    high = min(100, 10 * math.ceil(max(*values, reference) * 10 + .35))
    if high - low < 30:
        low = max(0, low - 10)
        high = min(100, low + 30)
        low = high - 30
    return low, high


def _panel(fig, title, scores, left, top, scale):
    low, high = scale
    width, height = 433, 180

    def x(layer):
        return left + width * (layer - 1) / 27

    def y(percent):
        return top + height * (high - percent) / (high - low)

    fig.text(left, top - 22, title, 19, INK, "start", 700)
    for tick in range(low, high + 1, 10):
        if high - low > 60 and tick % 20 and tick not in (low, high, 50):
            continue
        fig.line(left, y(tick), left + width, y(tick), MUTED if tick == 50 else GRID,
                 1.4 if tick == 50 else 1, tick == 50)
        fig.text(left - 12, y(tick) + 5, f"{tick}%", 14, MUTED, "end", 600 if tick == 50 else 400)
    for layer in (1, 5, 10, 15, 20, 25, 28):
        fig.line(x(layer), top + height, x(layer), top + height + 5, "#b1c2d3")
        fig.text(x(layer), top + height + 23, layer, 14, MUTED)
    fig.box(left - 7, top + height + 35, width + 14, 34, "#eaf0f7", 7)
    fig.text(left + 5, top + height + 58, "Layer 28", 15, INK, "start", 700)
    for offset, (style, (label, color)) in zip((124, 242, 357), STYLES.items()):
        points = [(n, scores[style, n]) for n in range(1, 29)]
        coords = " ".join(f"{x(n):.2f},{y(100 * value):.2f}" for n, value in points)
        fig.elements.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.3" '
                            'fill="none" stroke-linejoin="round" stroke-linecap="round"/>')
        for n, value in points:
            if n == 1 or n % 3 == 1:
                fig.point(x(n), y(100 * value), style, f"{label} · layer {n} · {value:.1%}")
        fig.point(left + offset, top + height + 52, style)
        fig.text(left + offset + 13, top + height + 58, f"{scores[style, 28]:.1%}",
                 16, color, "start", 700)


def draw_probes(folder: Path):
    """Draw the 28-layer profile for each method, prompt and wording combination."""
    methods = {"transfer": "Transfer", "refit": "Refit"}
    conditions = {"baseline": "Original prompt", "instruction": "With instruction"}
    panels = {(m, c): {} for m in methods for c in conditions}
    with (folder / "probes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            panel = (row["method"], row["condition"])
            key = (row["style"], int(row["layer"]))
            if panel not in panels or key[0] not in STYLES or not 1 <= key[1] <= 28:
                raise ValueError(f"Unknown probe series or layer {panel} {key}")
            if key in panels[panel]:
                raise ValueError(f"Duplicate probe result {panel} {key}")
            panels[panel][key] = _score(row)
    if any(len(data) != len(STYLES) * 28 for data in panels.values()):
        raise ValueError("Expected 28 scores per wording, training method and prompt")
    scale = _scale([s for p in panels.values() for s in p.values()], .5)
    fig = Chart("Clarification probes across three wordings",
                "Balanced accuracy across 28 layers for direct wording, synonyms and keyword lures. "
                "Rows compare transfer and refitting. Columns compare the original and instructed prompts.",
                "v0.5", 758)
    for x, (style, (label, color)) in zip((43, 175, 332), STYLES.items()):
        fig.line(x - 14, 72, x + 14, 72, color, 2.4)
        fig.point(x, 72, style)
        fig.text(x + 23, 78, label, 16, INK, "start")
    fig.line(495, 72, 529, 72, MUTED, 1.5, True)
    fig.text(542, 78, "50% reference", 16, INK, "start")
    fig.text(WIDTH - 28, 78, "Balanced accuracy", 16, MUTED, "end", 600)
    fig.line(28, 95, WIDTH - 28, 95)
    for top, (m, method) in zip((154, 459), methods.items()):
        for left, (c, cond) in zip((76, 609), conditions.items()):
            _panel(fig, f"{method}  /  {cond}", panels[m, c], left, top, scale)
    fig.text(WIDTH / 2, 740, "Transformer layer", 16, MUTED, weight=600)
    (folder / "probes.svg").write_text(fig.svg(), encoding="utf-8")


def draw_interventions(folder: Path):
    """Compare correctness changes relative to the unmodified run, pooling all styles."""
    records = {}
    with (folder / "interventions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["style"] != "all":
                continue
            method = row["method"]
            if method in records or method not in ARMS:
                raise ValueError(f"Unexpected or duplicate intervention {method}")
            gains, losses = int(row["gains"]), int(row["losses"])
            if min(gains, losses) < 0:
                raise ValueError("Gains and losses must be nonnegative counts")
            records[method] = (_score(row), gains, losses)
    if records.keys() != ARMS.keys():
        raise ValueError("Expected one pooled result for each of seven intervention conditions")
    base = records["base"][0]
    low, high = _scale([s for s, _, _ in records.values()], base)
    peak = max(1, max(max(gains, losses) for _, gains, losses in records.values()))

    def x(percent):
        return 250 + 310 * (percent - low) / (high - low)

    fig = Chart("Layer 18 · Steering and ablation",
                "Balanced accuracy and counts of corrected and newly incorrect decisions, relative to "
                "the unmodified model. The three styles are pooled.", "v0.6", 565)
    fig.line(30, 71, 64, 71, MUTED, 1.6, True)
    fig.text(77, 77, f"No intervention  {base:.1%}", 16, INK, "start")
    fig.text(WIDTH - 28, 77, "All wordings combined", 16, MUTED, "end", 600)
    fig.line(28, 94, WIDTH - 28, 94)
    fig.text(28, 125, "Condition", 17, INK, "start", 700)
    fig.text(250, 125, "Balanced accuracy", 17, INK, "start", 700)
    for left, title, color in ((697, "Corrected", ANSWER), (888, "New errors", CLARIFY)):
        fig.text(left, 125, title, 17, color, "start", 700)
    for i in (0, 2, 4, 6):
        fig.box(20, 165 + i * 48, WIDTH - 40, 44, "#edf2f7", 7)
    for tick in range(low, high + 1, 10):
        if high - low > 60 and tick % 20 and tick not in (low, high):
            continue
        fig.text(x(tick), 153, f"{tick}%", 14, MUTED)
        fig.line(x(tick), 162, x(tick), 498, GRID)
    fig.line(x(base * 100), 162, x(base * 100), 498, MUTED, 1.5, True)
    for i, (method, label) in enumerate(ARMS.items()):
        score, gains, losses = records[method]
        y = 187 + i * 48
        color = BLUE if method in ("plus", "minus", "ablate") else MUTED
        fig.text(28, y + 6, label, 16, INK, "start", 600)
        fig.line(x(base * 100), y, x(score * 100), y, color, 3.2)
        fig.mark(x(score * 100), y, "baseline", color, label, 5.7)
        fig.text(650, y + 6, f"{score:.1%}", 17, color, "end", 700)
        for left, count, fill in ((697, gains, ANSWER), (888, losses, CLARIFY)):
            fig.box(left, y - 6, 111, 12, "#dce5ef")
            if count:
                fig.box(left, y - 6, 111 * count / peak, 12, fill)
            fig.text(left + 157, y + 6, count, 17, fill, "end", 700)
    fig.line(28, 512, WIDTH - 28, 512)
    fig.text(28, 542, "Changes count individual decisions against the unmodified model. "
             "Both count columns use the same scale.", 15, MUTED, "start")
    (folder / "interventions.svg").write_text(fig.svg(), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v0.5", "v0.6"))
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    draw = draw_probes if args.version == "v0.5" else draw_interventions
    draw(args.folder or Path(__file__).resolve().parent / "results" / args.version)
