"""Draw the v0.4 equal-token probe results from the score tables using the standard library."""

import argparse
import csv
import math
from pathlib import Path

from representation_charts import ANSWER, CLARIFY, GRID, INK, MUTED, PROMPTS, WIDTH, Figure


class StudyFigure(Figure):
    """Reuse the v0.3 drawing primitives with the current study's header."""

    def __init__(self, title, description, height):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img">',
            f"<title>{title} · Qwen2.5 1.5B</title>",
            f"<desc>{description}</desc>",
            f'<rect width="{WIDTH}" height="{height}" rx="14" fill="#f8fafc"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(28, 39, title, 25, INK, "start", 700)
        self.text(WIDTH - 28, 37, "Qwen2.5 1.5B  /  LLM Clarify v0.4", 15, MUTED, "end", 600)


class ProbeFigure(StudyFigure):
    def __init__(self):
        super().__init__("Clarification probes on equal-token pairs",
                         "Two 28-layer curves per panel compare original and instructed prompts. "
                         "Left, balanced accuracy. Right, the fraction of pairs with both decisions correct. "
                         "A length-only rule scores 50% and 0% respectively. The axes use different ranges.", 548)
        for x, (cond, (label, color)) in zip((40, 182), PROMPTS.items()):
            self.line(x - 12, 68, x + 12, 68, color, 2.5)
            self.mark(x, 68, cond, color, radius=5)
            self.text(x + 22, 74, label, 16, INK, "start")
        self.line(392, 68, 424, 68, CLARIFY, 1.8, True)
        self.text(435, 74, "Length only", 16, INK, "start")
        self.text(WIDTH - 28, 74, "Layer 28 was selected before evaluation", 15, MUTED, "end")
        self.line(28, 91, WIDTH - 28, 91)


def scale(values, reference):
    """Include the reference and leave a margin around the data, in percentage points."""
    low = max(0, 10 * math.floor(min(*values, reference) * 10 - 0.3))
    high = min(100, 10 * math.ceil(max(*values, reference) * 10 + 0.3))
    if high - low < 30:
        high = min(100, low + 30)
    step = 10 if high - low <= 60 else 20
    return low, high, step


def panel(fig, series, left, title, subtitle, reference):
    top, width, height = 177, 433, 217
    low, high, step = scale([v for values in series.values() for v in values], reference)

    def x(layer):
        return left + width * (layer - 1) / 27

    def y(value):
        return top + height * (high - value * 100) / (high - low)

    fig.text(left, 124, title, 20, INK, "start", 700)
    fig.text(left, 149, subtitle, 15, MUTED, "start")
    fig.elements.append(f'<rect x="{x(28)-8}" y="{top}" width="16" height="{height}" fill="#e0e9f5"/>')
    for tick in range(low, high + 1, step):
        pos = y(tick / 100)
        fig.line(left, pos, left + width, pos, GRID)
        if tick != reference * 100:
            fig.text(left - 12, pos + 5, f"{tick}%", 14, MUTED, "end")
    fig.line(left, y(reference), left + width, y(reference), CLARIFY, 1.8, True)
    fig.text(left - 12, y(reference) + 5, f"{reference:.0%}", 14, CLARIFY, "end", 700)
    for layer in (1, 5, 10, 15, 20, 25, 28):
        fig.line(x(layer), top + height, x(layer), top + height + 6, "#b1c2d3")
        fig.text(x(layer), top + height + 24, layer, 14, INK if layer == 28 else MUTED,
                 weight=700 if layer == 28 else 400)
    fig.text(left + width / 2, 444, "Transformer layer", 16, MUTED, weight=600)

    fig.elements.append(f'<rect x="{left-8}" y="461" width="{width+16}" height="42" rx="8" fill="#eaf0f7"/>')
    fig.text(left + 5, 488, "Layer 28", 16, INK, "start", 700)
    for offset, (condition, (label, color)) in zip((100, 251), PROMPTS.items()):
        points = list(enumerate(series[condition], 1))
        coords = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in points)
        fig.elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                            'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in points:
            fig.mark(x(i), y(v), condition, color, f"{label} · layer {i} · {v:.1%}", 5 if i == 28 else 3.5)
        fig.mark(left + offset, 482, condition, color, radius=4.5)
        fig.text(left + offset + 12, 488, f"{label}  {series[condition][-1]:.1%}", 15, color, "start", 600)


def paired_scores(folder):
    """Group held-out scores by question, independently of the order of the supplied facts."""
    pairs = {cond: {} for cond in PROMPTS}
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] != "matched" or row["layer"] != "28":
                continue
            question = row["id"].rsplit("-", 1)[0]
            pair = pairs[row["condition"]].setdefault(question, {})
            actual, value = int(row["actual"]), float(row["score"])
            if actual in pair or not math.isfinite(value):
                raise ValueError(f"Invalid layer 28 predictions for {question}")
            pair[actual] = value
    for subset in pairs.values():
        if (len(subset) != 80 or subset.keys() != pairs["baseline"].keys()
                or any(set(pair) != {0, 1} for pair in subset.values())):
            raise ValueError("Expected the same 80 complete layer 28 pairs per condition")
    return pairs


def draw_pairs(folder):
    """One vertical segment per question, with one point for each supplied fact."""
    pairs = paired_scores(folder)
    fig = StudyFigure("Layer 28 · Ranking and the zero threshold",
                      "Each vertical line joins a pair of probe scores. Correct ranking puts the diamond "
                      "above the circle. Both decisions are correct when the circle falls below zero and "
                      "the diamond reaches or exceeds zero.", 690)
    for x, (cond, (_, color)), label in zip((35, 235), PROMPTS.items(), ("Answerable", "Needs clarification")):
        fig.mark(x, 69, cond, color, radius=5)
        fig.text(x + 14, 74, label, 16, INK, "start")
    fig.line(486, 60, 486, 78, ANSWER, 4)
    fig.text(501, 74, "Both decisions correct", 16, INK, "start")
    fig.line(787, 68, 819, 68, CLARIFY, 1.8, True)
    fig.text(831, 74, "Decision threshold at 0", 16, INK, "start")
    fig.line(28, 91, WIDTH - 28, 91)
    for top, (cond, (label, _)) in zip((149, 410), PROMPTS.items()):
        items = sorted(pairs[cond].items(), key=lambda item: (sum(item[1].values()), item[0]))
        higher = sum(p[1] > p[0] for _, p in items)
        correct = sum(p[0] < 0 <= p[1] for _, p in items)
        fig.text(28, top - 22, label, 20, INK, "start", 700)
        fig.text(340, top - 22, f"Diamond above circle   {higher}/{len(items)}", 16, INK, "start", 600)
        fig.text(WIDTH - 28, top - 22, f"Both decisions correct   {correct}/{len(items)}", 16, ANSWER, "end", 700)

        # Each panel has its own symmetric limits, with positive scores above the threshold.
        peak = max(abs(v) for _, pair in items for v in pair.values())
        limit = max(0.1, math.ceil(peak * 1.05 * 10) / 10)
        mid = top + 97

        def y(value):
            return mid - 97 * value / limit

        for level in (-limit, -limit / 2, 0, limit / 2, limit):
            color = CLARIFY if level == 0 else MUTED
            fig.text(68, y(level) + 5, f"{level:g}", 14, color, "end")
            fig.line(80, y(level), WIDTH - 28, y(level), CLARIFY if level == 0 else GRID,
                     1.8 if level == 0 else 1, level == 0)
        for i, (qid, pair) in enumerate(items):
            x = 80 + (i + 0.5) * (WIDTH - 108) / len(items)
            success = pair[0] < 0 <= pair[1]
            fig.line(x, y(pair[0]), x, y(pair[1]), ANSWER if success else "#9aaec3", 3 if success else 2)
            for target, (shape, (_, color)) in enumerate(PROMPTS.items()):
                variant = "Needs clarification" if target else "Answerable"
                fig.mark(x, y(pair[target]), shape, color, f"{qid} · {variant} · {pair[target]:.5f}", 3.8)
    fig.line(28, 625, WIDTH - 28, 625)
    fig.text(28, 650, "Each line joins two versions of one question. Scores at or above zero predict a need for clarification.",
             16, INK, "start")
    fig.text(28, 674, "Pairs are sorted by mean score within each panel. Vertical scales differ. Scores are uncalibrated.",
             15, MUTED, "start")
    (folder / "pairs.svg").write_text(fig.svg(), encoding="utf-8")


def render(folder: Path):
    """Validate one score per condition and layer, then write the chart next to the table."""
    with (folder / "probes.csv").open(encoding="utf-8", newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda r: int(r["layer"]))
    if len(rows) != 56:
        raise ValueError("Expected 28 layers for each of two conditions")
    fig = ProbeFigure()
    for key, left, title, subtitle, reference in (
        ("balanced_accuracy", 75, "Balanced accuracy", "Mean recall across the two decisions", 0.5),
        ("pair_accuracy", 610, "Both decisions correct", "Share of pairs with both variants classified correctly", 0.0),
    ):
        series = {}
        for condition in PROMPTS:
            subset = [r for r in rows if r["condition"] == condition]
            values = [float(r[key]) for r in subset]
            if [int(r["layer"]) for r in subset] != list(range(1, 29)) or any(not 0 <= v <= 1 for v in values):
                raise ValueError(f"Invalid {key} series for {condition}")
            series[condition] = values
        panel(fig, series, left, title, subtitle, reference)
    fig.text(28, 531, "Each pair asks the same question with equal token counts. Only one variant needs clarification.",
             15, MUTED, "start")
    fig.text(WIDTH - 28, 531, "Axes differ in scale.", 15, MUTED, "end")
    (folder / "probes.svg").write_text(fig.svg(), encoding="utf-8")
    draw_pairs(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "results" / "v0.4")
    render(parser.parse_args().folder)
