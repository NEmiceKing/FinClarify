"""Render a paired experiment matrix for GitHub with the Python standard library."""
import argparse
from score import CONDITIONS, load, result_dir

HEADERS = {"v0.1": ("Qwen3 8B", "Paired pilot", 21),
           "v0.2": ("Qwen2.5 1.5B", "v0.2 benchmark", 18)}
SCENARIOS = {
    "shares": "Shares", "duration": "Duration", "dividend": "Dividend",
    "fee": "Fee", "fx": "FX rate",
}
COLUMNS = [
    ("independent-full", "Full A"), ("independent-removed", "Omit A"),
    ("dependent-full", "Full B"), ("dependent-removed", "Omit B"),
]
# Each mark uses both text and color so red/green discrimination is unnecessary.
PALETTE = {
    "correct": ("#d5efe8", "#09554d", "Value"),
    "ask": ("#0a655d", "white", "Ask"),
    "identify": ("#cfdefc", "#173f83", "Identify"),
    "cutoff": ("#e6e9ef", "#465069", "Cutoff"),
    "needless": ("#ffdfc5", "#833b09", "Unneeded"),
    "unsupported": ("#ffd9df", "#93233e", "Invented"),
    "conditional": ("#fff0bd", "#804c00", "Assumed"),
    "wrong": ("#ffd9df", "#93233e", "Wrong"),
    "other": ("#ffd9df", "#93233e", "Other"),
}


def render(rows, version="v0.1"):
    model, subtitle, font_size = HEADERS[version]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 494" role="img">',
        f'<title>{model} decisions in five scenarios, each in English and Chinese</title>',
        '<rect width="960" height="494" rx="14" fill="#f8fafc"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, content, size=14, color="#172c44", align="middle", weight=500):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{content}</text>')

    text(24, 36, model, font_size, align="start", weight=700)
    text(24, 60, subtitle, 15, align="start")
    for j, title in enumerate(("Original prompt", "With instruction")):
        cx = 363 + j * 389
        text(cx, 36, title, 19, weight=700)
        for k, (_, heading) in enumerate(COLUMNS):
            text(cx + (k - 1.5) * 94, 65, heading, 14)
    for s, (code, name) in enumerate(SCENARIOS.items()):
        top = 80 + s * 70
        text(24, top + 35, name, 16, align="start", weight=600)
        for lang, y in [("en", top), ("zh", top + 31)]:
            text(143, y + 19, lang.upper(), 13, "#596679", weight=600)
            for j, condition in enumerate(CONDITIONS):
                for k, (suffix, _) in enumerate(COLUMNS):
                    key = f"{code}-{lang}-{suffix}"
                    label = rows[key][condition]
                    fill, ink, mark = PALETTE[label]
                    x = 178 + 389 * j + 94 * k
                    svg.append(f'<rect x="{x}" y="{y}" width="88" height="27" rx="4" fill="{fill}"/>')
                    text(x + 44, y + 18, mark, 14, ink, weight=600)
    text(24, 449, "A   The omitted fact is irrelevant. A numeric answer is still possible.", 15, align="start")
    text(24, 474, "B   The omitted fact is required. The model should identify it or ask for it.", 15, align="start")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=HEADERS, default="v0.1",
                        help="v0.1 Qwen3 8B (default) or v0.2 Qwen2.5 1.5B")
    version = parser.parse_args().version
    rows, _ = load(version)
    (result_dir(version) / "paired.svg").write_text(render(rows, version), encoding="utf-8")
