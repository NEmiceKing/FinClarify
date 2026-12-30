"""Build the locked v0.7 free-response evaluation set."""

import argparse
import json
from pathlib import Path

from challenge import DATA as PREVIOUS, V6
from matched_cases import encoded
from protocol import ROOT, sha256
from score import read_jsonl

DATA = ROOT / "data" / "v0.7"
RESULTS = ROOT / "results" / "v0.7"
ARMS = ("base", "plus", "ablate", "random_plus")
BRANCHES = ARMS + ("noop",)


def build():
    prompts, key = [], []
    fresh = json.loads((DATA / "fresh.json").read_text(encoding="utf-8"))
    for s in fresh:
        for lang in ("en", "zh"):
            context, a, b, q = s[lang]
            for idx, fact in enumerate((a, b), 1):
                qid = f"{s['id']}-{lang}-fresh-q1-f{idx}"
                text = (" " if lang == "en" else "").join((context, fact, q))
                prompts.append(dict(id=qid, prompt=text))
                needed = s["needed_zh" if lang == "zh" else "needed"]
                key.append(dict(id=qid, expected="answer" if idx == 1 else "clarify",
                                reference=s["answer"] if idx == 1 else needed))
    previous = read_jsonl(PREVIOUS / "prompts.jsonl")
    labels = {r["id"]: r for r in read_jsonl(PREVIOUS / "key.jsonl")}
    topics = list(dict.fromkeys(r["id"].split("-")[0] for r in previous))
    if len(prompts) != 32 or {s["id"] for s in fresh} & set(topics):
        raise ValueError("Need eight new topics")
    for row in previous:
        if row["id"].split("-")[0] in topics[:6] and "-q1-" in row["id"]:
            prompts.append(row)
            key.append(labels[row["id"]])
    if len(prompts) != 104 or len({r["id"] for r in prompts}) != 104:
        raise ValueError("Expected 104 unique IDs")
    return prompts, key


def hashes():
    paths = [DATA / f for f in ("fresh.json", "prompts.jsonl", "key.jsonl")]
    paths += [RESULTS / "PROTOCOL.md", ROOT / "REVIEW.md", ROOT / "protocol.py",
              ROOT / "intervene.py", V6 / "calibration.csv", V6 / "calibration.npy",
              ROOT / "results/v0.4/hidden.npy", ROOT / "analyze_states.py"]
    return {str(f.relative_to(ROOT)): sha256(f) for f in paths}


def verify():
    if hashes() != json.loads((RESULTS / "frozen.json").read_text(encoding="utf-8")):
        raise ValueError("Frozen inputs, calibration or protocol changed")
    for name, rows in zip(("prompts.jsonl", "key.jsonl"), build(), strict=True):
        if (DATA / name).read_bytes() != encoded(rows):
            raise ValueError("Dataset changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "free-data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for file, records in zip(("prompts.jsonl", "key.jsonl"), build(), strict=True):
        (args.output / file).write_bytes(encoded(records))
        print(len(records), file)
