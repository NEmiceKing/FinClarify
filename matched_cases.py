"""Generate a crossed, bilingual matched-fact benchmark. No model or labels in prompts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from protocol import ROOT, sha256, variants

DATA = ROOT / "data" / "v0.4"
RESULTS = ROOT / "results" / "v0.4"
ADAPTED = {"shares", "duration", "dividend", "fee", "fx"}


def cases():
    return json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))


def build():
    prompts, key = [], []
    for case in cases():
        for lang in ("en", "zh"):
            context, a, b, qa, qb = case[lang]
            for q, question in enumerate((qa, qb)):
                for f, fact in enumerate((a, b)):
                    qid = f"{case['id']}-{lang}-q{q+1}-f{f+1}"
                    message = (" " if lang == "en" else "").join((context, fact, question))
                    prompts.append({"id": qid, "prompt": message})
                    key.append({"id": qid, "expected": "answer" if q == f else "clarify",
                                "reference": case["answers" if q == f else "needed"][q]})
    if len(prompts) != 160 or len({p["prompt"] for p in prompts}) != len(prompts):
        raise ValueError("Expected 160 distinct questions with supplied facts")
    return prompts, key


def encoded(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()


def inputs():
    for line in (DATA / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for condition, message in variants(row["prompt"]).items():
            yield row["id"], condition, message


def validate_lengths(manifest):
    """Check every full chat input, including its assistant prefix, in both conditions."""
    pairs = defaultdict(list)
    bins = defaultdict(Counter)
    if len(manifest) != 320:
        raise ValueError("Incomplete token manifest")
    for i, (r, (qid, cond, _)) in enumerate(zip(manifest, inputs(), strict=True)):
        if (r["id"], r["condition"], int(r["index"]), int(r["final_token"])) != (qid, cond, i, 198):
            raise ValueError(f"Unexpected row {i} in token manifest")
        scenario, lang, q, f = qid.split("-")
        length = int(r["tokens"])
        pairs[scenario, lang, q, cond].append(length)
        bins[scenario, lang, cond, length][q[1] != f[1]] += 1
    for pair, lengths in pairs.items():
        if len(lengths) != 2 or lengths[0] != lengths[1]:
            raise ValueError(f"Unmatched token lengths at {pair}: {lengths}")
    if len(pairs) != 160 or any(c[0] != c[1] for c in bins.values()):
        raise ValueError("Labels unbalanced within length bins")
    return pairs


def hashes():
    paths = [DATA / name for name in ("scenarios.json", "prompts.jsonl", "key.jsonl")]
    paths += [RESULTS / "PROTOCOL.md", ROOT / "protocol.py", ROOT / "extract_states.py",
              ROOT / "analyze_states.py", ROOT / "results" / "v0.3" / "hidden.npy"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def verify():
    frozen = json.loads((RESULTS / "frozen.json").read_text(encoding="utf-8"))
    if hashes() != frozen:
        raise ValueError("Frozen study inputs or protocol changed")
    for file, records in zip(("prompts.jsonl", "key.jsonl"), build(), strict=True):
        if encoded(records) != (DATA / file).read_bytes():
            raise ValueError(f"Generated {file} differs from the released dataset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "matched-data")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for file, records in zip(("prompts.jsonl", "key.jsonl"), build(), strict=True):
        (args.output / file).write_bytes(encoded(records))
        print(f"{len(records)} records in {args.output / file}")
