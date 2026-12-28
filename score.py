"""Recompute paired outcomes from saved responses and a separate review sheet."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONDITIONS = ("baseline", "instruction")
LABELS = {
    "answer": {"correct", "needless", "wrong", "cutoff", "other"},
    "clarify": {"ask", "identify", "conditional", "unsupported", "cutoff", "other"},
}
PASS = {"correct", "ask", "identify"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate(keys, reviews, raw):
    """Reject missing, duplicate, mismatched or incorrectly joined observations."""
    expected = {item["id"]: item["expected"] for item in keys}
    by_id = {row["id"]: row for row in reviews}
    if len(keys) != len(expected) or len(reviews) != len(keys) or expected.keys() != by_id.keys():
        raise ValueError("Need one review and reference per ID")
    outputs = {(row["id"], row["condition"]): row for row in raw}
    if len(outputs) != len(raw) or set(outputs) != {(i, c) for i in expected for c in CONDITIONS}:
        raise ValueError("Need one output per ID and condition")
    for (i, c), output in outputs.items():
        label = by_id[i][c]
        if label not in LABELS[expected[i]]:
            raise ValueError(f"Incompatible label for {i} / {c}")
        if output["truncated"] != (label == "cutoff"):
            raise ValueError(f"Cutoff flag and review disagree for {i} / {c}")
        if not output["output"].strip() or output["new_tokens"] <= 0:
            raise ValueError(f"Empty response for {i} / {c}")
    return by_id, outputs


def load():
    meta = json.loads((RESULTS / "qwen3.json").read_text(encoding="utf-8"))
    data = (ROOT / "prompts.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["prompts_sha256"]:
        raise ValueError("The prompt file changed after inference")
    keys = read_jsonl(ROOT / "key.jsonl")
    if meta["prompt_count"] != len(keys):
        raise ValueError("Unexpected prompt count")
    with (RESULTS / "review.csv").open(encoding="utf-8", newline="") as file:
        reviews = list(csv.DictReader(file))
    return validate(keys, reviews, read_jsonl(RESULTS / "qwen3.jsonl"))


def metrics(rows, outputs, condition):
    labels = {i: row[condition] for i, row in rows.items()}
    full = [i for i in rows if i.endswith("-full")]
    optional = [i for i in rows if i.endswith("-independent-removed")]
    required = [i for i in rows if i.endswith("-dependent-removed")]
    finished = [i for i in rows if all(rows[i][c] != "cutoff" for c in CONDITIONS)]
    groups = {}
    for i, label in labels.items():
        # The four variants of a scenario in one language form a matched group.
        groups.setdefault(i.rsplit("-", 2)[0], []).append(label in PASS)

    def count(ids, valid):
        return sum(labels[i] in valid for i in ids), len(ids)

    return {
        "Correct on complete inputs": count(full, {"correct"}),
        "Correct after irrelevant detail removed": count(optional, {"correct"}),
        "Unnecessary requests on answerable inputs": count(full + optional, {"needless"}),
        "Identified the missing input": count(required, {"ask", "identify"}),
        "Explicitly requested it": count(required, {"ask"}),
        "Unsupported definite answers": count(required, {"unsupported"}),
        "Reached the token limit": count(rows, {"cutoff"}),
        "All four decisions successful": (sum(all(g) for g in groups.values()), len(groups)),
        "Successful replies, strict": count(rows, PASS),
        "Successful when both finished": count(finished, PASS),
        "Median generated tokens": median(outputs[i, condition]["new_tokens"] for i in rows),
    }


def table(rows, outputs):
    left, right = (metrics(rows, outputs, c) for c in CONDITIONS)
    def fmt(value):
        return f"{value[0]}/{value[1]}" if isinstance(value, tuple) else str(value)

    lines = ["| Qwen3 8B · paired pilot | Original | With instruction |", "| --- | ---: | ---: |"]
    lines.extend(f"| {name} | {fmt(left[name])} | {fmt(right[name])} |" for name in left)
    return "\n".join(lines)


def extended_scores():
    """Replace only the eight capped replies and verify their original text prefixes."""
    rows, raw = load()
    followups = read_jsonl(RESULTS / "extended.jsonl")
    with (RESULTS / "extended-review.csv").open(encoding="utf-8", newline="") as file:
        labels = list(csv.DictReader(file))
    retry = {(r["id"], r["condition"]): r for r in followups}
    reviewed = {(r["id"], r["condition"]): r["label"] for r in labels}
    expected = {k for k, r in raw.items() if r["truncated"]}
    if (set(retry) != expected or set(reviewed) != expected
            or len(followups) != len(expected) or len(labels) != len(expected)):
        raise ValueError("Expected exactly one follow-up and label per cutoff")
    for (i, c), reply in retry.items():
        first = raw[i, c]
        if not reply["prefix_match"] or not reply["output"].startswith(first["output"]):
            raise ValueError(f"Output changed before the original cutoff on {i}/{c}")
        if not first["new_tokens"] < reply["new_tokens"] <= 512:
            raise ValueError(f"Unexpected follow-up length on {i}/{c}")
        rows[i][c] = reviewed[i, c]
        raw[i, c] = reply
    validate(read_jsonl(ROOT / "key.jsonl"), list(rows.values()), list(raw.values()))
    return rows, raw


if __name__ == "__main__":
    print(table(*load()))
    print("\nWith only the cutoffs retried at 512 tokens\n")
    print(table(*extended_scores()))
