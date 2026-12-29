"""Recompute paired outcomes from saved responses and a separate review sheet."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from protocol import (BUDGET, CONDITIONS as PROMPT_TEMPLATES, CONTEXT, INSTRUCTIONS,
                      MODEL, RETRY_BUDGET, REVISION, SEED, WEIGHTS_SHA256, sha256)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONDITIONS = ("baseline", "instruction")
MODELS = {"v0.1": "Qwen3 8B · paired pilot", "v0.2": "Qwen2.5 1.5B · fixed benchmark"}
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


def result_dir(version):
    if version not in MODELS:
        raise ValueError(f"Unknown experiment version {version}")
    return RESULTS if version == "v0.1" else RESULTS / version


def check_protocol(meta, raw):
    """Reject an incompatible run before joining new answers to the frozen rubric."""
    frozen = json.loads((result_dir("v0.2") / "frozen.json").read_text(encoding="utf-8"))
    for path, digest in frozen.items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Frozen file changed: {path}")
    if (meta["revision"] != REVISION or meta["model"] != MODEL or
            meta["snapshot_sha256"]["model.safetensors"] != WEIGHTS_SHA256):
        raise ValueError("Unexpected checkpoint")
    gen = meta["generation"]
    if (gen["do_sample"] or gen["num_beams"] != 1 or gen["max_new_tokens"] != BUDGET or
            meta["conditions"] != PROMPT_TEMPLATES or gen["repetition_penalty"] != 1.0 or
            meta["instructions"] != INSTRUCTIONS or meta["context_limit"] != CONTEXT or
            meta["seed"] != SEED or meta["cutoff_retry_budget"] != RETRY_BUDGET):
        raise ValueError("Unexpected inference settings")
    order = [(p["id"], c) for p in read_jsonl(ROOT / "prompts.jsonl") for c in CONDITIONS]
    if [(row["id"], row["condition"]) for row in raw] != order:
        raise ValueError("Unexpected prompt or condition order")
    for row in raw:
        if row["input_tokens"] + BUDGET > CONTEXT or row["new_tokens"] > BUDGET:
            raise ValueError("Token budget exceeded")
        if row["truncated"] and row["new_tokens"] != BUDGET:
            raise ValueError("Premature cutoff")


def load(version="v0.1"):
    folder = result_dir(version)
    stem = "qwen3" if version == "v0.1" else "qwen25"
    meta = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    data = (ROOT / "prompts.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["prompts_sha256"]:
        raise ValueError("The prompt file changed after inference")
    keys = read_jsonl(ROOT / "key.jsonl")
    if meta["prompt_count"] != len(keys):
        raise ValueError("Unexpected prompt count")
    with (folder / "review.csv").open(encoding="utf-8", newline="") as file:
        reviews = list(csv.DictReader(file))
    raw = read_jsonl(folder / f"{stem}.jsonl")
    if version == "v0.2":
        check_protocol(meta, raw)
    return validate(keys, reviews, raw)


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


def transitions(rows):
    """Compare the decision on each question, preserving pairing across conditions."""
    buckets = {"both": [], "improved": [], "regressed": [], "neither": []}
    for i, row in rows.items():
        before, after = (row[c] in PASS for c in CONDITIONS)
        if before == after:
            buckets["both" if before else "neither"].append(i)
        else:
            buckets["improved" if after else "regressed"].append(i)
    return buckets


def table(rows, outputs, version="v0.1"):
    left, right = (metrics(rows, outputs, c) for c in CONDITIONS)

    def fmt(value):
        return f"{value[0]}/{value[1]}" if isinstance(value, tuple) else str(value)

    lines = [f"| {MODELS[version]} | Original | With instruction |", "| --- | ---: | ---: |"]
    lines.extend(f"| {name} | {fmt(left[name])} | {fmt(right[name])} |" for name in left)
    return "\n".join(lines)


def extended_scores(version="v0.1"):
    """Replace only capped replies and verify the original text prefixes."""
    folder = result_dir(version)
    rows, raw = load(version)
    followups = read_jsonl(folder / "extended.jsonl")
    with (folder / "extended-review.csv").open(encoding="utf-8", newline="") as file:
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
        if version == "v0.2" and (reply["input_tokens"] != first["input_tokens"] or
                                   reply["input_tokens"] + RETRY_BUDGET > CONTEXT):
            raise ValueError(f"Input changed or context exceeded on {i}/{c}")
        if not first["new_tokens"] < reply["new_tokens"] <= RETRY_BUDGET:
            raise ValueError(f"Unexpected follow-up length on {i}/{c}")
        rows[i][c] = reviewed[i, c]
        raw[i, c] = reply
    validate(read_jsonl(ROOT / "key.jsonl"), list(rows.values()), list(raw.values()))
    return rows, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=MODELS, default="v0.1")
    version = parser.parse_args().version
    for name, fetch in (("Primary", load), ("With cutoffs retried at 512 tokens", extended_scores)):
        rows, raw = fetch(version)
        print(name)
        print(table(rows, raw, version))
        print("Matched questions:", {k: len(ids) for k, ids in transitions(rows).items()}, "\n")
