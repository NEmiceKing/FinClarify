"""Inspect two saved predictions on a v0.4 question without NumPy or model weights."""

import argparse
import csv

from matched_cases import DATA, RESULTS, verify
from protocol import variants
from score import CONDITIONS, read_jsonl


def inspect(pair, condition="baseline", layer=28):
    verify()
    with (RESULTS / "lengths.csv").open(encoding="utf-8", newline="") as file:
        info = next((r for r in csv.DictReader(file)
                     if r["pair"] == pair and r["condition"] == condition), None)
    if info is None:
        raise ValueError("Unknown pair. See results/v0.4/lengths.csv for available IDs.")
    prompts = {r["id"]: r["prompt"] for r in read_jsonl(DATA / "prompts.jsonl")}
    refs = {r["id"]: r["reference"] for r in read_jsonl(DATA / "key.jsonl")}
    ids = [info["answer_id"], info["clarify_id"]]
    with (RESULTS / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = {(r["id"], r["method"]): r for r in csv.DictReader(file)
                if r["id"] in ids and r["condition"] == condition and r["layer"] in ("", str(layer))}
    lines = [f"{pair} · {condition} · layer {layer} · full input tokens "
             f"{info['answer_tokens']} / {info['clarify_tokens']}"]
    for i, qid in enumerate(ids):
        lines.extend(["", variants(prompts[qid])[condition],
                      f"Reference  {('answer', 'clarify')[i]} · {refs[qid]}"])
        for method in ("matched", "transfer", "tokens", "overlap"):
            if (qid, method) in rows:
                row = rows[qid, method]
                decision = ("answer", "clarify")[int(row["predicted"])]
                lines.append(f"{method:10s} {float(row['score']):+.6f}  {decision}")
    answer, missing = [rows[qid, "matched"] for qid in ids]
    ordered = float(missing["score"]) > float(answer["score"])
    correct = all(r["predicted"] == r["actual"] for r in (answer, missing))
    lines.extend(["", f"Matched probe · missing fact scored higher? {ordered}"
                      f" · both correct at threshold 0? {correct}"])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", nargs="?", default="shares-zh-q1")
    parser.add_argument("--condition", choices=CONDITIONS, default="baseline")
    parser.add_argument("--layer", type=int, choices=range(1, 29), default=28)
    args = parser.parse_args()
    try:
        print(inspect(args.pair, args.condition, args.layer))
    except ValueError as exc:
        parser.error(str(exc))
