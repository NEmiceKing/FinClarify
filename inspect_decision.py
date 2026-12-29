"""Show one v0.5 readout and the two v0.6 option orders from the saved data."""

import argparse

from challenge import DATA, V5, V6, table, verify
from score import read_jsonl


def inspect(qid):
    verify()
    prompts = {p["id"]: p["prompt"] for p in read_jsonl(DATA / "prompts.jsonl")}
    references = {p["id"]: p for p in read_jsonl(DATA / "key.jsonl")}
    if qid not in prompts:
        raise ValueError("Unknown example. See data/v0.5/prompts.jsonl for IDs.")
    key = references[qid]
    lines = [qid, prompts[qid], f"Reference  {key['expected']} · {key['reference']}",
             "", "v0.5 · layer 28 transfer probe · original prompt format"]
    for r in table(V5 / "predictions.csv"):
        if r["id"] == qid and r["method"] == "transfer" and r["layer"] == "28":
            decision = ("answer", "clarify")[int(r["predicted"])]
            lines.append(f"{r['condition']:14} {float(r['score']):+8.4f}  {decision}")
    lines += ["", "v0.6 · Qwen A/B decision · positive margins favor clarification",
              "Method         Answer=A   Answer=B       Mean   Decision"]
    for r in table(V6 / "predictions.csv"):
        if r["id"] != qid:
            continue
        decision = ("answer", "clarify")[int(r["predicted"])]
        lines.append(f"{r['method']:14} {float(r['answer_A']):+8.4f}   {float(r['answer_B']):+8.4f}   "
                     f"{float(r['score']):+8.4f}   {decision}")
    lines.append("The tasks use different prompts and score scales. Zero counts as clarify.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", default="parking-zh-lure-q1-f1")
    args = parser.parse_args()
    try:
        print(inspect(args.id))
    except ValueError as exc:
        parser.error(str(exc))
