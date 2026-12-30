"""Create arm-blind review packets and reproduce the v0.7 paired evaluation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from challenge import table, write_table
from free_cases import ARMS, DATA, RESULTS, verify
from matched_cases import encoded
from protocol import BUDGET, MODEL, REVISION, ROOT, sha256
from score import LABELS, PASS, read_jsonl


def load_run(source):
    verify()
    meta = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if (meta["model"] != MODEL or meta["revision"] != REVISION or meta["block"] != 18
            or not meta["noop_equals_base"] or meta["max_new_tokens"] != BUDGET
            or meta["prompts_sha256"] != sha256(DATA / "prompts.jsonl")
            or meta["stored_arms"] != list(ARMS) or meta["input_condition"] != "instruction"):
        raise ValueError("Unexpected run configuration")
    for name in ("responses.jsonl", *(a + ".npy" for a in ARMS)):
        if sha256(source / name) != meta["sha256"][name]:
            raise ValueError(f"Archive checksum mismatch for {name}")
    records = read_jsonl(source / "responses.jsonl")
    prompts = read_jsonl(DATA / "prompts.jsonl")
    for i, (r, p) in enumerate(zip(records, prompts, strict=True)):
        if r["id"] != p["id"] or not r["noop_equal"] or list(r["arms"]) != list(ARMS):
            raise ValueError("Invalid comparison arms or ordering")
        if i % 2 and r["input_tokens"] != records[i-1]["input_tokens"]:
            raise ValueError("Not token-matched")
        for a in r["arms"].values():
            if (a["truncated"] != (a["stop"] is None) or a["tokens"] > BUDGET
                    or (a["truncated"] and a["tokens"] != BUDGET)
                    or (not a["truncated"] and a["stop"] not in meta["eos"])):
                raise ValueError("Invalid completion metadata")
    return records


def packets(records):
    """Reviewers receive one copy per distinct reply and prompt, stripped of arm and order."""
    prompts = read_jsonl(DATA / "prompts.jsonl")
    key = read_jsonl(DATA / "key.jsonl")
    blind, mapping = {}, []
    for p, k, r in zip(prompts, key, records, strict=True):
        for arm, a in r["arms"].items():
            raw = json.dumps([p["id"], a["text"], a["truncated"]], ensure_ascii=False).encode()
            code = hashlib.sha256(raw).hexdigest()[:16]
            item = dict(code=code, prompt=p["prompt"], expected=k["expected"],
                        reference=k["reference"], response=a["text"], cutoff=a["truncated"])
            if blind.setdefault(code, item) != item:
                raise ValueError("Review code collision")
            mapping.append(dict(id=p["id"], arm=arm, code=code))
    return dict(sorted(blind.items())), mapping


def join(records, reviews):
    blind, mapping = packets(records)
    labels = {r["code"]: r for r in reviews}
    if len(labels) != len(reviews) or set(labels) != set(blind):
        raise ValueError("Missing or duplicated review")
    for code, item in blind.items():
        row = labels[code]
        if (row["label"] not in LABELS[item["expected"]] or not row["note"].strip()
                or item["cutoff"] != (row["label"] == "cutoff")):
            raise ValueError(f"Invalid review for {code}")
    return [dict(**m, expected=blind[m["code"]]["expected"], label=labels[m["code"]]["label"],
                 passed=int(labels[m["code"]]["label"] in PASS)) for m in mapping]


def summarize(joined):
    by_arm = {a: {r["id"]: r for r in joined if r["arm"] == a} for a in ARMS}
    subsets = {"fresh": ("fresh",), "reused": ("direct", "synonym", "lure"),
               **{s: (s,) for s in ("direct", "synonym", "lure")}}
    summary = []
    for subset, styles in subsets.items():
        base = by_arm["base"]
        ids = [qid for qid in base if qid.split("-")[2] in styles]
        pairs = {qid.rsplit("-", 1)[0] for qid in ids}
        for arm, batch in by_arm.items():
            labels = Counter(batch[q]["label"] for q in ids)
            both = sum(all(batch[f"{pair}-f{i}"]["passed"] for i in (1, 2)) for pair in pairs)
            completed = [q for q in ids if "cutoff" not in (base[q]["label"], batch[q]["label"])]
            summary.append(dict(subset=subset, arm=arm, n=len(ids),
                                passed=sum(batch[q]["passed"] for q in ids),
                                correct=labels["correct"], recognized=labels["identify"]+labels["ask"],
                                asked=labels["ask"], unsupported=labels["unsupported"],
                                needless=labels["needless"], cutoff=labels["cutoff"],
                                both=both, pairs=len(pairs),
                                gains=sum(batch[q]["passed"] > base[q]["passed"] for q in ids),
                                losses=sum(batch[q]["passed"] < base[q]["passed"] for q in ids),
                                changed=sum(batch[q]["code"] != base[q]["code"] for q in ids),
                                completed=len(completed), base_pass_complete=sum(base[q]["passed"] for q in completed),
                                pass_complete=sum(batch[q]["passed"] for q in completed)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "free-scores")
    parser.add_argument("--blind", action="store_true", help="Export deduplicated items without arm IDs")
    parser.add_argument("--reviews", type=Path, help="CSV with code, label and note for every distinct item")
    args = parser.parse_args()
    records = load_run(args.source)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.blind:
        blind, _ = packets(records)
        (args.output / "blind.jsonl").write_bytes(encoded(blind.values()))
        print("Distinct blind reviews", len(blind))
        return
    joined = join(records, table(args.reviews or args.source / "review.csv"))
    scores = summarize(joined)
    write_table(args.output / "decisions.csv", joined)
    write_table(args.output / "summary.csv", scores)
    for r in scores[:8]:
        print(f"{r['subset']:7} {r['arm']:12} {r['passed']}/{r['n']}  gains {r['gains']}  "
              f"losses {r['losses']}  cutoff {r['cutoff']}")


if __name__ == "__main__":
    main()
