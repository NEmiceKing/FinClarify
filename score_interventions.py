"""Recompute v0.6 paired decision margins, gains and losses from archived logits."""

import argparse
import json
from pathlib import Path

import numpy as np

import matched_cases as old
from analyze_matched import measures
from analyze_states import write_csv
from challenge import DATA, ORDERS, STYLES, V6, check_pairs, table, verify
from challenge_charts import draw_interventions
from extract_states import OLD
from intervene import ARMS, BLOCK, INSTRUCTIONS, decisions, directions
from probe_challenge import questions
from protocol import ROOT, sha256


def check_archive(source):
    verify()
    old.verify()
    meta = json.loads((source / "run.json").read_text(encoding="utf-8"))
    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if (any(meta[k] != ref[k] for k in ("model", "revision", "snapshot_sha256"))
            or meta["block"] != BLOCK or not meta["noop_logits_equal"]
            or meta["instructions"] != {k: list(v) for k, v in INSTRUCTIONS.items()}
            or meta["arms"] != list(ARMS) or meta["prompts_sha256"] != sha256(DATA / "prompts.jsonl")
            or meta["train_prompts_sha256"] != sha256(old.DATA / "prompts.jsonl")
            or meta["protocol_sha256"] != sha256(V6 / "PROTOCOL.md")):
        raise ValueError("Incompatible run")
    for name in ("inputs.csv", "calibration.csv", "calibration.npy", "logits.csv", "cache_checks.csv"):
        if sha256(source / name) != meta["sha256"][name]:
            raise ValueError(f"Archive mismatch: {name}")
    training = table(source / "calibration.csv")
    test = table(source / "inputs.csv")
    for batch, dataset in [(training, old.DATA), (test, DATA)]:
        for i, (row, (qid, order, _)) in enumerate(zip(batch, decisions(dataset), strict=True)):
            if (row["id"], row["condition"], int(row["index"])) != (qid, order, i):
                raise ValueError("Input ordering changed")
    check_pairs(test, ORDERS)
    x = np.load(source / "calibration.npy", allow_pickle=False)
    if x.shape != (320, 1536) or not np.isfinite(x).all():
        raise ValueError("Invalid calibration vectors")
    _, d, random_d, step = directions(x, training)
    if abs(d @ random_d) > 1e-10 or not np.isclose(step, meta["step"]):
        raise ValueError("Could not reproduce the direction controls")
    records = {}
    for r in table(source / "logits.csv"):
        item = test[int(r["index"])]
        key = r["id"], r["order"], r["method"]
        if (r["id"] != item["id"] or r["order"] != item["condition"] or key in records
                or r["method"] not in ARMS):
            raise ValueError("Unexpected prediction")
        records[key] = (float(r["logit_a"]), float(r["logit_b"]), int(r["top_id"]))
    if len(records) != len(test) * len(ARMS) or not np.isfinite(list(records.values())).all():
        raise ValueError("Missing scores")
    for r in test:
        i = r["id"], r["condition"]
        if records[(*i, "base")] != records[(*i, "noop")]:
            raise ValueError("No-op changed an output")
    return records, set(meta["letters"])


def analyze(source, output):
    records, letters = check_archive(source)
    rows = questions()
    y = np.array([r["label"] for r in rows])
    summary, predictions, diagnostics, breakdown = [], [], [], []
    base = None
    for method in ARMS:
        scores = []
        available = 0
        for row in rows:
            margins = []
            for j, order in enumerate(ORDERS):
                a, b, top = records[row["id"], order, method]
                margins.append(b - a if j == 0 else a - b)
                available += int(top in letters)
            scores.append(margins)
        raw = np.array(scores)
        avg = raw.mean(1)
        if method == "base":
            base = avg.copy()
        correct = (avg >= 0) == y
        initial = (base >= 0) == y
        diagnostics.append(dict(method=method, top_ab=available,
                                order_a_correct=int(((raw[:, 0] >= 0) == y).sum()),
                                order_b_correct=int(((raw[:, 1] >= 0) == y).sum()),
                                disagree=int(((raw[:, 0] >= 0) != (raw[:, 1] >= 0)).sum()),
                                ties=int((avg == 0).sum()), near_zero=int((np.abs(avg) <= .03125).sum())))
        for i, row in enumerate(rows):
            predictions.append(dict(id=row["id"], method=method, answer_A=raw[i, 0],
                                    answer_B=raw[i, 1], score=avg[i], predicted=int(avg[i] >= 0),
                                    actual=y[i], delta=avg[i] - base[i]))
        for factor, levels in (("style", ("all", *STYLES)), ("language", ("en", "zh")),
                               ("scenario", sorted({r["scenario"] for r in rows}))):
            for level in levels:
                idx = [i for i, r in enumerate(rows) if level == "all" or r[factor] == level]
                gains = int((correct[idx] & ~initial[idx]).sum())
                losses = int((initial[idx] & ~correct[idx]).sum())
                values = dict(**measures([rows[i] for i in idx], avg[idx]), flips=gains+losses,
                              gains=gains, losses=losses, mean_delta=(avg[idx] - base[idx]).mean())
                if factor == "style":
                    summary.append(dict(method=method, style=level, **values))
                else:
                    breakdown.append(dict(method=method, factor=factor, value=level, **values))
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("interventions", summary), ("predictions", predictions),
                       ("orders", diagnostics), ("breakdown", breakdown)):
        write_csv(output / f"{name}.csv", data)
    draw_interventions(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=V6)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "intervention-scores")
    args = parser.parse_args()
    for r in analyze(args.source, args.output):
        if r["style"] == "all":
            print(f"{r['method']:15} {r['accuracy']:6.2%}   {r['both_correct']:3}/144 pairs"
                  f"   {r['gains']:3} gains   {r['losses']:3} losses")
