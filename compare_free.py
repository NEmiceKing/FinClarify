"""Align free replies with margins and with v0.6 decisions on the same prompt IDs."""

import argparse
from pathlib import Path

import numpy as np

from challenge import V6, table, write_table
from free_cases import ARMS, RESULTS
from free_signals import from_archive
from protocol import ROOT
from review_free import join, load_run


def compare(source, output):
    records = load_run(source)
    grades = {(r["id"], r["arm"]): r for r in join(records, table(source / "review.csv"))}
    old = {(r["id"], r["method"]): r for r in table(V6 / "predictions.csv")}
    examples = []
    for record, values in zip(records, from_archive(source), strict=True):
        qid = record["id"]
        for arm in ARMS:
            before, after = grades[qid, "base"], grades[qid, arm]
            style = qid.split("-")[2]
            old_pass = ""
            if style != "fresh":
                ab = old[qid, arm]
                if int(ab["actual"]) != int(after["expected"] == "clarify"):
                    raise ValueError(f"Different reference for {qid}")
                old_pass = int(ab["predicted"] == ab["actual"])
            examples.append(dict(id=qid, style=style, arm=arm,
                                 projection=values[arm]["projection"],
                                 score18=values[arm]["margin"][17], score28=values[arm]["margin"][27],
                                 distance28=values[arm]["delta"][27], ab_correct=old_pass,
                                 free_pass=after["passed"], pass_change=after["passed"] - before["passed"]))
    lookup = {(r["id"], r["arm"]): r for r in examples}
    groups = []
    for subset in ("fresh", "reused"):
        for arm in ARMS:
            ids = [r["id"] for r in examples if r["arm"] == arm and
                   (r["style"] == "fresh") == (subset == "fresh")]
            pairs = [(lookup[q, "base"], lookup[q, arm]) for q in ids]
            groups.append(dict(subset=subset, arm=arm, n=len(pairs),
                               higher18=sum(b["score18"] > a["score18"] for a, b in pairs),
                               higher28=sum(b["score28"] > a["score28"] for a, b in pairs),
                               median_delta28=round(float(np.median([b["score28"] - a["score28"]
                                                                   for a, b in pairs])), 5),
                               ab_correct=sum(b["ab_correct"] for _, b in pairs) if subset == "reused" else "",
                               free_pass=sum(b["free_pass"] for _, b in pairs)))
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "signals.csv", examples)
    write_table(output / "comparison.csv", groups)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "free-scores")
    args = parser.parse_args()
    for result in compare(RESULTS, args.output):
        print(result)
