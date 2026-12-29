"""Fit v0.4 to v0.5 transfer probes and leave-one-topic-out v0.5 probes."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_matched as matched
from analyze_states import held_out_scores, ridge, unit_vectors, write_csv
from challenge import DATA, STYLES, V5, check_pairs, messages, table, verify
from challenge_charts import draw_probes
from extract_states import LAYERS, OLD, WIDTH
from protocol import ROOT, sha256
from score import CONDITIONS, read_jsonl


def questions():
    prompts = read_jsonl(DATA / "prompts.jsonl")
    key, cues = (read_jsonl(DATA / name) for name in ("key.jsonl", "cues.jsonl"))
    rows = []
    for p, k, cue in zip(prompts, key, cues, strict=True):
        if p["id"] != k["id"] or p["id"] != cue["id"]:
            raise ValueError("Unmatched prompt and label")
        scenario, language, style, _, _ = p["id"].split("-")
        rows.append(dict(**cue, scenario=scenario, language=language, style=style,
                         label=int(k["expected"] == "clarify"), pair=p["id"].rsplit("-", 1)[0]))
    return rows


def read_archive(source):
    verify()
    meta = json.loads((source / "extraction.json").read_text(encoding="utf-8"))
    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if (any(meta[k] != ref[k] for k in ("model", "revision", "snapshot_sha256"))
            or meta["prompts_sha256"] != sha256(DATA / "prompts.jsonl") or meta["final_rmsnorm"]):
        raise ValueError("Unexpected model, extraction site or prompt file")
    for name in ("inputs.csv", "baseline.npy", "instruction.npy"):
        if sha256(source / name) != meta["sha256"][name]:
            raise ValueError(f"Archive mismatch for {name}")
    manifest = table(source / "inputs.csv")
    check_pairs(manifest)
    for i, (row, (qid, cond, _)) in enumerate(zip(manifest, messages(), strict=True)):
        if (row["id"], row["condition"], int(row["index"]), int(row["final_token"])) != (qid, cond, i//2, 198):
            raise ValueError("Input order or position changed")
    return manifest


def scalar_transfer(train, y, test):
    mean, std = train.mean(), train.std() or 1.
    return matched.clean(ridge((train - mean) / std, y, (test - mean) / std))


def analyze(source, output):
    manifest = read_archive(source)
    previous, old_vectors = matched.read_data(matched.RESULTS)
    rows = questions()
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["scenario"] for r in rows])
    if set(groups) & {r["scenario"] for r in previous} or len(set(groups)) != 12:
        raise ValueError("Need 12 fresh topics")
    slices = {style: [i for i, r in enumerate(rows) if r["style"] == style] for style in STYLES}
    tables = {name: [] for name in ("probes", "controls", "predictions", "breakdown", "changes")}
    for cond in CONDITIONS:
        x = np.load(source / f"{cond}.npy", allow_pickle=False)
        if x.shape != (288, LAYERS, WIDTH) or not np.isfinite(x).all():
            raise ValueError("Unexpected states")
        x = unit_vectors(x.astype(np.float64))
        train = [i for i, r in enumerate(previous) if r["condition"] == cond]
        old = [previous[i] for i in train]
        labels = np.array([r["label"] for r in old])

        def record(method, scores, layer=""):
            if not np.isfinite(scores).all():
                raise ValueError("Invalid probe score")
            target = "probes" if layer else "controls"
            for style, idx in slices.items():
                items = [rows[i] for i in idx]
                result = matched.measures(items, scores[idx])
                desc = dict(method=method, condition=cond, style=style, layer=layer)
                tables[target].append(dict(**desc, **result))
                if layer == LAYERS:
                    for factor in ("language", "scenario"):
                        for value in sorted({r[factor] for r in items}):
                            keep = [i for i in idx if rows[i][factor] == value]
                            stats = matched.measures([rows[i] for i in keep], scores[keep])
                            tables["breakdown"].append(dict(**desc, factor=factor, value=value, **stats))
            for i, r in enumerate(rows):
                tables["predictions"].append(dict(id=r["id"], condition=cond, method=method,
                                                 layer=layer, score=scores[i],
                                                 predicted=int(scores[i] >= 0), actual=r["label"]))
            if layer == LAYERS:
                correct = {(r["style"], r["id"].replace(r["style"], "variant", 1)):
                           bool((scores[i] >= 0) == r["label"]) for i, r in enumerate(rows)}
                for style in STYLES[1:]:
                    paired = [(v, correct[style, k]) for (s, k), v in correct.items() if s == "direct"]
                    tables["changes"].append(dict(method=method, condition=cond, layer=layer, style=style,
                                                  gains=sum(b and not a for a, b in paired),
                                                  losses=sum(a and not b for a, b in paired),
                                                  unchanged=sum(a == b for a, b in paired)))

        length = np.array([[int(r["tokens"])] for r in manifest if r["condition"] == cond])
        record("tokens", scalar_transfer(np.array([[int(r["tokens"])] for r in old]), labels, length))
        record("keyword", np.array([1 - 2 * r["hit"] for r in rows]))

        def overlap(data):
            return np.array([[matched.overlap(r["fact"], r["question"])] for r in data])

        record("overlap", scalar_transfer(overlap(old), labels, overlap(rows)))
        for j in range(LAYERS):
            record("transfer", matched.clean(ridge(old_vectors[train, j], labels, x[:, j])), j+1)
            record("refit", matched.clean(held_out_scores(x[:, j], y, groups)), j+1)

    output.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        write_csv(output / f"{name}.csv", records)
    draw_probes(output)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=V5)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "challenge-analysis")
    args = parser.parse_args()
    scores = analyze(args.source, args.output)
    for row in scores["probes"]:
        if row["layer"] == 28:
            print(row["method"], row["condition"], row["style"],
                  f"{row['balanced_accuracy']:.1%}", f"{row['both_correct']}/48 pairs")
