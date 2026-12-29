"""Cross-scenario ridge probes and transfer checks on the v0.4 matched archive."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import analyze_states as previous
from extract_states import LAYERS, OLD, WIDTH
from matched_cases import ADAPTED, DATA, RESULTS, cases, inputs, validate_lengths, verify
from protocol import ROOT, sha256
from score import CONDITIONS, read_jsonl
from v04_chart import render


def read_data(source):
    verify()
    meta = json.loads((source / "extraction.json").read_text(encoding="utf-8"))
    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if any(meta[k] != ref[k] for k in ("model", "revision", "snapshot_sha256")):
        raise ValueError("Archive uses a different checkpoint")
    for path, k in ((DATA / "prompts.jsonl", "prompts"), (source / "inputs.csv", "inputs"),
                    (source / "hidden.npy", "hidden")):
        if sha256(path) != meta[k + "_sha256"]:
            raise ValueError(f"Archive checksum failed for {path.name}")
    x = np.load(source / "hidden.npy", allow_pickle=False)
    if (x.shape != (320, LAYERS, WIDTH) or list(x.shape) != meta["shape"]
            or meta["final_rmsnorm"] or str(x.dtype) != meta["dtype"]
            or x.dtype not in (np.float16, np.float32) or not np.isfinite(x).all()):
        raise ValueError("Unexpected vectors")
    with (source / "inputs.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    validate_lengths(rows)
    key = {r["id"]: int(r["expected"] == "clarify") for r in read_jsonl(DATA / "key.jsonl")}
    topics = {s["id"]: s for s in cases()}
    for row, (qid, _, text) in zip(rows, inputs(), strict=True):
        scenario, lang, q, f = qid.split("-")
        fields = topics[scenario][lang]
        row.update(scenario=scenario, pair=qid.rsplit("-", 1)[0], text=text, label=key[qid],
                   fact=fields[int(f[1])], question=fields[2 + int(q[1])])
    return rows, previous.unit_vectors(x.astype(np.float64))


def overlap(fact, question):
    """A surface cue with access to the generator's sentence boundaries."""
    def bigrams(text):
        s = text.casefold()
        return set(zip(s, s[1:]))
    left, right = bigrams(fact), bigrams(question)
    return len(left & right) / len(left | right)


def clean(scores):
    # The crossed design can give exact theoretical ties. Suppress roundoff at zero.
    return np.where(np.abs(scores) < 1e-12, 0., scores)


def pair_indices(rows):
    """Align each answerable variant with its underspecified counterpart by ID."""
    pairs = {}
    for i, r in enumerate(rows):
        pair = pairs.setdefault(r["pair"], {})
        if r["label"] in pair:
            raise ValueError("Duplicate label in a question pair")
        pair[r["label"]] = i
    if any(set(p) != {0, 1} for p in pairs.values()):
        raise ValueError("Incomplete pair")
    return np.array([(pair[0], pair[1]) for pair in pairs.values()]).T


def measures(rows, scores):
    y = np.array([r["label"] for r in rows])
    pred = (scores >= 0).astype(int)
    correct = (pred == y).astype(int)
    a, b = pair_indices(rows)
    neither, one, both = np.bincount(correct[a] + correct[b], minlength=3).tolist()
    delta = clean(scores[b] - scores[a])
    return dict(**previous.metrics(y, pred), both_correct=both, one_correct=one,
                neither_correct=neither, pair_accuracy=both / len(a),
                margin_win_rate=np.mean((delta > 0) + .5 * (delta == 0)))


def audit_rows(rows):
    answer, missing = pair_indices(rows)
    for a, b in zip(answer, missing, strict=True):
        x, y = rows[a], rows[b]
        yield dict(pair=x["pair"], condition=x["condition"], answer_id=x["id"],
                   clarify_id=y["id"], answer_tokens=x["tokens"], clarify_tokens=y["tokens"],
                   token_gap=int(y["tokens"]) - int(x["tokens"]),
                   character_gap=len(y["text"]) - len(x["text"]))


def controls(rows):
    yield "majority", None
    for name, values in (
        ("tokens", [int(r["tokens"]) for r in rows]),
        ("characters", [len(r["text"]) for r in rows]),
        ("overlap", [overlap(r["fact"], r["question"]) for r in rows]),
    ):
        yield name, np.array(values, dtype=float)[:, None]
    yield "trigrams", previous.trigrams([r["text"] for r in rows])


def predict(rows, features, method):
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["scenario"] for r in rows])
    if len(set(groups)) != 20 or not np.all(np.unique(groups, return_counts=True)[1] == 8):
        raise ValueError("Expected 20 folds of eight inputs")
    # The v0.3 routine standardizes one-dimensional controls within each training fold.
    mode = "tokens" if method in ("tokens", "characters", "overlap") else method
    return clean(previous.held_out_scores(features, y, groups, mode))


def analyze(source, output):
    rows, states = read_data(source)
    old, old_states = previous.read_data(previous.RESULTS)
    old_states = previous.unit_vectors(old_states)
    tables = {name: [] for name in ("probes", "controls", "generalization", "by_scenario",
                                    "predictions", "lengths", "sensitivity")}
    for condition in CONDITIONS:
        idx = [i for i, r in enumerate(rows) if r["condition"] == condition]
        subset = [rows[i] for i in idx]
        audit = list(audit_rows(subset))
        tables["lengths"].extend(audit)
        # Post-hoc restriction of the original held-out predictions, without refitting.
        equal_pairs = {r["pair"] for r in audit if r["character_gap"] == 0}
        equal = [i for i, r in enumerate(subset) if r["pair"] in equal_pairs]

        def sensitivity(method, scores):
            batch = [subset[i] for i in equal]
            tables["sensitivity"].append(dict(method=method, condition=condition,
                                              **measures(batch, scores[equal])))

        fresh = [i for i, r in enumerate(subset) if r["scenario"] not in ADAPTED]
        test = [subset[i] for i in fresh]
        train = [i for i, r in enumerate(old) if r["condition"] == condition]
        if len(test) != 120 or len(train) != 40:
            raise ValueError("Unexpected transfer split")
        train_y = np.array([old[i]["clarify"] for i in train])
        groups = {}
        for i, r in enumerate(subset):
            groups.setdefault(r["scenario"], []).append(i)

        def record(method, layer, batch, scores):
            for row, score in zip(batch, scores, strict=True):
                tables["predictions"].append(dict(id=row["id"], condition=condition,
                                                 method=method, layer=layer, score=score,
                                                 predicted=int(score >= 0), actual=row["label"]))

        for name, x in controls(subset):
            scores = predict(subset, x, name)
            record(name, "", subset, scores)
            sensitivity(name, scores)
            for scope, batch, s in (("all", subset, scores), ("new", test, scores[fresh])):
                tables["controls"].append(dict(method=name, condition=condition, scope=scope,
                                               **measures(batch, s)))
        for j in range(LAYERS):
            layer = j + 1
            x = states[idx, j]
            scores = predict(subset, x, "hidden")
            record("matched", layer, subset, scores)
            if layer == 28:
                sensitivity("layer28", scores)
            base = dict(layer=layer, condition=condition)
            tables["probes"].append(dict(**base, **measures(subset, scores)))
            for scenario, indices in groups.items():
                batch = [subset[i] for i in indices]
                tables["by_scenario"].append(dict(scenario=scenario, **base,
                                                  **measures(batch, scores[indices])))
            # Every transfer model trains solely on the original v0.3 vectors and labels.
            transfer = clean(previous.ridge(old_states[train, j], train_y, x[fresh]))
            record("transfer", layer, test, transfer)
            for method, s in (("matched", scores[fresh]), ("transfer", transfer)):
                tables["generalization"].append(dict(method=method, **base, **measures(test, s)))
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        previous.write_csv(output / f"{name}.csv", table)
    render(output)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "matched-analysis")
    args = parser.parse_args()
    summary = analyze(args.source, args.output)
    print("20 held-out scenarios · 80 pairs per condition")
    for r in summary["probes"] + summary["controls"]:
        if r.get("layer", 28) != 28 or r.get("scope", "all") != "all":
            continue
        print(f"{r['condition']:12} {r.get('method', 'layer 28'):10} "
              f"balanced {r['balanced_accuracy']:.2%}   pairs {r['both_correct']:2}/80   "
              f"higher score for missing fact {r['margin_win_rate']:.2%}")
    print("Tables and figures in", args.output)
