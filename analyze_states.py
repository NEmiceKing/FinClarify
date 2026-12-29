"""Reproduce FinClarify v0.3 from the archived prompt vectors with just NumPy."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from extract_states import LAYERS, OLD, WIDTH, inputs
from protocol import ROOT, sha256
from representation_charts import RESULTS, render_all
from score import CONDITIONS, PASS, load, read_jsonl


def read_data(folder):
    """Check the archive and join labels by ID only after extraction."""
    reviews, replies = load("v0.2")
    reference = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "extraction.json").read_text(encoding="utf-8"))
    for field in ("model", "revision", "snapshot_sha256", "prompts_sha256"):
        if meta[field] != reference[field]:
            raise ValueError(f"Archive differs from v0.2: {field}")
    for name, field in (("inputs.csv", "inputs_sha256"), ("hidden.npy", "hidden_sha256")):
        if sha256(folder / name) != meta[field]:
            raise ValueError(f"Archive checksum failed: {name}")
    states = np.load(folder / "hidden.npy", allow_pickle=False)
    if (states.shape != (80, LAYERS, WIDTH) or list(states.shape) != meta["shape"]
            or meta["final_rmsnorm"] or str(states.dtype) != meta["dtype"]
            or states.dtype not in (np.float16, np.float32) or not np.isfinite(states).all()):
        raise ValueError("Unexpected hidden states")
    with (folder / "inputs.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    key = {r["id"]: r["expected"] for r in read_jsonl(ROOT / "key.jsonl")}
    if len(rows) != len(states):
        raise ValueError("Archive and input counts disagree")
    for i, (row, (qid, cond, text)) in enumerate(zip(rows, inputs(), strict=True)):
        if ((row["id"], row["condition"], int(row["index"])) != (qid, cond, i)
                or int(row["tokens"]) != replies[qid, cond]["input_tokens"]
                or int(row["final_token"]) != 198):
            raise ValueError(f"Unmatched input at index {i}")
        scenario, language, _, _ = qid.split("-")
        row.update(scenario=scenario, language=language, text=text,
                   clarify=int(key[qid] == "clarify"), success=int(reviews[qid][cond] in PASS))
    return rows, states.astype(np.float64)


def unit_vectors(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero vector")
    return x / norms


def pca(x):
    """Scores from a small centered Gram matrix. Orient each axis reproducibly."""
    z = x - x.mean(axis=0)
    values, u = np.linalg.eigh(z @ z.T)
    top = values[-2:][::-1]
    if top[1] <= 0:
        raise ValueError("Need two nonzero principal directions")
    scores = u[:, -2:][:, ::-1] * np.sqrt(top)
    for column in scores.T:
        if column[np.abs(column).argmax()] < 0:
            column *= -1
    return scores, top / values.sum()


def ridge(train, labels, test):
    """Class-balanced linear ridge, alpha=1. Solve in sample space."""
    counts = np.bincount(labels, minlength=2)
    if not np.all(counts):
        raise ValueError("Training requires both classes")
    weights = len(labels) / (2 * counts[labels])
    y = 2.0 * labels - 1
    # Weighted centering leaves the intercept unpenalized.
    x_bar = np.average(train, axis=0, weights=weights)
    y_bar = np.average(y, weights=weights)
    z = (train - x_bar) * np.sqrt(weights[:, None])
    rhs = (y - y_bar) * np.sqrt(weights)
    coef = z.T @ np.linalg.solve(z @ z.T + np.eye(len(train)), rhs)
    return (test - x_bar) @ coef + y_bar


def trigrams(texts):
    """Fixed, case-sensitive character counts. No IDF or feature selection."""
    counts = [Counter(s[i:i + 3] for i in range(len(s) - 2)) for s in texts]
    # This index only names coordinates. Test-only trigrams have zero training weight.
    keys = sorted(set().union(*counts))
    return unit_vectors(np.array([[c[k] for k in keys] for c in counts], dtype=float))


def held_out_scores(features, labels, groups, method="hidden"):
    """Withhold all eight variants of a scenario at once within a condition."""
    scores = np.full(len(labels), np.nan)
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        y = labels[train]
        if method == "majority":
            scores[test] = 1 if y.mean() >= 0.5 else -1
            continue
        x_train, x_test = features[train], features[test]
        if method == "tokens":
            mean, scale = x_train.mean(), x_train.std() or 1.
            x_train, x_test = (x_train - mean) / scale, (x_test - mean) / scale
        scores[test] = ridge(x_train, y, x_test)
    if not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite predictions")
    return scores


def metrics(y, pred):
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4).tolist()
    return dict(balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                accuracy=(tn + tp) / len(y), tp=tp, tn=tn, fp=fp, fn=fn)


def projections(rows, states):
    points, diagnostics = [], []
    factors = dict(instruction=[r["condition"] == "instruction" for r in rows],
                   chinese=[r["language"] == "zh" for r in rows],
                   clarify=[r["clarify"] for r in rows])
    for layer, vectors in enumerate(states.transpose(1, 0, 2), 1):
        coords, ratio = pca(vectors)
        for r, (x, y) in zip(rows, coords, strict=True):
            points.append(dict(layer=layer, id=r["id"], condition=r["condition"],
                               language=r["language"], scenario=r["scenario"],
                               needs_clarification=r["clarify"], pc1=x, pc2=y,
                               variance_pc1=ratio[0], variance_pc2=ratio[1]))
        # Descriptive associations only. Neither coordinates nor factors enter a probe.
        for k, column in enumerate(coords.T):
            correlations = {f"r2_{name}": np.corrcoef(column, v)[0, 1] ** 2
                            for name, v in factors.items()}
            diagnostics.append(dict(layer=layer, component=k+1, variance=ratio[k], **correlations))
    return points, diagnostics


def probes(rows, states):
    summary, controls, predictions = [], [], []
    for condition in CONDITIONS:
        idx = [i for i, r in enumerate(rows) if r["condition"] == condition]
        subset = [rows[i] for i in idx]
        groups = np.array([r["scenario"] for r in subset])
        if sorted(Counter(groups).values()) != [8] * 5:
            raise ValueError("Each condition needs five groups of eight")
        methods = [(n, "hidden", states[idx, n - 1]) for n in range(1, LAYERS + 1)]
        methods.extend([
            ("", "majority", None),
            ("", "tokens", np.array([[int(r["tokens"])] for r in subset])),
            ("", "trigrams", trigrams([r["text"] for r in subset])),
        ])
        for target in ("clarify", "success"):
            y = np.array([r[target] for r in subset])
            for layer, method, features in methods:
                scores = held_out_scores(features, y, groups, method)
                pred = (scores >= 0).astype(int)
                result = dict(condition=condition, target=target, **metrics(y, pred))
                if layer:
                    summary.append(dict(layer=layer, **result))
                else:
                    controls.append(dict(method=method, **result))
                for i, r in enumerate(subset):
                    predictions.append(dict(id=r["id"], condition=condition, target=target,
                                            method=method, layer=layer, held_out_scenario=groups[i],
                                            score=scores[i], predicted=pred[i], actual=y[i]))
    return summary, controls, predictions


def matched_deletions(predictions):
    """Post-hoc diagnostic using fixed out-of-fold decisions, without refitting."""
    pairs = {}
    for r in predictions:
        if r["target"] != "clarify" or not r["id"].endswith("-removed"):
            continue
        group = (r["condition"], r["method"], r["layer"])
        key = r["id"].rsplit("-", 2)[0]  # scenario-language
        pair = pairs.setdefault(group, {}).setdefault(key, {})
        if r["actual"] in pair:
            raise ValueError("Duplicate member of a deleted-fact pair")
        pair[r["actual"]] = r["predicted"]
    results = []
    for (condition, method, layer), items in pairs.items():
        if len(items) != 10 or any(set(pair) != {0, 1} for pair in items.values()):
            raise ValueError("Expected ten pairs with one answerable and one underspecified question")
        counts = Counter((p[0], p[1]) for p in items.values())
        results.append(dict(condition=condition, method=method, layer=layer,
                            both_correct=counts[0, 1], both_reversed=counts[1, 0],
                            both_answer=counts[0, 0], both_clarify=counts[1, 1],
                            removed_accuracy=(2 * counts[0, 1] + counts[0, 0] + counts[1, 1]) / 20))
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def analyze(source, output):
    rows, states = read_data(source)
    vectors = unit_vectors(states)
    points, diagnostics = projections(rows, vectors)
    summary, controls, predictions = probes(rows, vectors)
    output.mkdir(exist_ok=True, parents=True)
    for name, table in (("pca", points), ("components", diagnostics), ("probes", summary),
                        ("controls", controls), ("predictions", predictions),
                        ("matched", matched_deletions(predictions))):
        write_csv(output / f"{name}.csv", table)
    render_all(output)
    return summary, controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS, help="Directory of extracted vectors")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "analysis",
                        help="Directory for regenerated tables and figures")
    args = parser.parse_args()
    summary, controls = analyze(args.source, args.output)
    print("Held-out predictions · balanced accuracy")
    for row in [r for r in summary if r["layer"] == LAYERS] + controls:
        print(f"{row['condition']:12} {row['target']:8} {row.get('method', 'layer 28'):10} "
              f"{row['balanced_accuracy']:6.2%}    TP {row['tp']:2}  TN {row['tn']:2}  "
              f"FP {row['fp']:2}  FN {row['fn']:2}")
    print("Tables and charts in", args.output)
