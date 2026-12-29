"""Regression tests for the archived study. No model download is required."""

from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from extract_states import inputs
from representation_charts import RESULTS, render_all
from score import load, PASS

try:
    import numpy as np
except ImportError:
    np = None
else:
    import analyze_states as analysis


def table(name, folder=RESULTS):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class PublishedStudy(unittest.TestCase):
    def test_inputs_and_folds(self):
        reviews, raw = load("v0.2")
        pairs = list(inputs())
        self.assertEqual(len(pairs), 80)
        for i, (row, (qid, cond, text)) in enumerate(zip(table("inputs"), pairs, strict=True)):
            self.assertEqual((int(row["index"]), row["id"], row["condition"]), (i, qid, cond))
            self.assertEqual(int(row["tokens"]), raw[qid, cond]["input_tokens"])
            self.assertNotIn(qid, text)
        predictions = table("predictions")
        self.assertEqual(len(predictions), 80 * 2 * (28 + 3))
        keys = set()
        for row in predictions:
            qid, cond = row["id"], row["condition"]
            self.assertEqual(qid.split("-")[0], row["held_out_scenario"])
            expected = (reviews[qid][cond] in PASS if row["target"] == "success"
                        else qid.endswith("-dependent-removed"))
            self.assertEqual(int(row["actual"]), expected)
            self.assertEqual(int(row["predicted"]), float(row["score"]) >= 0)
            keys.add((qid, cond, row["method"], row["layer"], row["target"]))
        self.assertEqual(len(keys), len(predictions))
        self.assertEqual(Counter(r["held_out_scenario"] for r in predictions
                                 if r["layer"] == "28" and r["condition"] == "baseline"
                                 and r["target"] == "clarify"),
                         dict.fromkeys(("shares", "duration", "dividend", "fee", "fx"), 8))

    def test_figures_rebuild_from_csv(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("probes.csv", "controls.csv", "pca.csv"):
                (folder / name).write_bytes((RESULTS / name).read_bytes())
            render_all(folder)
            for name in ("probes.svg", "pca.svg"):
                ElementTree.parse(folder / name)
                self.assertEqual((folder / name).read_bytes(), (RESULTS / name).read_bytes())

    def test_reported_deletion_pairs(self):
        matched = table("matched")
        self.assertEqual(len(matched), 62)
        for row in matched:
            self.assertEqual(sum(int(row[k]) for k in
                                 ("both_correct", "both_reversed", "both_answer", "both_clarify")), 10)
        self.assertEqual([int(r["both_correct"]) for r in matched if r["layer"] == "28"], [0, 0])
        peak = next(r for r in matched if r["condition"] == "baseline" and r["layer"] == "18")
        self.assertEqual((int(peak["both_correct"]), float(peak["removed_accuracy"])), (1, .55))


@unittest.skipIf(np is None, "Install NumPy to test the numerical analysis")
class NumericalChecks(unittest.TestCase):
    def test_pca_matches_centered_svd(self):
        x = np.random.default_rng(5).normal(size=(12, 20))
        coords, ratio = analysis.pca(x)
        u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
        expected = u[:, :2] * s[:2]
        np.testing.assert_allclose(coords @ coords.T, expected @ expected.T, atol=1e-10)
        np.testing.assert_allclose(ratio, s[:2] ** 2 / (s @ s))

    def test_dual_ridge_matches_weighted_primal(self):
        x = np.array([[0, 1], [0, 0], [1, 2], [3, 4]], float)
        y = np.array([0, 0, 0, 1])
        design = np.column_stack((np.ones(4), x))
        weights = np.diag([2/3, 2/3, 2/3, 2])
        beta = np.linalg.solve(design.T @ weights @ design + np.diag([0, 1, 1]),
                               design.T @ weights @ (2*y - 1))
        np.testing.assert_allclose(analysis.ridge(x, y, x), design @ beta, atol=1e-12)
        with self.assertRaises(ValueError):
            analysis.ridge(x, y*0, x)

    def test_held_out_labels_do_not_change_own_scores(self):
        groups = np.repeat(np.arange(5), 8)
        x = np.arange(40).reshape(-1, 1)
        y = (np.arange(40) % 4 == 0).astype(int)
        for method in ("hidden", "tokens", "majority"):
            original = analysis.held_out_scores(x, y, groups, method)
            for group in range(5):
                test = groups == group
                changed = y.copy()
                changed[test] = 1 - changed[test]
                scores = analysis.held_out_scores(x, changed, groups, method)
                np.testing.assert_array_equal(scores[test], original[test])
        result = analysis.metrics(y, np.zeros_like(y))
        self.assertEqual((result["accuracy"], result["balanced_accuracy"]), (.75, .5))

    def test_offline_replication(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            analysis.analyze(RESULTS, folder)
            for name in ("probes", "controls", "matched"):
                self.assertEqual(table(name, folder), table(name))
            for name, fields in (("pca", ("pc1", "pc2", "variance_pc1", "variance_pc2")),
                                 ("predictions", ("score",))):
                new, saved = table(name, folder), table(name)
                self.assertEqual(len(saved), 2240 if name == "pca" else 4960)
                for field in fields:
                    np.testing.assert_allclose([float(r[field]) for r in new],
                                               [float(r[field]) for r in saved],
                                               rtol=1e-8, atol=1e-10)
                for x, y in zip(new, saved, strict=True):
                    self.assertEqual((x["id"], x["condition"], x["layer"]),
                                     (y["id"], y["condition"], y["layer"]))


if __name__ == "__main__":
    unittest.main()
