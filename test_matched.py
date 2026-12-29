"""Check token matching, held-out evaluation and the published v0.4 data."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from inspect_pair import inspect
from matched_cases import ADAPTED, DATA, RESULTS, cases, inputs, validate_lengths, verify
from protocol import sha256
from score import read_jsonl

try:
    import numpy as np
except ImportError:
    np = None
else:
    import analyze_matched as study


def table(name, folder=RESULTS):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class MatchedDataset(unittest.TestCase):
    def test_source_and_references(self):
        verify()
        scenarios = cases()
        self.assertEqual(len(scenarios), 20)
        self.assertEqual(len({s["id"] for s in scenarios} - ADAPTED), 15)
        for s in scenarios:
            for lang in ("en", "zh"):
                self.assertEqual(len(set(s[lang])), 5)
                self.assertTrue(all(field.strip() == field and field for field in s[lang]))
            for formula, answer in zip(s["math"], s["answers"], strict=True):
                self.assertEqual(formula.split(" = ")[1], answer.split()[-1].rstrip("%"))
        labels = {r["id"]: r["expected"] for r in read_jsonl(DATA / "key.jsonl")}
        self.assertEqual(Counter(labels.values()), {"answer": 80, "clarify": 80})
        counts = defaultdict(Counter)
        for qid, condition, text in inputs():
            topic, lang, question, fact = qid.split("-")
            self.assertNotIn(qid, text)
            self.assertEqual(labels[qid] == "answer", question[1] == fact[1])
            for factor in (question, fact):
                counts[topic, lang, condition, factor][labels[qid]] += 1
        self.assertEqual(len(counts), 320)
        for c in counts.values():
            self.assertEqual(c, {"answer": 1, "clarify": 1})

    def test_exact_length_balance(self):
        meta = json.loads((RESULTS / "extraction.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["inputs_sha256"], sha256(RESULTS / "inputs.csv"))
        manifest = table("inputs")
        pairs = validate_lengths(manifest)
        self.assertEqual(len(pairs), 160)
        self.assertTrue(all(r["token_gap"] == "0" for r in table("lengths")))
        self.assertEqual(len({r["ids_sha256"] for r in manifest}), 320)
        manifest[0]["tokens"] = int(manifest[0]["tokens"]) + 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            validate_lengths(manifest)

    def test_fold_coverage_and_transfer(self):
        expected = {r["id"]: int(r["expected"] == "clarify")
                    for r in read_jsonl(DATA / "key.jsonl")}
        entries = defaultdict(set)
        for r in table("predictions"):
            self.assertEqual(int(r["actual"]), expected[r["id"]])
            self.assertEqual(int(r["predicted"]), float(r["score"]) >= 0)
            batch = entries[r["condition"], r["method"], r["layer"]]
            self.assertNotIn(r["id"], batch)
            batch.add(r["id"])
        self.assertEqual(len(entries), 2 * (28 + 28 + 5))
        for (_, method, _), ids in entries.items():
            self.assertEqual(ids, {qid for qid in expected
                                   if method != "transfer" or qid.split("-")[0] not in ADAPTED})

    def test_pair_inspector(self):
        self.assertIn("95 / 95", inspect("shares-zh-q1"))
        self.assertIn("threshold 0? False", inspect("payroll-en-q1"))
        self.assertIn("scored higher? False", inspect("insurance-en-q2", "instruction"))
        with self.assertRaises(ValueError):
            inspect("missing-zh-q1")


@unittest.skipIf(np is None, "Install NumPy for probe checks")
class MatchedProbes(unittest.TestCase):
    def test_pair_accuracy_differs_from_ordering(self):
        rows = [dict(pair=i // 2, label=i % 2) for i in range(8)]
        scores = np.array([-.1, .1, -.8, -.2, .2, -.1, .1, .1])
        m = study.measures(rows, scores)
        self.assertEqual((m["both_correct"], m["one_correct"], m["neither_correct"]), (1, 2, 1))
        self.assertEqual(m["margin_win_rate"], .625)
        self.assertEqual(m["pair_accuracy"], .25)
        with self.assertRaisesRegex(ValueError, "Incomplete pair"):
            study.measures(rows[:-1], scores[:-1])

    def test_scenario_is_excluded(self):
        rows, states = study.read_data(RESULTS)
        subset = [row.copy() for row in rows if row["condition"] == "baseline"]
        features = states[[r["condition"] == "baseline" for r in rows], 27]
        test = np.array([r["scenario"] == "shares" for r in subset])
        self.assertEqual(test.sum(), 8)
        initial = study.predict(subset, features, "hidden")
        for r in subset:
            if r["scenario"] == "shares":
                r["label"] = 1 - r["label"]
        changed = study.predict(subset, features, "hidden")
        np.testing.assert_array_equal(initial[test], changed[test])

    def test_reproduce_from_vectors(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            study.analyze(RESULTS, folder)
            for name in ("probes", "controls", "by_scenario", "generalization",
                         "sensitivity", "lengths"):
                self.assertEqual(table(name, folder), table(name), name)
            saved = table("predictions")
            rebuilt = table("predictions", folder)
            self.assertEqual(len(saved), 17280)
            np.testing.assert_allclose([float(r["score"]) for r in rebuilt],
                                       [float(r["score"]) for r in saved], atol=1e-10, rtol=1e-8)
            for name in ("probes.svg", "pairs.svg"):
                ElementTree.parse(folder / name)
                self.assertEqual((folder / name).read_bytes(), (RESULTS / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
