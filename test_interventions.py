"""Independent joins, invariants and offline replay for the decision intervention."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from challenge import DATA, ORDERS, V6, table
from inspect_decision import inspect
from score import read_jsonl

try:
    import numpy as np
except ImportError:
    np = None
else:
    import score_interventions as study


class DecisionTest(unittest.TestCase):
    def test_ab_order_and_predictions(self):
        key = {r["id"]: int(r["expected"] == "clarify") for r in read_jsonl(DATA / "key.jsonl")}
        logits = table(V6 / "logits.csv")
        records = {(r["id"], r["order"], r["method"]): r for r in logits}
        self.assertEqual(len(records), 288 * 2 * 7)
        self.assertEqual(len(records), len(logits))
        predictions = table(V6 / "predictions.csv")
        self.assertEqual(len(predictions), 288 * 7)
        for r in predictions:
            qid, arm = r["id"], r["method"]
            a, b = [records[qid, order, arm] for order in ORDERS]
            first = float(a["logit_b"]) - float(a["logit_a"])
            second = float(b["logit_a"]) - float(b["logit_b"])
            self.assertEqual(float(r["score"]), (first + second) / 2)
            self.assertEqual(int(r["predicted"]), first + second >= 0)
            self.assertEqual(int(r["actual"]), key[qid])
            if arm == "noop":
                for row in (a, b):
                    for field in ("logit_a", "logit_b", "top_id"):
                        self.assertEqual(row[field], records[qid, row["order"], "base"][field])

    def test_uncached_reference(self):
        rows = table(V6 / "cache_checks.csv")
        self.assertEqual({int(r["index"]) for r in rows}, {i+j for i in range(0, 576, 48) for j in (0, 1)})
        for r in rows:
            full = float(r["full_b"]) - float(r["full_a"])
            cached = float(r["cached_b"]) - float(r["cached_a"])
            self.assertLessEqual(abs(full - cached), .015625)
            self.assertEqual(full >= 0, cached >= 0)

    def test_changes_and_example(self):
        pred = table(V6 / "predictions.csv")
        base = {r["id"]: r["predicted"] for r in pred if r["method"] == "base"}
        for row in table(V6 / "interventions.csv"):
            chosen = [r for r in pred if r["method"] == row["method"] and
                      (row["style"] == "all" or row["style"] == r["id"].split("-")[2])]
            flips = Counter(r["actual"] == r["predicted"] for r in chosen
                            if r["predicted"] != base[r["id"]])
            self.assertEqual((int(row["gains"]), int(row["losses"])), (flips[True], flips[False]))
        self.assertIn("USD 60", inspect("parking-zh-lure-q1-f1"))
        with self.assertRaises(ValueError):
            inspect("not-a-question")


@unittest.skipIf(np is None, "Install NumPy to replay the study")
class InterventionReplay(unittest.TestCase):
    def test_uncached_close_decisions(self):
        from check_margins import selected
        expected = selected(table(V6 / "predictions.csv"))
        checks = table(V6 / "margin_checks.csv")
        self.assertEqual(len(checks), 7)
        self.assertEqual({(r["id"], r["method"]) for r in checks}, set(expected))
        for row in checks:
            cached = expected[row["id"], row["method"]]
            full = (float(row["answer_A"]) + float(row["answer_B"])) / 2
            self.assertEqual(cached, float(row["cached"]))
            self.assertEqual(full, float(row["uncached"]))
            self.assertEqual((cached >= 0) != (full >= 0), int(row["flip"]))

    def test_calibration_and_scoring(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            study.analyze(V6, path)
            for name in ("interventions.csv", "predictions.csv", "orders.csv", "breakdown.csv"):
                self.assertEqual(table(path / name), table(V6 / name), name)
            ElementTree.parse(path / "interventions.svg")
            self.assertEqual((path / "interventions.svg").read_bytes(),
                             (V6 / "interventions.svg").read_bytes())
