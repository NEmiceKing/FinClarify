"""Audit the bilingual challenge and reproduce v0.5 without Transformers."""

from collections import Counter, defaultdict
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from xml.etree import ElementTree

from challenge import DATA, STYLES, V5, build, check_pairs, table, verify
from score import CONDITIONS, read_jsonl

try:
    import numpy as np
except ImportError:
    np = None
else:
    import probe_challenge as study


class WordingTest(unittest.TestCase):
    def test_crossed_cues_and_quantities(self):
        verify()
        prompts, labels, cues = build()
        counts = Counter()
        numbers = defaultdict(set)
        for p, k, c in zip(prompts, labels, cues, strict=True):
            topic, lang, style, q, f = p["id"].split("-")
            self.assertEqual(k["expected"] == "answer", q[1] == f[1])
            self.assertEqual(c["hit"], int(c["keyword"].casefold() in c["fact"].casefold()))
            self.assertEqual(c["hit"], int((q[1] == f[1]) if style == "direct" else
                                            (q[1] != f[1]) if style == "lure" else False))
            self.assertNotIn(p["id"], p["prompt"])
            counts[topic, lang, style, k["expected"]] += 1
            nums = re.findall(r"\d+", c["fact"])
            self.assertEqual(len(nums), 1)
            numbers[topic, f].add(nums[0])
        self.assertEqual(len(counts), 144)
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual({len(v) for v in numbers.values()}, {1})

    def test_reference_calculations(self):
        prices = dict(parking=(5, 2), cinema=(12, 6), books=(8, 12), courier=(4, 9),
                      restaurant=(15, 10), hotel=(80, 120), gym=(9, 4), kennel=(15, 10),
                      laundry=(3, 5), orchard=(8, 6), printing=(2, 3), museum=(6, 8))
        for s in json.loads((DATA / "scenarios.json").read_text(encoding="utf-8")):
            for j, cost in enumerate(prices[s["id"]]):
                count = int(re.search(r"\d+", s["en"][3+j]).group())
                self.assertEqual(s["answers"][j], f"USD {cost * count}")

    def test_length_audit_rejects_shifted_tokens(self):
        manifest = table(V5 / "inputs.csv")
        self.assertEqual(check_pairs(manifest), 288)
        self.assertEqual(len({r["ids_sha256"] for r in manifest}), 576)
        manifest[0]["tokens"] = int(manifest[0]["tokens"]) + 1
        with self.assertRaisesRegex(ValueError, "Unmatched pair"):
            check_pairs(manifest)

    def test_coverage(self):
        labels = {r["id"]: int(r["expected"] == "clarify") for r in read_jsonl(DATA / "key.jsonl")}
        counts = Counter()
        for row in table(V5 / "predictions.csv"):
            self.assertEqual(int(row["actual"]), labels[row["id"]])
            self.assertEqual(int(row["predicted"]), float(row["score"]) >= 0)
            counts[row["id"], row["condition"], row["method"], row["layer"]] += 1
        self.assertEqual(len(counts), 576 * (2*28+3))
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual(len(table(V5 / "probes.csv")), len(CONDITIONS)*len(STYLES)*28*2)


@unittest.skipIf(np is None, "Install NumPy to refit all layers")
class ChallengeReplication(unittest.TestCase):
    def test_reproduce(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            study.analyze(V5, path)
            for name in ("probes.csv", "controls.csv", "changes.csv", "breakdown.csv"):
                self.assertEqual(table(path / name), table(V5 / name), name)
            np.testing.assert_allclose([float(r["score"]) for r in table(path / "predictions.csv")],
                                       [float(r["score"]) for r in table(V5 / "predictions.csv")],
                                       rtol=1e-8, atol=1e-10)
            ElementTree.parse(path / "probes.svg")
            self.assertEqual((path / "probes.svg").read_bytes(), (V5 / "probes.svg").read_bytes())
