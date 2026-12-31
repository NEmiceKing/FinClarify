"""Check the archived free replies, arm-blind review, intervention and interactive replay."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_demo import DEMO, archive, document
from challenge import table
from free_cases import ARMS, RESULTS, build
from protocol import BUDGET
from review_free import join, load_run, packets, summarize
from serve_demo import validate

try:
    import numpy as np
except ImportError:
    np = None
else:
    from compare_free import compare
    from generate_free import trim


def embedded():
    html = (DEMO / "index.html").read_text(encoding="utf-8")
    payload = html.split('<script id="records" type="application/json">')[1].split("</script>")[0]
    return json.loads(payload)


class FreeGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_run(RESULTS)
        cls.reviews = table(RESULTS / "review.csv")

    def test_pairs_and_completions(self):
        prompts, key = build()
        self.assertEqual(len(self.records), 104)
        self.assertEqual(Counter(k["expected"] for k in key[:32]), {"clarify": 16, "answer": 16})
        for i, (p, k) in enumerate(zip(prompts, key, strict=True)):
            self.assertEqual(p["id"], k["id"])
            self.assertEqual(p["id"][:-1], prompts[i ^ 1]["id"][:-1])
            self.assertNotEqual(k["expected"], key[i ^ 1]["expected"])
            alt = p["id"].replace("-en-", "-zh-") if "-en-" in p["id"] else p["id"].replace("-zh-", "-en-")
            self.assertIn(alt, {r["id"] for r in prompts})
        answers = [a for row in self.records for a in row["arms"].values()]
        self.assertEqual(len(answers), 416)
        self.assertFalse(any(a["truncated"] for a in answers))
        self.assertEqual(sum(a["tokens"] for a in answers), 23149)

    def test_review_integrity(self):
        blind, mapping = packets(self.records)
        self.assertEqual((len(blind), len(mapping)), (155, 416))
        for item in blind.values():
            self.assertEqual(set(item), {"code", "prompt", "response", "cutoff", "reference", "expected"})
        for r in self.reviews:
            self.assertEqual(r["second_label"], r["label"])
            self.assertTrue(r["second_note"].strip())
        with self.assertRaises(ValueError):
            join(self.records, self.reviews[:-1])
        with self.assertRaises(ValueError):
            join(self.records, self.reviews + self.reviews[:1])

    def test_paired_scores(self):
        decisions = join(self.records, self.reviews)
        groups = summarize(decisions)
        for rows, name in [(decisions, "decisions"), (groups, "summary")]:
            self.assertEqual([{k: str(v) for k, v in row.items()} for row in rows],
                             table(RESULTS / (name + ".csv")))
        counts = {(s["subset"], s["arm"]): (s["passed"], s["gains"], s["losses"], s["both"])
                  for s in groups}
        self.assertEqual(counts["fresh", "base"], (17, 0, 0, 3))
        self.assertEqual(counts["fresh", "plus"], (18, 2, 1, 3))
        self.assertEqual(counts["reused", "plus"], (39, 4, 3, 7))
        self.assertEqual(counts["lure", "plus"], (12, 0, 2, 2))

    def test_standalone_page(self):
        data = embedded()
        self.assertEqual(document(data), (DEMO / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(data["summary"], summarize(join(self.records, self.reviews)))
        self.assertNotIn("</script><script>bad", document({"raw": "</script><script>bad"}))
        for row, input_row in zip(data["examples"], self.records, strict=True):
            self.assertEqual(row["id"], input_row["id"])
            for arm in ARMS:
                self.assertEqual(row["arms"][arm]["text"], input_row["arms"][arm]["text"])

    def test_custom_question(self):
        self.assertEqual(validate("  测试  "), "测试")
        for text in (None, 123, "", " ", "x"*1001, "<|im_start|>", "a\x00b"):
            with self.assertRaises(ValueError):
                validate(text)


@unittest.skipIf(np is None, "Install NumPy to replay the hidden states")
class FreeReplay(unittest.TestCase):
    def test_stop(self):
        self.assertEqual(trim([5, 2, 0, 0], [1, 2]), ([5], 2))
        self.assertEqual(trim([3]*BUDGET, [1]), ([3]*BUDGET, None))
        with self.assertRaises(ValueError):
            trim([3, 4], [1])

    def test_probe_replay_and_edit(self):
        replay, stored = archive(), embedded()
        for row, cached in zip(replay["examples"], stored["examples"], strict=True):
            arms = row["arms"]
            base = arms["base"]["projection"]
            self.assertAlmostEqual(arms["plus"]["projection"] - base, 2, delta=.002)
            self.assertAlmostEqual(arms["random_plus"]["projection"], base, delta=.002)
            self.assertAlmostEqual(arms["ablate"]["projection"], 0, delta=.002)
            self.assertGreater(arms["plus"]["margin"][27], arms["base"]["margin"][27])
            for arm, values in arms.items():
                self.assertEqual(values["delta"][:17], [0.]*17)
                for metric in ("delta", "margin", "projection"):
                    expected = cached["arms"][arm].pop(metric)
                    np.testing.assert_allclose(values.pop(metric), expected, rtol=0, atol=2e-5)
            self.assertEqual(row, cached)

    def test_decision_transfer(self):
        with TemporaryDirectory() as folder:
            groups = compare(RESULTS, Path(folder))
            self.assertEqual([g["ab_correct"] for g in groups if g["subset"] == "reused"],
                             [37, 44, 37, 37])
            for name in ("comparison.csv", "signals.csv"):
                for new, old in zip(table(Path(folder) / name), table(RESULTS / name), strict=True):
                    for key, value in old.items():
                        if key in ("projection", "score18", "score28", "distance28", "median_delta28"):
                            self.assertAlmostEqual(float(new[key]), float(value), delta=2e-5)
                        else:
                            self.assertEqual(new[key], value)


if __name__ == "__main__":
    unittest.main()
