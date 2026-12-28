import unittest
from score import CONDITIONS, load, metrics, table, validate, ROOT


class ScoringTest(unittest.TestCase):
    def test_duplicates_and_inconsistent_labels_fail(self):
        keys = [{"id": "x", "expected": "clarify"}]
        reviews = [{"id": "x", "baseline": "identify", "instruction": "ask"}]
        raw = [dict(id="x", condition=c, truncated=False, output="text", new_tokens=1)
               for c in CONDITIONS]
        validate(keys, reviews, raw)
        with self.assertRaises(ValueError):
            validate(keys, reviews, [raw[0], raw[0]])
        with self.assertRaises(ValueError):
            validate(keys, [dict(reviews[0], baseline="correct")], raw)
        with self.assertRaises(ValueError):
            validate(keys, reviews, [raw[0], dict(raw[1], truncated=True)])

    def test_matched_denominator_and_cutoffs(self):
        rows, outputs = load()
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(outputs), 80)
        for c in CONDITIONS:
            values = metrics(rows, outputs, c)
            self.assertEqual(values["All four decisions successful"][1], 10)
            self.assertEqual(values["Successful when both finished"][1],
                             sum(not (row["baseline"] == "cutoff" or row["instruction"] == "cutoff")
                                 for row in rows.values()))
            self.assertLessEqual(values["Explicitly requested it"][0],
                                 values["Identified the missing input"][0])

    def test_report_matches_saved_labels(self):
        self.assertIn(table(*load()), (ROOT / "results/README.md").read_text(encoding="utf-8"))

    def test_chart_matches_reviews(self):
        from figure import render
        from xml.etree import ElementTree
        source = render(load()[0])
        self.assertEqual(source, (ROOT / "results/paired.svg").read_text(encoding="utf-8"))
        self.assertEqual(len(ElementTree.fromstring(source).findall(".//{*}rect")), 81)

    def test_cutoff_replay_keeps_completed_answers(self):
        from score import extended_scores
        before, original = load()
        after, extended = extended_scores()
        for (i, c), reply in original.items():
            if not reply["truncated"]:
                self.assertEqual(reply, extended[i, c])
                self.assertEqual(before[i][c], after[i][c])
        self.assertIn(table(after, extended), (ROOT / "results/README.md").read_text(encoding="utf-8"))
