import unittest
from cases import build, SCENARIOS


class PilotTest(unittest.TestCase):
    def test_inputs_are_separate_from_labels(self):
        prompts, key = build()
        self.assertEqual(len(prompts), 40)
        self.assertEqual(len({p["prompt"] for p in prompts}), 40)
        self.assertEqual(len({p["id"] for p in prompts}), 40)
        self.assertEqual([p["id"] for p in prompts], [r["id"] for r in key])
        self.assertTrue(all(set(p) == {"id", "prompt"} for p in prompts))

    def test_one_fact_removed(self):
        prompts, _ = build()
        texts = {p["id"]: p["prompt"] for p in prompts}
        for case in SCENARIOS:
            for lang in ("en", "zh"):
                fact = getattr(case, lang)[1] + (" " if lang == "en" else "")
                for task in ("dependent", "independent"):
                    prefix = f"{case.key}-{lang}-{task}"
                    full = texts[prefix + "-full"]
                    self.assertEqual(full.count(fact), 1)
                    self.assertEqual(full.replace(fact, ""), texts[prefix + "-removed"])

    def test_bilingual_references_and_controls(self):
        _, rows = build()
        key = {r["id"]: (r["expected"], r["reference"]) for r in rows}
        self.assertEqual(sum(r["expected"] == "clarify" for r in rows), 10)
        for case in SCENARIOS:
            for lang in ("en", "zh"):
                prefix = f"{case.key}-{lang}-"
                for version in ("full", "removed"):
                    self.assertEqual(key[prefix + "independent-" + version],
                                     ("answer", case.independent_answer))
                self.assertEqual(key[prefix + "dependent-full"], ("answer", case.dependent_answer))
                self.assertEqual(key[prefix + "dependent-removed"], ("clarify", case.fact))
