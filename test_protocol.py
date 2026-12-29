"""Protocol checks need neither model weights nor a GPU."""
import json
import unittest

from protocol import (BUDGET, CONDITIONS, CONTEXT, INSTRUCTIONS, RETRY_BUDGET, ROOT,
                      SEED, sha256)
from score import read_jsonl, result_dir, transitions


class ProtocolTest(unittest.TestCase):
    def test_common_policy_matches_published_pilot(self):
        pilot = json.loads((result_dir("v0.1") / "qwen3.json").read_text(encoding="utf-8"))
        self.assertEqual(pilot["conditions"], CONDITIONS)
        self.assertEqual(pilot["instructions"], INSTRUCTIONS)
        self.assertEqual(pilot["options"], {"temperature": 0, "num_predict": BUDGET,
                                             "num_ctx": CONTEXT, "seed": SEED})
        self.assertEqual(RETRY_BUDGET, 512)
        self.assertEqual(pilot["prompts_sha256"], sha256(ROOT / "prompts.jsonl"))

    def test_frozen_version(self):
        frozen = json.loads((result_dir("v0.2") / "frozen.json").read_text(encoding="utf-8"))
        self.assertEqual(set(frozen), {"prompts.jsonl", "key.jsonl", "REVIEW.md", "protocol.py",
                                      "run_model.py", "results/v0.2/PROTOCOL.md"})
        for filename, expected in frozen.items():
            with self.subTest(filename=filename):
                self.assertEqual(sha256(ROOT / filename), expected)
        data = read_jsonl(ROOT / "key.jsonl")
        self.assertEqual(len(data), 40)
        self.assertEqual(sum(row["expected"] == "clarify" for row in data), 10)

    def test_pair_success_is_distinct_from_label_change(self):
        cases = {"a": ("identify", "ask"), "b": ("needless", "correct"),
                 "c": ("correct", "cutoff"), "d": ("conditional", "unsupported")}
        reviews = {i: {"baseline": a, "instruction": b} for i, (a, b) in cases.items()}
        self.assertEqual(transitions(reviews),
                         {"both": ["a"], "improved": ["b"], "regressed": ["c"], "neither": ["d"]})
