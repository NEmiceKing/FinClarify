"""Run the data and prompt checks offline, even without PyTorch or Ollama."""
import json
from pathlib import Path
import unittest

from cases import build
from run_model import INSTRUCTIONS, variants


class InputsTest(unittest.TestCase):
    def test_published_rows_match_source(self):
        for name, expected in zip(("prompts.jsonl", "key.jsonl"), build()):
            text = Path(__file__).with_name(name).read_text(encoding="utf-8")
            self.assertEqual([json.loads(line) for line in text.splitlines()], expected)

    def test_only_one_instruction_changes(self):
        prompts, _ = build()
        for row in prompts:
            language = row["id"].split("-")[1]
            text = row["prompt"]
            with self.subTest(prompt_id=row["id"]):
                self.assertEqual(variants(text), {
                    "baseline": text,
                    "instruction": INSTRUCTIONS[language] + "\n" + text,
                })
                for message in variants(text).values():
                    self.assertNotIn(row["id"], message)
