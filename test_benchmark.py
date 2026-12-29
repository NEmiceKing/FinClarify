"""Check that the public baseline can be reconstructed without inference."""
import copy
import json
import unittest
import xml.etree.ElementTree as ET

from figure import render
from protocol import BUDGET, RETRY_BUDGET, SEED
from score import (CONDITIONS, PASS, check_protocol, extended_scores, load, metrics,
                   read_jsonl, result_dir, table, transitions)

VERSION = "v0.2"
FILES = result_dir(VERSION)


class BaselineTest(unittest.TestCase):
    def test_rerun_subset_and_prefix(self):
        rows, primary = load(VERSION)
        final_rows, updated = extended_scores(VERSION)
        self.assertEqual(len(primary), 80)
        self.assertEqual(len(updated), 80)
        for key, first in primary.items():
            case, condition = key
            if not first["truncated"]:
                self.assertEqual(updated[key], first)
                self.assertEqual(rows[case][condition], final_rows[case][condition])
                continue
            self.assertTrue(updated[key]["output"].startswith(first["output"]))
            self.assertEqual(first["new_tokens"], BUDGET)
            if updated[key]["truncated"]:
                self.assertEqual(updated[key]["new_tokens"], RETRY_BUDGET)

    def test_wrong_order_or_changed_settings_fail(self):
        meta = json.loads((FILES / "qwen25.json").read_text(encoding="utf-8"))
        raw = read_jsonl(FILES / "qwen25.jsonl")
        for change in ({"seed": SEED + 1}, {"instructions": {}}, {"revision": "other"}):
            with self.assertRaises(ValueError):
                check_protocol({**meta, **change}, raw)
        modified = copy.deepcopy(meta)
        modified["generation"]["max_new_tokens"] = 160
        with self.assertRaises(ValueError):
            check_protocol(modified, raw)
        with self.assertRaises(ValueError):
            check_protocol(meta, raw[::-1])

    def test_published_tables(self):
        report = (FILES / "README.md").read_text(encoding="utf-8")
        for loader in (load, extended_scores):
            rows, raw = loader(VERSION)
            self.assertIn(table(rows, raw, VERSION), report)
            changes = transitions(rows)
            self.assertEqual(sum(map(len, changes.values())), 40)
            scores = [metrics(rows, raw, c)["Successful replies, strict"][0] for c in CONDITIONS]
            self.assertEqual(scores[1] - scores[0], len(changes["improved"]) - len(changes["regressed"]))
            for c, score in zip(CONDITIONS, scores):
                self.assertEqual(score, sum(row[c] in PASS for row in rows.values()))

    def test_all_cells_match_review(self):
        svg = (FILES / "paired.svg").read_text(encoding="utf-8")
        self.assertEqual(svg, render(load(VERSION)[0], VERSION))
        self.assertEqual(len(ET.fromstring(svg).findall(".//{*}rect")), 81)
