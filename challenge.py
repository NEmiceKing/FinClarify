"""Build the v0.5 bilingual rewrite challenge and check the locked design."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from matched_cases import encoded
from protocol import ROOT, sha256, variants
from score import CONDITIONS, read_jsonl

DATA = ROOT / "data" / "v0.5"
V5 = ROOT / "results" / "v0.5"
V6 = ROOT / "results" / "v0.6"
STYLES = ("direct", "synonym", "lure")
ORDERS = ("answer_A", "answer_B")


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build():
    scenarios = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
    prompts, key, cues = [], [], []
    for s in scenarios:
        for lang in ("en", "zh"):
            context, *fields = s[lang]
            questions, keywords = fields[:2], fields[-2:]
            for style_id, style in enumerate(STYLES):
                facts = fields[2 + 2 * style_id:4 + 2 * style_id]
                for q, question in enumerate(questions):
                    word = keywords[q].casefold()
                    if word not in question.casefold() or word in questions[1-q].casefold():
                        raise ValueError(f"Question keyword mismatch: {s['id']} {lang} {word}")
                    for i, fact in enumerate(facts):
                        qid = f"{s['id']}-{lang}-{style}-q{q+1}-f{i+1}"
                        hit = word in fact.casefold()
                        if hit != ((style == "direct" and i == q) or (style == "lure" and i != q)):
                            raise ValueError(f"Unexpected keyword at {qid}: {word}")
                        text = (" " if lang == "en" else "").join((context, fact, question))
                        prompts.append(dict(id=qid, prompt=text))
                        key.append(dict(id=qid, expected="answer" if i == q else "clarify",
                                        reference=s["answers" if i == q else "needed"][q]))
                        cues.append(dict(id=qid, fact=fact, question=question,
                                         keyword=keywords[q], hit=int(hit)))
    if len(prompts) != 288 or len({p["prompt"] for p in prompts}) != 288:
        raise ValueError("Expected 288 distinct prompts")
    return prompts, key, cues


def checksums():
    paths = [DATA / name for name in ("scenarios.json", "prompts.jsonl", "key.jsonl", "cues.jsonl")]
    paths.extend([V5 / "PROTOCOL.md", V6 / "PROTOCOL.md", ROOT / "protocol.py",
                  ROOT / "results" / "v0.4" / "hidden.npy", ROOT / "extract_states.py",
                  ROOT / "analyze_states.py", ROOT / "analyze_matched.py"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def verify():
    if checksums() != json.loads((V5 / "frozen.json").read_text(encoding="utf-8")):
        raise ValueError("Study inputs differ from the frozen protocol")
    for file, rows in zip(("prompts.jsonl", "key.jsonl", "cues.jsonl"), build(), strict=True):
        if (DATA / file).read_bytes() != encoded(rows):
            raise ValueError(f"{file} differs from the scenario definitions")


def messages():
    for row in read_jsonl(DATA / "prompts.jsonl"):
        for condition, text in variants(row["prompt"]).items():
            yield row["id"], condition, text


def check_pairs(records, conditions=CONDITIONS):
    counts = defaultdict(list)
    for row in records:
        pair, fact = row["id"].rsplit("-", 1)
        counts[pair, row["condition"]].append((fact, int(row["tokens"])))
    if len(counts) != 144 * len(conditions) or {k[1] for k in counts} != set(conditions):
        raise ValueError("Incorrect pair coverage")
    for pair, items in counts.items():
        if sorted(f for f, _ in items) != ["f1", "f2"] or items[0][1] != items[1][1]:
            raise ValueError(f"Unmatched pair {pair}: {items}")
    return len(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "challenge-data")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name, records in zip(("prompts", "key", "cues"), build(), strict=True):
        (args.output / f"{name}.jsonl").write_bytes(encoded(records))
        print(name, len(records))
