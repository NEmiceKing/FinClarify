"""Build a self-contained offline replay with no CDNs, network calls or API keys."""

import json

from challenge import table
from free_cases import ARMS, DATA, RESULTS
from protocol import ROOT, variants
from review_free import join, load_run, summarize
from score import read_jsonl

DEMO = ROOT / "demo"


def example(prompt, response, signals):
    return dict(prompt=prompt, message=variants(prompt)["instruction"], tokens=response["input_tokens"],
                arms={arm: dict(text=a["text"], tokens=a["tokens"], truncated=a["truncated"],
                                **signals[arm]) for arm, a in response["arms"].items()})


def archive():
    from free_signals import from_archive
    records = load_run(RESULTS)
    reviews = table(RESULTS / "review.csv")
    joined = join(records, reviews)
    decisions = {(d["id"], d["arm"]): d for d in joined}
    notes = {r["code"]: r["note"] for r in reviews}
    examples = []
    for p, k, r, signal in zip(read_jsonl(DATA / "prompts.jsonl"), read_jsonl(DATA / "key.jsonl"),
                                records, from_archive(RESULTS), strict=True):
        topic, lang, style, _, _ = p["id"].split("-")
        row = example(p["prompt"], r, signal)
        row.update(id=p["id"], topic=topic, lang=lang, style=style,
                   expected=k["expected"], reference=k["reference"])
        for arm in ARMS:
            decision = decisions[p["id"], arm]
            row["arms"][arm].update(label=decision["label"], passed=decision["passed"],
                                    note=notes[decision["code"]])
        examples.append(row)
    return dict(examples=examples, summary=summarize(joined))


def document(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    shell = (DEMO / "shell.html").read_text(encoding="utf-8")
    return (shell.replace("/*__CSS__*/", (DEMO / "style.css").read_text(encoding="utf-8"))
                 .replace("/*__JS__*/", (DEMO / "app.js").read_text(encoding="utf-8"))
                 .replace("__EXAMPLES__", raw))


if __name__ == "__main__":
    data = archive()
    (DEMO / "index.html").write_text(document(data), encoding="utf-8")
    print("Standalone demo ·", len(data["examples"]), "questions")
