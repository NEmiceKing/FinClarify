"""Browse saved Qwen3 replies offline. 离线查看问题、模型原文和评分。"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ID = "duration-zh-dependent-full"


def read_jsonl(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", help=f"Prompt ID / 题号 (default {DEFAULT_ID})")
    parser.add_argument("--list", action="store_true", help="List all scores / 列出全部评分")
    parser.add_argument("--changed", action="store_true", help="List label changes / 只列出评分变化")
    args = parser.parse_args()
    if args.id and (args.list or args.changed):
        parser.error("Use a single ID or list mode / 请选择单题或列表模式")

    with (ROOT / "results/review.csv").open(encoding="utf-8-sig", newline="") as file:
        reviews = {row["id"]: row for row in csv.DictReader(file)}
    if args.list or args.changed:
        print(f"{'ID':<35} {'baseline':<24} instruction")
        for case_id, row in reviews.items():
            if args.changed and row["baseline"] == row["instruction"]:
                continue
            print(f"{case_id:<35} {row['baseline']:<24} {row['instruction']}")
        return

    case_id = args.id or DEFAULT_ID
    prompts = {row["id"]: row["prompt"] for row in read_jsonl("prompts.jsonl")}
    if case_id not in prompts:
        parser.error("Unknown ID. Try --list / 未知题号，请用 --list 查看")
    keys = {row["id"]: row for row in read_jsonl("key.jsonl")}
    # Join by ID and condition so the order of the two generations does not matter.
    outputs = {row["condition"]: row for row in read_jsonl("results/qwen3.jsonl")
               if row["id"] == case_id}
    if case_id not in reviews or case_id not in keys or set(outputs) != {"baseline", "instruction"}:
        parser.error(f"Incomplete results / 结果不全 ({case_id})")

    review = reviews[case_id]
    key = keys[case_id]
    print(f"FinClarify · Qwen3 · {case_id}")
    print(f"\nPrompt / 题目\n{prompts[case_id]}")
    print(f"\nReference / 参考: {key['expected']} — {key['reference']}")
    for name, title in [("baseline", "原始提问"), ("instruction", "加提示词")]:
        row = outputs[name]
        warning = " · truncated / 已截断" if row["truncated"] else ""
        print(f"\n{name} / {title}  [{review[name]}] · {row['new_tokens']} tokens{warning}")
        print(row["output"])
    if review["note"]:
        print(f"\nReview / 评语\n{review['note']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error) as error:
        raise SystemExit(f"Cannot read pilot data / 无法读取实验数据 ({error})") from error
