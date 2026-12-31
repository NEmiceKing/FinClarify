"""Browse saved model replies offline. 离线查看问题、模型原文和评分。"""

import argparse
import csv
from score import ROOT, extended_scores, load, read_jsonl, result_dir

DEFAULT_ID = "duration-zh-dependent-full"
MODELS = {"v0.1": "Qwen3", "v0.2": "Qwen2.5 1.5B"}


def followup_notes(version, case_id):
    path = result_dir(version) / "extended-review.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return {row["condition"]: row["note"] for row in csv.DictReader(file)
                if row["id"] == case_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", help=f"Prompt ID / 题号 (default {DEFAULT_ID})")
    parser.add_argument("--version", choices=MODELS, default="v0.1",
                        help="v0.1 Qwen3 8B (default) or v0.2 Qwen2.5 1.5B")
    parser.add_argument("--extended", action="store_true",
                        help="Use follow-up replies for cutoffs / 使用补测回答替换截断项")
    parser.add_argument("--list", action="store_true", help="List all scores / 列出全部评分")
    parser.add_argument("--changed", action="store_true", help="List label changes / 只列出评分变化")
    args = parser.parse_args()
    if args.id and (args.list or args.changed):
        parser.error("Use a single ID or list mode / 请选择单题或列表模式")

    reviews, outputs = extended_scores(args.version) if args.extended else load(args.version)
    if args.list or args.changed:
        print(f"{'ID':<35} {'baseline':<24} instruction")
        for case_id, row in reviews.items():
            if args.changed and row["baseline"] == row["instruction"]:
                continue
            print(f"{case_id:<35} {row['baseline']:<24} {row['instruction']}")
        return

    case_id = args.id or DEFAULT_ID
    prompts = {row["id"]: row["prompt"] for row in read_jsonl(ROOT / "prompts.jsonl")}
    if case_id not in prompts:
        parser.error("Unknown ID. Try --list / 未知题号，请用 --list 查看")
    keys = {row["id"]: row for row in read_jsonl(ROOT / "key.jsonl")}
    notes = followup_notes(args.version, case_id) if args.extended else {}
    review = reviews[case_id]
    key = keys[case_id]
    print(f"LLM Clarify · {MODELS[args.version]} · {case_id}")
    print(f"\nPrompt / 题目\n{prompts[case_id]}")
    print(f"\nReference / 参考: {key['expected']} — {key['reference']}")
    for name, title in [("baseline", "原始提问"), ("instruction", "加提示词")]:
        row = outputs[case_id, name]
        warning = " · truncated / 已截断" if row["truncated"] else ""
        source = " · follow-up / 补测" if name in notes else ""
        print(f"\n{name} / {title}  [{review[name]}] · {row['new_tokens']} tokens{source}{warning}")
        print(row["output"])
        if name in notes:
            print(f"\nFollow-up review / 补测评语\n{notes[name]}")
    if not notes and review["note"]:
        print(f"\nReview / 评语\n{review['note']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error) as error:
        raise SystemExit(f"Cannot read experiment data / 无法读取实验数据 ({error})") from error
