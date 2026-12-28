"""Extend only replies that hit 256 tokens. Keep the first run intact."""
import argparse
import json
from pathlib import Path

from run_ollama import MODEL, call, variants
from score import load, read_jsonl, ROOT, RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    args = parser.parse_args()
    settings = json.loads((RESULTS / "qwen3.json").read_text(encoding="utf-8"))
    installed = {row["name"]: row["digest"] for row in call("tags")["models"]}
    if installed.get(MODEL) != settings["digest"] or call("version")["version"] != settings["ollama_version"]:
        parser.error("This sensitivity check requires the original local model and Ollama version")
    _, raw = load()
    prompts = {p["id"]: p["prompt"] for p in read_jsonl(ROOT / "prompts.jsonl")}
    config = {k: settings[k] for k in ("model", "think", "stream", "keep_alive", "options")}
    config["options"]["num_predict"] = 512
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as dest:
        for (i, c), first in raw.items():
            if not first["truncated"]:
                continue
            text = variants(prompts[i])[c]
            reply = call("chat", {**config, "messages": [{"role": "user", "content": text}]})
            content = reply["message"]["content"]
            row = {"id": i, "condition": c, "output": content, "new_tokens": reply["eval_count"],
                   "truncated": reply["done_reason"] == "length",
                   "prefix_match": content.startswith(first["output"])}
            print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
            print(i, c, row["new_tokens"], row["prefix_match"], flush=True)


if __name__ == "__main__":
    main()
