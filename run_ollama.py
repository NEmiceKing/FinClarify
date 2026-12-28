"""Run the paired pilot with an already installed local Ollama model."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from run_model import INSTRUCTIONS, variants

MODEL = "qwen3:8b"
API = "http://127.0.0.1:11434/api/"


def call(endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(API + endpoint, data=data, headers={"Content-Type": "application/json"})
    # Keep local traffic independent of system HTTP proxy settings.
    with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    parser.add_argument("--limit", type=int, help="Questions per condition, in file order")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Token and prompt limits must be positive")
    if args.output.suffix != ".jsonl":
        parser.error("--output must end with .jsonl")
    sidecar = args.output.with_suffix(".json")
    if args.output.exists() or sidecar.exists():
        parser.error("Choose a new output name to preserve the existing run")

    installed = call("tags")["models"]
    digest = next((m["digest"] for m in installed if m["name"] == MODEL), None)
    if not digest:
        parser.error(f"{MODEL} is missing locally. No model was downloaded.")
    data = Path(__file__).with_name("prompts.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()][:args.limit]
    settings = {
        "model": MODEL, "think": False, "stream": False, "keep_alive": "2m",
        "options": {"temperature": 0, "num_predict": args.max_new_tokens,
                    "seed": 42, "num_ctx": 2048},
    }
    config = {
        **settings, "digest": digest, "ollama_version": call("version")["version"],
        "prompts_sha256": hashlib.sha256(data).hexdigest(), "prompt_count": len(rows),
        "instructions": INSTRUCTIONS,
        "conditions": {"baseline": "{prompt}", "instruction": "{instruction}\n{prompt}"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
        file.write("\n")

    with args.output.open("x", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            for condition, text in variants(row["prompt"]).items():
                messages = [{"role": "user", "content": text}]
                result = call("chat", {**settings, "messages": messages})
                record = {
                    "id": row["id"], "condition": condition,
                    "output": result["message"]["content"],
                    "new_tokens": result["eval_count"],
                    "truncated": result["done_reason"] == "length",
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
                print(f"[{index}/{len(rows)}] {row['id']} {condition}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (URLError, TimeoutError) as error:
        raise SystemExit(f"Local Ollama request failed: {error}") from error
