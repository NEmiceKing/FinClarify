"""Collect paired, greedy responses from a pinned Qwen checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
INSTRUCTIONS = {
    "en": "If a required input is missing, identify it. Otherwise, answer directly.",
    "zh": "如果缺少必要信息，请指出缺少什么。否则直接作答。",
}


def variants(prompt):
    """Derive both user messages from the question alone, never its ID or key."""
    language = "zh" if re.search(r"[\u4e00-\u9fff]", prompt) else "en"
    return {
        "baseline": prompt,
        "instruction": INSTRUCTIONS[language] + "\n" + prompt,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Full Hugging Face commit SHA")
    parser.add_argument("--local-dir", type=Path, help="Local snapshot of that revision")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, help="Questions per condition, in file order")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full, lowercase commit SHA")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Token and prompt limits must be positive")
    if args.local_dir and not args.local_dir.is_dir():
        parser.error("--local-dir must point to an existing snapshot directory")
    if args.output.suffix != ".jsonl":
        parser.error("--output must end with .jsonl")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a new output name to preserve the existing run")
    return args


def main():
    args = parse_args()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    data = Path(__file__).with_name("prompts.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()][:args.limit]
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    source = args.local_dir or MODEL
    options = {"local_files_only": True} if args.local_dir else {"revision": args.revision}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **options)
    model.to(device).eval()

    # Start with a fresh config so checkpoint sampling defaults cannot affect decoding.
    eos = model.generation_config.eos_token_id
    stop_tokens = eos if isinstance(eos, list) else [eos]
    generation = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
    )
    config = {
        "model": MODEL, "revision": args.revision, "local_snapshot": bool(args.local_dir),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "device": device, "dtype": str(dtype),
        "prompts_sha256": hashlib.sha256(data).hexdigest(), "prompt_count": len(rows),
        "chat_template": tokenizer.chat_template, "instructions": INSTRUCTIONS,
        "conditions": {"baseline": "{prompt}", "instruction": "{instruction}\n{prompt}"},
        "generation": {k: getattr(generation, k) for k in (
            "do_sample", "num_beams", "max_new_tokens", "eos_token_id", "pad_token_id"
        )},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
        file.write("\n")

    with torch.inference_mode(), args.output.open("x", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            for condition, text in variants(row["prompt"]).items():
                # Each prompt starts a fresh conversation using the pinned template.
                messages = [{"role": "user", "content": text}]
                inputs = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                ).to(device)
                result = model.generate(**inputs, generation_config=generation)
                tokens = result[0, inputs["input_ids"].shape[1]:].tolist()
                record = {
                    "id": row["id"], "condition": condition,
                    "output": tokenizer.decode(tokens, skip_special_tokens=True),
                    "new_tokens": len(tokens),
                    "truncated": len(tokens) == args.max_new_tokens and tokens[-1] not in stop_tokens,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
                print(f"[{index}/{len(rows)}] {row['id']} {condition}: {len(tokens)} tokens", flush=True)


if __name__ == "__main__":
    main()
