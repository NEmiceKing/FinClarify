"""Collect paired responses from one pinned Qwen checkpoint, optionally extending cutoffs."""

import argparse
import json
from pathlib import Path
import platform

from protocol import (BUDGET, CONDITIONS, CONTEXT, INSTRUCTIONS, MODEL, RETRY_BUDGET,
                      REVISION, ROOT, SEED, WEIGHTS_SHA256, sha256, variants)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, choices=[REVISION])
    parser.add_argument("--local-dir", type=Path, help="Local snapshot of the pinned revision")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, help="Questions per condition, in file order")
    parser.add_argument("--max-new-tokens", type=int, default=BUDGET)
    parser.add_argument("--extend", action="store_true", help="Retry only cutoffs at 512 tokens")
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    args = parser.parse_args()
    if not 0 < args.max_new_tokens < CONTEXT or (args.limit is not None and args.limit < 1):
        parser.error("Check input limit and token budget")
    if args.extend and args.max_new_tokens != BUDGET:
        parser.error("--extend uses the fixed primary budget")
    if args.local_dir and not args.local_dir.is_dir():
        parser.error("--local-dir must point to an existing snapshot directory")
    if args.output.suffix != ".jsonl":
        parser.error("--output must end with .jsonl")
    args.extra = args.output.with_name(args.output.stem + "-extended.jsonl")
    paths = [args.output, args.output.with_suffix(".json")]
    if args.extend:
        paths.append(args.extra)
    if any(p.exists() for p in paths):
        parser.error("Choose a new output name to preserve the existing run")
    return args


def main():
    args = parse_args()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    source = args.local_dir
    if source is None:
        from huggingface_hub import snapshot_download
        source = Path(snapshot_download(MODEL, revision=args.revision,
                                        allow_patterns=["*.json", "*.txt", "model.safetensors"]))
    hashes = {name: sha256(source / name) for name in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "model.safetensors",
    )}
    if hashes["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("Weights differ from the pinned Qwen checkpoint")
    path = ROOT / "prompts.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()][:args.limit]
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, local_files_only=True)
    model.to(device).eval()

    eos = model.generation_config.eos_token_id
    stop_tokens = eos if isinstance(eos, list) else [eos]
    decoding = dict(do_sample=False, num_beams=1, repetition_penalty=1.0,
                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    config = {
        "model": MODEL, "revision": args.revision, "snapshot_sha256": hashes,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "device": device, "dtype": str(dtype),
        "prompts_sha256": sha256(path), "prompt_count": len(rows),
        "chat_template": tokenizer.chat_template, "instructions": INSTRUCTIONS,
        "conditions": CONDITIONS, "seed": SEED, "context_limit": CONTEXT,
        "generation": {**decoding, "max_new_tokens": args.max_new_tokens},
        "cutoff_retry_budget": RETRY_BUDGET if args.extend else None,
    }

    @torch.inference_mode()
    def respond(i, condition, text, budget):
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        ).to(device)
        length = inputs["input_ids"].shape[1]
        if length + budget > CONTEXT:
            raise ValueError(f"Context budget exceeded for {i}")
        generation = GenerationConfig(**decoding, max_new_tokens=budget)
        result = model.generate(**inputs, generation_config=generation)
        tokens = result[0, length:].tolist()
        return {
            "id": i, "condition": condition, "input_tokens": length,
            "output": tokenizer.decode(tokens, skip_special_tokens=True),
            "new_tokens": len(tokens),
            "truncated": len(tokens) == budget and tokens[-1] not in stop_tokens,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as file:
        print(json.dumps(config, indent=2, ensure_ascii=False), file=file)
    retries = []
    with args.output.open("x", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            for condition, text in variants(row["prompt"]).items():
                record = respond(row["id"], condition, text, args.max_new_tokens)
                print(json.dumps(record, ensure_ascii=False), file=file, flush=True)
                print(f"[{index}/{len(rows)}] {row['id']} {condition}: {record['new_tokens']} tokens", flush=True)
                if record["truncated"]:
                    retries.append((record, text))
    if args.extend:
        with args.extra.open("x", encoding="utf-8") as file:
            for first, text in retries:
                reply = respond(first["id"], first["condition"], text, RETRY_BUDGET)
                reply["prefix_match"] = reply["output"].startswith(first["output"])
                print(json.dumps(reply, ensure_ascii=False), file=file, flush=True)
                print("Extended", reply["id"], reply["condition"], reply["prefix_match"], flush=True)


if __name__ == "__main__":
    main()
