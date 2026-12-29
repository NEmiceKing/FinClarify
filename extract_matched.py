"""Audit v0.4 chat-template lengths before extracting prompt-only decoder states."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

from extract_states import LAYERS, OLD, WIDTH, capture, snapshot
from matched_cases import DATA, inputs, validate_lengths, verify
from protocol import MODEL, REVISION, ROOT, SEED, sha256


def tokenize(tokenizer):
    batches, manifest = [], []
    for i, (qid, cond, text) in enumerate(inputs()):
        batch = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        ids = batch["input_ids"][0].tolist()
        if not batch["attention_mask"].all().item():
            raise ValueError("Padding is not permitted")
        batches.append(batch)
        manifest.append(dict(index=i, id=qid, condition=cond, tokens=len(ids),
                             final_token=ids[-1],
                             ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    pairs = validate_lengths(manifest)
    lengths = [x[0] for x in pairs.values()]
    print(f"{len(pairs)}/{len(pairs)} matched pairs · {min(lengths)}–{max(lengths)} tokens "
          "· maximum within-pair gap 0", flush=True)
    return batches, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, help="Pinned Qwen2.5-1.5B-Instruct snapshot")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "matched-states")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify token counts and display one pair without loading the model")
    args = parser.parse_args()
    verify()
    folder = args.output
    if not args.check_only and any((folder / name).exists()
                                   for name in ("inputs.csv", "hidden.npy", "extraction.json")):
        parser.error("Choose a new output directory to preserve the existing run")

    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if ref["revision"] != REVISION or ref["model"] != MODEL:
        raise ValueError("Unexpected reference checkpoint")
    source = snapshot(args.local_dir, ref)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if tokenizer.chat_template != ref["chat_template"]:
        raise ValueError("Unexpected chat template")
    batches, manifest = tokenize(tokenizer)
    for row, (_, _, text) in zip(manifest, inputs(), strict=True):
        if row["id"].startswith("shares-zh-q1-") and row["condition"] == "baseline":
            print(row["id"], row["tokens"], text, flush=True)
    if args.check_only:
        return

    torch.manual_seed(SEED)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, local_files_only=True)
    model = lm.model.to(args.device).eval()
    vectors, errors = [], []
    with torch.inference_mode():
        for n, batch in enumerate(batches, 1):
            states, error = capture(model, batch.to(args.device))
            vectors.append(states)
            errors.append(error)
            if n % 40 == 0:
                print(f"Extracted {n}/{len(batches)}", flush=True)
    matrix = np.stack(vectors)
    if matrix.shape != (320, LAYERS, WIDTH):
        raise ValueError("Incomplete archive")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "inputs.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    with (folder / "hidden.npy").open("xb") as file:
        np.save(file, matrix, allow_pickle=False)
    meta = dict(model=MODEL, revision=REVISION, snapshot_sha256=ref["snapshot_sha256"],
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                transformers=transformers.__version__, device=args.device, dtype=str(matrix.dtype),
                seed=SEED, shape=list(matrix.shape), axes=["input", "block_1_to_28", "feature"],
                position="final chat-template token before generation", final_rmsnorm=False,
                max_norm_check_error=max(errors), prompts_sha256=sha256(DATA / "prompts.jsonl"),
                inputs_sha256=sha256(folder / "inputs.csv"), hidden_sha256=sha256(folder / "hidden.npy"))
    with (folder / "extraction.json").open("x", encoding="utf-8") as file:
        print(json.dumps(meta, indent=2), file=file)
    print(matrix.shape, matrix.dtype, "Largest normalization error", max(errors))


if __name__ == "__main__":
    main()
