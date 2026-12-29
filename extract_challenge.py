"""Capture block outputs for the direct, synonym and lure variants of v0.5."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

from challenge import DATA, check_pairs, messages, verify, write_table
from extract_states import LAYERS, OLD, WIDTH, capture, snapshot
from protocol import MODEL, REVISION, ROOT, SEED, sha256
from score import CONDITIONS


def checkpoint(local_dir, device, tokenizer_only=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if ref["model"] != MODEL or ref["revision"] != REVISION:
        raise ValueError("Unexpected checkpoint")
    source = snapshot(local_dir, ref)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if tokenizer.chat_template != ref["chat_template"]:
        raise ValueError("Unexpected chat template")
    model = None
    if not tokenizer_only:
        torch.manual_seed(SEED)
        dtype = torch.float16 if device == "mps" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, local_files_only=True)
        model.to(device).eval()
    return tokenizer, model, ref


def encode(tokenizer, text):
    tokens = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=True, add_generation_prompt=True)
    if tokens[-1] != 198:
        raise ValueError("Prompt suffix changed")
    return tokens


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def environment(device, ref):
    import numpy as np
    import torch
    import transformers

    return dict(model=MODEL, revision=REVISION, snapshot_sha256=ref["snapshot_sha256"],
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                transformers=transformers.__version__, device=device, seed=SEED,
                prompts_sha256=sha256(DATA / "prompts.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "challenge-states")
    args = parser.parse_args()
    import numpy as np
    import torch

    verify()
    out = args.output
    filenames = ["inputs.csv", "extraction.json"] + [c + ".npy" for c in CONDITIONS]
    if not args.check_only and any((out / f).exists() for f in filenames):
        parser.error("Choose a fresh output directory")
    tok, lm, ref = checkpoint(args.local_dir, args.device, args.check_only)
    manifest, ids = [], []
    for n, (qid, condition, text) in enumerate(messages()):
        tokens = encode(tok, text)
        manifest.append(dict(index=n // 2, id=qid, condition=condition, tokens=len(tokens),
                             final_token=tokens[-1], ids_sha256=digest(tokens)))
        ids.append(tokens)
    print(check_pairs(manifest), "matched pairs. All input token gaps are zero.", flush=True)
    if args.check_only:
        return
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "inputs.csv", manifest)
    arrays = {c: [] for c in CONDITIONS}
    errors = []
    with torch.inference_mode():
        for n, (r, tokens) in enumerate(zip(manifest, ids, strict=True), 1):
            x = torch.tensor([tokens], device=args.device)
            batch = dict(input_ids=x, attention_mask=torch.ones_like(x))
            vector, error = capture(lm.model, batch)
            arrays[r["condition"]].append(vector)
            errors.append(error)
            if n % 48 == 0:
                print(f"Extracted {n}/{len(ids)}", flush=True)
    for c, rows in arrays.items():
        tensor = np.stack(rows)
        if tensor.shape != (288, LAYERS, WIDTH):
            raise ValueError("Missing vectors")
        np.save(out / f"{c}.npy", tensor, allow_pickle=False)
    hashes = {name: sha256(out / name) for name in filenames if name != "extraction.json"}
    meta = dict(**environment(args.device, ref), dtype=str(tensor.dtype),
                per_condition_shape=list(tensor.shape), sha256=hashes, final_rmsnorm=False,
                position="last chat token before generation", max_norm_check_error=max(errors))
    (out / "extraction.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
