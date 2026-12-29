"""Record the last prompt position from all 28 Qwen2.5 decoder blocks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

from protocol import MODEL, REVISION, ROOT, SEED, WEIGHTS_SHA256, sha256, variants
from score import check_protocol, read_jsonl

OLD = ROOT / "results" / "v0.2"
LAYERS, WIDTH = 28, 1536


def inputs():
    """Pass only the original prompt or its instructed variant to the tokenizer."""
    for line in (ROOT / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for condition, question in variants(row["prompt"]).items():
            yield row["id"], condition, question


def snapshot(local_dir, reference):
    if local_dir is None:
        from huggingface_hub import snapshot_download
        local_dir = Path(snapshot_download(MODEL, revision=REVISION,
                                           allow_patterns=["*.json", "*.txt", "model.safetensors"]))
    hashes = {name: sha256(local_dir / name) for name in reference["snapshot_sha256"]}
    if hashes != reference["snapshot_sha256"] or hashes["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("The checkpoint or tokenizer differs from v0.2")
    return local_dir


def capture(model, batch, trace=False):
    """Hooks see the unnormalized block outputs, including the last block."""
    import torch
    slots = {}

    def save(number):
        def capture_output(module, args, output):
            if number in slots or output.ndim != 3 or output.shape[0] != 1:
                raise ValueError("Unexpected block call or shape")
            slots[number] = output[0, -1, :].clone()
        return capture_output

    hooks = [block.register_forward_hook(save(n)) for n, block in enumerate(model.layers, 1)]
    try:
        out = model(**batch, use_cache=False, output_hidden_states=True, return_dict=True)
    finally:
        for hook in hooks:
            hook.remove()
    if list(slots) != list(range(1, LAYERS + 1)) or len(out.hidden_states) != LAYERS + 1:
        raise ValueError("Expected 28 consecutive blocks plus the embedding")
    states = torch.stack(list(slots.values()))
    # Transformers 4.57.6 returns embedding, blocks 1–27 and the final normalized state.
    check = torch.stack([h[0, -1] for h in out.hidden_states[1:-1]])
    if not torch.equal(states[:-1], check):
        raise ValueError("Block numbering disagrees with Transformers hidden states")
    normalized = model.norm(states[-1].reshape(1, 1, -1))[0, 0]
    final = out.last_hidden_state[0, -1]
    torch.testing.assert_close(normalized, final, rtol=0.002, atol=0.002)
    if states.shape != (LAYERS, WIDTH) or not torch.isfinite(states).all().item():
        raise ValueError("Invalid state matrix")
    if trace:
        print("Input IDs", tuple(batch["input_ids"].shape))
        print("Embedding", tuple(out.hidden_states[0].shape), "(excluded)")
        print("Last-position block outputs", tuple(states.shape))
        for n in (1, 14, 28):
            vector = states[n - 1].float()
            print(f"Block {n:2d}  L2 norm {vector.norm().item():.4f}  first 5 values {vector[:5].tolist()}")
    return states.cpu().numpy(), (normalized - final).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, help="Path to the pinned local snapshot")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--trace", metavar="ID", help="Inspect one original prompt without writing files")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "states")
    args = parser.parse_args()
    data = list(inputs())
    if args.trace:
        data = [r for r in data if r[0] == args.trace and r[1] == "baseline"]
        if not data:
            parser.error("Unknown prompt ID")
    elif args.output.exists() and any((args.output / f).exists()
                                     for f in ("hidden.npy", "inputs.csv", "extraction.json")):
        parser.error("Select a new --output directory to avoid overwriting vectors")
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref = json.loads((OLD / "qwen25.json").read_text(encoding="utf-8"))
    if (ref["revision"] != REVISION or ref["model"] != MODEL or
            sha256(ROOT / "prompts.jsonl") != ref["prompts_sha256"]):
        raise ValueError("Different checkpoint revision or questions")
    raw = read_jsonl(OLD / "qwen25.jsonl")
    check_protocol(ref, raw)
    counts = {(r["id"], r["condition"]): r["input_tokens"] for r in raw}
    source = snapshot(args.local_dir, ref)
    torch.manual_seed(SEED)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if tokenizer.chat_template != ref["chat_template"]:
        raise ValueError("Different chat template")
    lm = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, local_files_only=True)
    model = lm.model.to(args.device).eval()
    vectors, manifest, errors = [], [], []
    with torch.inference_mode():
        for i, (prompt_id, condition, text) in enumerate(data):
            batch = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt",
            ).to(args.device)
            tokens = batch["input_ids"][0].tolist()
            if len(tokens) != counts[prompt_id, condition]:
                raise ValueError(f"Token count changed for {prompt_id} / {condition}")
            if args.trace:
                print(text)
                print("Prompt ends with", repr(tokenizer.decode(tokens[-6:])), "· last ID", tokens[-1])
            states, error = capture(model, batch, trace=bool(args.trace))
            vectors.append(states)
            errors.append(error)
            manifest.append(dict(index=i, id=prompt_id, condition=condition, tokens=len(tokens),
                                 final_token=tokens[-1],
                                 ids_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()))
            if (i + 1) % 10 == 0:
                print(f"Extracted {i + 1}/{len(data)}", flush=True)
    if args.trace:
        return
    matrix = np.stack(vectors)
    if matrix.shape != (80, LAYERS, WIDTH):
        raise ValueError("Expected 80 paired inputs")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "hidden.npy").open("xb") as file:
        np.save(file, matrix, allow_pickle=False)
    with (folder / "inputs.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    meta = dict(model=MODEL, revision=REVISION, snapshot_sha256=ref["snapshot_sha256"],
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                transformers=transformers.__version__, device=args.device, dtype=str(matrix.dtype),
                shape=list(matrix.shape), axes=["input", "block_1_to_28", "feature"],
                position="final chat-template token before generation", final_rmsnorm=False,
                max_norm_check_error=max(errors), prompts_sha256=ref["prompts_sha256"],
                inputs_sha256=sha256(folder / "inputs.csv"), hidden_sha256=sha256(folder / "hidden.npy"))
    with (folder / "extraction.json").open("x", encoding="utf-8") as file:
        print(json.dumps(meta, indent=2), file=file)
    print(matrix.shape, matrix.dtype, "Largest normalization error", max(errors))


if __name__ == "__main__":
    main()
