"""Free replies with an edit at the final prompt token only. Supports local demo inference."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from challenge import V6, table
from extract_challenge import checkpoint, digest, encode, environment
from free_cases import ARMS, BRANCHES, DATA, RESULTS, verify
from intervene import BLOCK, directions
from matched_cases import encoded
from protocol import BUDGET, CONTEXT, ROOT, sha256, variants
from score import read_jsonl


def parameters():
    train = np.load(V6 / "calibration.npy", allow_pickle=False)
    means, axis, random, step = directions(train, table(V6 / "calibration.csv"))
    return means.mean(0), axis, random, float(step)


def trim(ids, stops):
    for i, token in enumerate(ids):
        if token in stops:
            return ids[:i], token
    if len(ids) != BUDGET:
        raise ValueError("Unexpected stop before token limit")
    return ids, None


class Engine:
    """Generate all comparison arms in one batch. One instance serves one request at a time."""

    def __init__(self, local_dir, device="mps"):
        import torch
        from transformers import GenerationConfig
        verify()
        self.device = device
        self.tok, self.lm, self.ref = checkpoint(local_dir, device)
        mean, direction, random, self.step = parameters()
        self.center, self.axis, self.random = [
            torch.as_tensor(v, device=device, dtype=torch.float32) for v in (mean, direction, random)]
        self.stops = self.lm.generation_config.eos_token_id
        if isinstance(self.stops, int):
            self.stops = [self.stops]
        self.config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
                                       max_new_tokens=BUDGET, use_cache=True,
                                       eos_token_id=self.stops, pad_token_id=self.tok.pad_token_id)

    def tokens(self, prompt):
        ids = encode(self.tok, variants(prompt)["instruction"])
        if len(ids) + BUDGET > CONTEXT:
            raise ValueError("Prompt exceeds the context budget")
        return ids

    def generate(self, prompts):
        import torch
        ids = [self.tokens(p) for p in prompts]
        if len({len(row) for row in ids}) != 1:
            raise ValueError("Prompts must have matching full input lengths")
        length, k = len(ids[0]), len(BRANCHES)
        x = torch.tensor(ids, device=self.device).repeat_interleave(k, 0)
        slots = {}

        def save(block):
            def hook(module, args, h):
                if h.shape[1] != length:
                    return  # Leave every autoregressive step alone.
                if block in slots:
                    raise ValueError("More than one prefill")
                if block == BLOCK:
                    h = h.clone()
                    z = h[:, -1, :].float().reshape(len(ids), k, -1).clone()
                    z[:, 1] += self.step * self.axis
                    distance = ((z[:, 2] - self.center) * self.axis).sum(-1, keepdim=True)
                    z[:, 2] -= distance * self.axis
                    z[:, 3] += self.step * self.random
                    z[:, 4] += 0 * self.axis
                    h[:, -1, :] = z.reshape(len(ids)*k, -1).to(h.dtype)
                slots[block] = h[:, -1].clone()
                return h
            return hook

        with torch.inference_mode():
            handles = [layer.register_forward_hook(save(j)) for j, layer in enumerate(self.lm.model.layers, 1)]
            try:
                output = self.lm.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                          generation_config=self.config)
            finally:
                for handle in handles:
                    handle.remove()
            if list(slots) != list(range(1, 29)):
                raise ValueError("Missing decoder block")
            matrix = torch.stack(list(slots.values()), dim=1).cpu().numpy()
            states = matrix.reshape(len(ids), k, 28, 1536)
            generated = output[:, length:].reshape(len(ids), k, -1).tolist()
        if not np.isfinite(states).all() or not np.array_equal(states[:, 0], states[:, -1]):
            raise ValueError("No-op states or finite-value check failed")
        if not np.all(states[:, :1, :17] == states[:, :, :17]):
            raise ValueError("An earlier layer changed")
        examples = []
        for tokens, replies in zip(ids, generated, strict=True):
            if replies[0] != replies[-1]:
                raise ValueError("No-op changed greedy decoding")
            row = dict(input_tokens=len(tokens), ids_sha256=digest(tokens), noop_equal=True, arms={})
            for arm, reply in zip(ARMS, replies[:-1], strict=True):
                tokens_out, end = trim(reply, self.stops)
                text = self.tok.decode(tokens_out, skip_special_tokens=True)
                row["arms"][arm] = dict(text=text, tokens=len(tokens_out), stop=end,
                                        truncated=end is None, output_ids_sha256=digest(tokens_out))
            examples.append(row)
        return examples, states[:, :-1].copy()


def generate(engine, folder, cache):
    prompts = read_jsonl(DATA / "prompts.jsonl")
    inputs = [engine.tokens(p["prompt"]) for p in prompts]
    for i in range(0, len(prompts), 2):
        if len(inputs[i]) != len(inputs[i+1]):
            raise ValueError(f"Token mismatch at {i}")
    print("52/52 fact pairs matched · 104 prompts · 5 branches", flush=True)
    start = monotonic()
    cache.mkdir(parents=True, exist_ok=True)
    signature = [sha256(Path(__file__)), sha256(RESULTS / "frozen.json"), engine.device]
    records, saved = [], []
    for i in range(0, len(prompts), 2):
        pair = prompts[i:i+2]
        file = cache / f"{i//2:03d}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as prior:
                if list(prior["signature"]) != signature:
                    raise ValueError("Use a fresh cache after a protocol or device change")
                rows, states = json.loads(prior["rows"].item()), prior["states"]
        else:
            rows, states = engine.generate([item["prompt"] for item in pair])
            tmp = file.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, rows=json.dumps(rows), states=states, signature=signature)
            tmp.replace(file)
        for j, (p, r) in enumerate(zip(pair, rows, strict=True)):
            if r["ids_sha256"] != digest(inputs[i+j]):
                raise ValueError("Input order differs from cache")
            records.append(dict(id=p["id"], **r))
        saved.append(states)
        print(f"Pair {i//2+1}/52 · {pair[0]['id']} · {monotonic()-start:.1f}s", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "responses.jsonl").write_bytes(encoded(records))
    matrix = np.concatenate(saved)
    files = ["responses.jsonl"]
    for j, arm in enumerate(ARMS):
        files.append(f"{arm}.npy")
        np.save(folder / files[-1], matrix[:, j], allow_pickle=False)
    meta = environment(engine.device, engine.ref)
    meta.update(prompts_sha256=sha256(DATA / "prompts.jsonl"), block=BLOCK, step=engine.step,
                branches=BRANCHES, stored_arms=ARMS, input_condition="instruction",
                intervention_position="last prompt token only", dtype=str(matrix.dtype),
                layer_site="block residual before final RMSNorm", per_arm_shape=list(matrix[:, 0].shape),
                decoding="greedy", max_new_tokens=BUDGET, repetition_penalty=1, eos=engine.stops,
                noop_equals_base=all(r["noop_equal"] for r in records),
                sha256={name: sha256(folder / name) for name in files})
    (folder / "run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "free")
    args = parser.parse_args()
    if any((args.output / n).exists() for n in ["responses.jsonl", "run.json", *(a+".npy" for a in ARMS)]):
        parser.error("Choose an unused output directory")
    generate(Engine(args.local_dir, args.device), args.output, args.output.with_name(args.output.name+"-cache"))
