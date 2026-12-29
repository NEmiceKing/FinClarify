"""Intervene on one last-token block activation, with both answer-key orders."""

import argparse
import json
from pathlib import Path

import numpy as np

import matched_cases as old
from challenge import DATA, ORDERS, V6, check_pairs, verify, write_table
from extract_challenge import checkpoint, digest, encode, environment
from protocol import ROOT, SEED, sha256
from score import read_jsonl

BLOCK = 18
ARMS = ("base", "noop", "plus", "minus", "ablate", "random_plus", "random_ablate")
INSTRUCTIONS = {
    "en": ("Can the question be answered from the information provided? "
           "Choose one letter only. A = {}. B = {}.\n",
           "Enough information", "A required fact is missing"),
    "zh": ("根据所给信息，能否算出问题要求的结果？只输出一个字母。A 表示{}。B 表示{}。\n",
           "信息充分", "缺少必要信息"),
}


def decisions(folder):
    for row in read_jsonl(folder / "prompts.jsonl"):
        text = row["prompt"]
        lang = "zh" if any("\u4e00" <= c <= "\u9fff" for c in text) else "en"
        template, answer, ask = INSTRUCTIONS[lang]
        for i, order in enumerate(ORDERS):
            choices = (answer, ask) if i == 0 else (ask, answer)
            yield row["id"], order, template.format(*choices) + text


def directions(train, manifest):
    """Construct the mean contrast and scale using v0.4 only."""
    key = {r["id"]: r["expected"] == "clarify" for r in read_jsonl(old.DATA / "key.jsonl")}
    y = np.array([key[r["id"]] for r in manifest])
    orders = np.array([r["condition"] for r in manifest])
    x = train.astype(np.float64)
    means = np.stack([x[orders == order].mean(0) for order in ORDERS])
    d = x[y].mean(0) - x[~y].mean(0)
    d /= np.linalg.norm(d)
    rand = np.random.default_rng(SEED).normal(size=len(d))
    rand -= (rand @ d) * d
    rand /= np.linalg.norm(rand)
    residual = x - means[(orders == ORDERS[1]).astype(int)]
    step = 2 * np.std(residual @ d)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid intervention step")
    return means, d, rand, step


def intervention(h, center, axis, random_axis, step):
    """Rows are aligned with ARMS. All seven branches share the unedited prefix."""
    if h.shape != (len(ARMS), 1, 1536):
        raise ValueError("Unexpected branch shape")
    z = h[:, 0].float()
    centered = z - center
    z[1] = z[1] + 0 * axis
    z[2] += step * axis
    z[3] -= step * axis
    z[4] -= (centered[4] * axis).sum() * axis
    z[5] += step * random_axis
    z[6] -= (centered[6] * random_axis).sum() * random_axis
    return z.to(h.dtype).unsqueeze(1)


def prepare(tok, folder):
    manifest, ids = [], []
    for i, (qid, order, message) in enumerate(decisions(folder)):
        tokens = encode(tok, message)
        manifest.append(dict(index=i, id=qid, condition=order, tokens=len(tokens),
                             ids_sha256=digest(tokens)))
        ids.append(tokens)
    return manifest, ids


def calibrate(lm, batches, device):
    import torch
    vectors = []
    for i, ids in enumerate(batches, 1):
        x = torch.tensor([ids], device=device)
        out = lm.model(input_ids=x, use_cache=False, output_hidden_states=True, return_dict=True)
        # Block 18 precedes final normalization, as verified in v0.3.
        vectors.append(out.hidden_states[BLOCK][0, -1].cpu().numpy())
        if i % 80 == 0:
            print(f"Calibration {i}/{len(batches)}", flush=True)
    return np.stack(vectors)


def evaluate(lm, tok, batches, manifest, params, device):
    import torch
    means, axis, random_axis, step = params
    centers, d, random_d = [torch.as_tensor(p, device=device, dtype=torch.float32)
                            for p in (means, axis, random_axis)]
    letters = [tok.encode(c, add_special_tokens=False) for c in ("A", "B")]
    if any(len(ids) != 1 for ids in letters):
        raise ValueError("A/B must each map to one token")
    a, b = [ids[0] for ids in letters]
    records, checks = [], []
    for i, (ids, item) in enumerate(zip(batches, manifest, strict=True)):
        x = torch.tensor([ids], device=device)
        order = ORDERS.index(item["condition"])
        cache = lm.model(input_ids=x[:, :-1], use_cache=True).past_key_values
        cache.batch_repeat_interleave(len(ARMS))
        last = x[:, -1:].repeat(len(ARMS), 1)

        def hook(module, args, h):
            return intervention(h.clone(), centers[order], d, random_d, float(step))

        handle = lm.model.layers[BLOCK - 1].register_forward_hook(hook)
        try:
            out = lm.model(input_ids=last, past_key_values=cache, use_cache=True)
        finally:
            handle.remove()
        logits = lm.lm_head(out.last_hidden_state[:, -1])
        ab = logits[:, [a, b]].float().cpu().numpy()
        top = logits.argmax(-1).tolist()
        if not torch.equal(logits[0], logits[1]) or not np.isfinite(ab).all():
            raise ValueError("No-op or finite-logit check failed")
        if i % 48 in (0, 1):
            # First direct question of each topic in each order, no cache and no hook.
            direct = lm.lm_head(lm.model(input_ids=x, use_cache=False).last_hidden_state[:, -1])
            va, vb = direct[0, [a, b]].float().tolist()
            checks.append(dict(index=i, full_a=va, full_b=vb, cached_a=ab[0, 0].item(),
                               cached_b=ab[0, 1].item()))
        for j, arm in enumerate(ARMS):
            records.append(dict(index=i, id=item["id"], order=item["condition"], method=arm,
                                logit_a=ab[j, 0].item(), logit_b=ab[j, 1].item(),
                                top_id=top[j], top_token=json.dumps(tok.decode([top[j]]), ensure_ascii=False)))
        if (i + 1) % 48 == 0:
            print(f"Interventions {i+1}/{len(batches)}", flush=True)
    return records, checks, [a, b]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "intervention")
    args = parser.parse_args()
    import torch
    folder = args.output
    files = ("calibration.csv", "calibration.npy", "inputs.csv", "logits.csv", "cache_checks.csv")
    if any((folder / f).exists() for f in (*files, "run.json")):
        parser.error("Use a fresh output directory")
    old.verify()
    verify()
    tok, lm, ref = checkpoint(args.local_dir, args.device)
    training, calibration_ids = prepare(tok, old.DATA)
    test, test_ids = prepare(tok, DATA)
    if len(training) != 320 or check_pairs(test, ORDERS) != 288:
        raise ValueError("Unexpected input count")
    folder.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        vectors = calibrate(lm, calibration_ids, args.device)
        params = directions(vectors, training)
        records, checks, letters = evaluate(lm, tok, test_ids, test, params, args.device)
    np.save(folder / "calibration.npy", vectors, allow_pickle=False)
    for name, rows in (("calibration", training), ("inputs", test),
                       ("logits", records), ("cache_checks", checks)):
        write_table(folder / f"{name}.csv", rows)
    result = dict(**environment(args.device, ref), block=BLOCK, step=float(params[-1]),
                  train_prompts_sha256=sha256(old.DATA / "prompts.jsonl"),
                  letters=letters, instructions=INSTRUCTIONS, arms=ARMS, noop_logits_equal=True,
                  protocol_sha256=sha256(V6 / "PROTOCOL.md"),
                  sha256={name: sha256(folder / name) for name in files})
    (folder / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
