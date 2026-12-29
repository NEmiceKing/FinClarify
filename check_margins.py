"""Post-hoc precision check on close decisions and ablation flips, without a prefix cache."""

import argparse
from pathlib import Path

import numpy as np

from challenge import DATA, V6, table, write_table
from extract_challenge import checkpoint, digest
from intervene import ARMS, BLOCK, directions, prepare
from protocol import ROOT
from score_interventions import check_archive


def selected(rows):
    base = {r["id"]: r["predicted"] for r in rows if r["method"] == "base"}
    return {(r["id"], r["method"]): float(r["score"]) for r in rows
            if abs(float(r["score"])) <= .03125
            or (r["method"] == "ablate" and r["predicted"] != base[r["id"]])}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "margin_checks.csv")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    check_archive(V6)
    chosen = selected(table(V6 / "predictions.csv"))
    tok, lm, _ = checkpoint(args.local_dir, "mps")
    meta, inputs = prepare(tok, DATA)
    means, axis, random_axis, step = directions(np.load(V6 / "calibration.npy", allow_pickle=False),
                                               table(V6 / "calibration.csv"))
    a, b = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]
    checks = []
    with torch.inference_mode():
        for (qid, arm), cached in chosen.items():
            scores = []
            for i, entry in enumerate(meta):
                if entry["id"] != qid:
                    continue
                if digest(inputs[i]) != table(V6 / "inputs.csv")[i]["ids_sha256"]:
                    raise ValueError("Input mismatch")
                order = i % 2

                def edit(module, args, hidden):
                    out = hidden.clone()
                    h = out[0, -1].float()
                    d = torch.as_tensor(random_axis if arm.startswith("random") else axis,
                                        dtype=torch.float32, device="mps")
                    center = torch.as_tensor(means[order], dtype=torch.float32, device="mps")
                    if arm in ("plus", "random_plus", "minus"):
                        h += (-1 if arm == "minus" else 1) * float(step) * d
                    elif arm in ("ablate", "random_ablate"):
                        h -= ((h - center) * d).sum() * d
                    elif arm not in ARMS:
                        raise ValueError(arm)
                    out[0, -1] = h.to(out.dtype)
                    return out

                handle = lm.model.layers[BLOCK-1].register_forward_hook(edit)
                try:
                    x = torch.tensor([inputs[i]], device="mps")
                    out = lm.model(input_ids=x, use_cache=False)
                finally:
                    handle.remove()
                va, vb = lm.lm_head(out.last_hidden_state[:, -1])[0, [a, b]].float().tolist()
                scores.append(vb-va if order == 0 else va-vb)
            first, second = scores
            full = (first + second) / 2
            checks.append(dict(id=qid, method=arm, cached=cached, answer_A=first, answer_B=second,
                               uncached=full, flip=int((cached >= 0) != (full >= 0))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, checks)
    print(len(checks), "checks", sum(r["flip"] for r in checks), "flips")


if __name__ == "__main__":
    main()
