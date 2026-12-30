"""Apply the frozen v0.4 instructed readouts to free-generation prompt states."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from analyze_matched import read_data
from analyze_states import unit_vectors
from free_cases import ARMS
from generate_free import parameters
from matched_cases import RESULTS as OLD


@lru_cache(maxsize=1)
def readouts():
    rows, vectors = read_data(OLD)
    keep = [i for i, r in enumerate(rows) if r["condition"] == "instruction"]
    labels = np.array([rows[i]["label"] for i in keep])
    if np.bincount(labels).tolist() != [80, 80]:
        raise ValueError("Expected the balanced v0.4 instructed split")
    # In this balanced set all v0.4 weights are one and the signed label mean is zero.
    x = vectors[keep]
    means = x.mean(axis=0)
    weights, scales = [], []
    for j in range(28):
        z = x[:, j] - means[j]
        beta = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), 2.*labels - 1)
        weights.append(beta)
        scales.append(np.std(z @ beta))
    return means, np.stack(weights), np.array(scales)


def signals(states):
    """One item per arm. Both readouts use only old training data."""
    means, weights, scales = readouts()
    center, axis, _, step = parameters()
    x = states.astype(np.float64)
    if x.shape != (len(ARMS), 28, 1536) or not np.isfinite(x).all():
        raise ValueError("Unexpected layer stack")
    margin = ((unit_vectors(x) - means) * weights).sum(-1) / scales
    projection = (x[:, 17] - center) @ axis / (step / 2)
    delta = np.linalg.norm(x - x[:1], axis=-1)
    return {arm: dict(margin=margin[i].round(5).tolist(),
                      projection=round(float(projection[i]), 5), delta=delta[i].round(5).tolist())
            for i, arm in enumerate(ARMS)}


def from_archive(source: Path):
    arrays = [np.load(source / (arm + ".npy"), mmap_mode="r", allow_pickle=False) for arm in ARMS]
    if any(x.shape != (104, 28, 1536) for x in arrays):
        raise ValueError("Missing prompt states")
    for item in zip(*arrays, strict=True):
        yield signals(np.stack(item))
