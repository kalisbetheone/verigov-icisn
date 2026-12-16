"""Query streams built from question clusters."""

from __future__ import annotations

import random

import numpy as np


def n_clusters(pool: list[dict]) -> int:
    return len({q["cluster"] for q in pool})


def cluster_subset(pool: list[dict], n: int, seed: int) -> list[dict]:
    """A random subset of n clusters of `pool`, keeping every phrasing of each chosen cluster."""
    cl = sorted({q["cluster"] for q in pool})
    if n >= len(cl):
        return pool
    keep = set(random.Random(seed).sample(cl, n))
    return [q for q in pool if q["cluster"] in keep]


def zipf_stream(pool: list[dict], steps: int, s: float, seed: int) -> list[str]:
    """Clusters drawn by a Zipf law over a random popularity ranking; a phrasing is drawn uniformly within the
    cluster, so popular clusters produce many exact repeats."""
    rng = random.Random(seed)
    by_c: dict[str, list[str]] = {}
    for q in pool:
        by_c.setdefault(q["cluster"], []).append(q["qid"])
    clusters = sorted(by_c)
    rng.shuffle(clusters)
    w = np.array([1.0 / (r + 1) ** s for r in range(len(clusters))])
    w /= w.sum()
    picks = np.random.default_rng(seed).choice(len(clusters), size=steps, p=w)
    return [rng.choice(sorted(by_c[clusters[i]])) for i in picks]


def make_stream(pool: list[dict], kind: str, seed: int, turns_per_cluster: float = 3.333,
                zipf_s: float = 1.1) -> list[str]:
    """'zipf': Zipf stream with `turns_per_cluster` turns per cluster on average. 'para': every phrasing exactly
    once, in random order (no exact repeats)."""
    if kind == "zipf":
        return zipf_stream(pool, max(1, round(turns_per_cluster * n_clusters(pool))), zipf_s, seed)
    if kind != "para":
        raise ValueError(kind)
    ids = sorted(q["qid"] for q in pool)
    random.Random(seed).shuffle(ids)
    return ids
