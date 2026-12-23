"""Scoring a replayed stream: reuse, accuracy change, cluster-macro induced error and net loss, latency."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from verigov.cache import EXACT, MISS, SEM, Policy, Prep, ceiling
from verigov.data import Bank

LAT_KEYS = ("t_emb", "t_ret", "t_ret_shared", "t_gen")


def outcome(P: Prep, bank: Bank, S: dict) -> dict:
    """Per turn: is the served answer correct; induced error (served wrong, fresh right); repair (served right,
    fresh wrong); net loss = induced - repair = own - served."""
    srv = P.own.copy()
    d = np.nonzero(S["src"] != P.u)[0]
    if len(d):
        uq = P.uniq
        srv[d] = [bank.ok(uq[s], uq[u]) for s, u in zip(S["src"][d].tolist(), P.u[d].tolist(), strict=True)]
    ind = P.own & ~srv
    fix = ~P.own & srv
    return {"served": srv, "induced": ind, "fix": fix, "net": ind.astype(float) - fix.astype(float)}


def cluster_frac(cl: np.ndarray, loss: np.ndarray, n_cl: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean loss of each cluster over its turns, number of turns of the cluster)."""
    den = np.bincount(cl, minlength=n_cl).astype(float)
    num = np.bincount(cl, weights=loss.astype(float), minlength=n_cl)
    return np.divide(num, den, out=np.zeros(n_cl), where=den > 0), den


def macro_risk(cl: np.ndarray, loss: np.ndarray, n_cl: int) -> float:
    """Average within each cluster, then uniformly over the clusters present in the stream."""
    fr, den = cluster_frac(cl, loss, n_cl)
    return float(fr[den > 0].mean()) if (den > 0).any() else 0.0


@dataclass
class Latency:
    """Per-question step times (seconds); unmeasured questions use the step means. `t_search` and `t_exact` are
    the nearest-neighbour search and hash lookup times."""
    rows: dict
    t_search: float = 0.0
    t_exact: float = 0.0

    def __post_init__(self):
        self.mean = {k: float(np.mean([r[k] for r in self.rows.values()])) for k in LAT_KEYS}

    def arrays(self, P: Prep) -> dict:
        if "lat" not in P.cache:
            per_u = {k: np.array([float(self.rows[q][k]) if q in self.rows else self.mean[k] for q in P.uniq])
                     for k in LAT_KEYS}
            P.cache["lat"] = {k: v[P.u] for k, v in per_u.items()}
        return P.cache["lat"]


def metrics(P: Prep, bank: Bank, pol: Policy, S: dict, lat: Latency | None = None) -> dict:
    O = outcome(P, bank, S)
    kind = S["kind"]
    hit = kind != MISS
    n_cl = len(bank.cid)
    macro_net = macro_risk(P.cl, O["net"], n_cl)
    src_cl = np.array([bank.cid[bank.q[P.uniq[s]]["cluster"]] for s in S["src"].tolist()], dtype=np.int64)
    cross = hit & (src_cl != P.cl)                        # served the answer of a question from another cluster
    m = {"turns": len(P.u), "unique": len(P.uniq), "ceiling": ceiling(P), "reuse": float(hit.mean()),
         "reuse_exact": float((kind == EXACT).mean()), "reuse_sem": float((kind == SEM).mean()),
         "acc": float(O["served"].mean()), "acc_fresh": float(P.own.mean()),
         "delta_acc": float(O["served"].mean() - P.own.mean()), "delta_acc_macro": -macro_net,
         "induced": float(O["induced"].mean()), "fix": float(O["fix"].mean()),
         "macro_induced": macro_risk(P.cl, O["induced"], n_cl), "macro_net": macro_net,
         "macro_own": macro_risk(P.cl, P.own, n_cl), "llm_calls": float((~hit).mean()),
         "cross_intent": float(cross.mean()), "cross_intent_both_wrong": float((cross & ~P.own & ~O["served"]).mean()),
         "cross_intent_correct": float((cross & O["served"]).mean())}
    if lat is not None:
        a = lat.arrays(P)
        gen = ~hit
        if pol.kind in ("none", "exact"):                 # no embedding needed for lookup: retrieval embeds itself
            L = np.where(gen, a["t_ret"] + a["t_gen"], 0.0) + (lat.t_exact if pol.kind == "exact" else 0.0)
        else:                                             # retrieval reuses the lookup embedding
            look = np.where(S["emb"], a["t_emb"] + lat.t_search, 0.0)
            L = lat.t_exact + look + np.where(gen, a["t_ret_shared"] + a["t_gen"], 0.0)
        m.update(lat_mean=float(L.mean()), lat_p50=float(np.percentile(L, 50)), lat_p95=float(np.percentile(L, 95)))
    return m


def aggregate(per_split: list[list[dict]]) -> dict:
    """Mean of every metric over all test streams; for the accuracy change also the standard error over splits
    (std of the per-split means / sqrt(#splits))."""
    ms = [m for g in per_split for m in g]
    out = {k: float(np.mean([m[k] for m in ms])) for k in ms[0] if isinstance(ms[0][k], (int, float))}
    by = np.array([np.mean([m["delta_acc"] for m in g]) for g in per_split])
    out.update(n_streams=len(ms),
               delta_acc_se=float(by.std(ddof=1) / np.sqrt(len(by))) if len(by) > 1 else None)
    return out
