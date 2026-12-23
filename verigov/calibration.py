"""Cluster-level calibration of the cosine threshold (Sect. 3, "Cluster calibration").

For each threshold on a strict-to-loose grid, the calibration streams are replayed and every calibration
cluster yields its mean net loss and induced error. A threshold is certified when its p-value is <= delta;
thresholds are tested in a fixed sequence that stops at the first failure, and the certified threshold with the
most calibration reuse is selected (lambda = inf, exact matching only, is always valid).

Risks
  "net+ind"  net loss <= m and induced error <= eps_ind, combined by an intersection-union test (paper default)
  "net"      net loss <= m only
  "ind"      induced error <= eps only (the baseline that fails on PopQA)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from verigov.bounds import betting_pvalue, hb_pvalue
from verigov.cache import INF, MISS, Policy, Prep, simulate
from verigov.data import Bank
from verigov.evaluate import cluster_frac, outcome


def lam_grid(preps: list[Prep], n_grid: int = 40, min_cos: float = 0.5) -> list[float]:
    """[inf] followed by quantiles of the observed nearest-neighbour cosines >= min_cos, strict to loose."""
    c = np.concatenate([p.cs[np.isfinite(p.cs)] for p in preps])
    c = c[c >= min_cos]
    if not len(c):
        return [INF]
    g = np.unique(np.quantile(c, np.linspace(0.0, 1.0, n_grid + 1)))
    return [INF] + [float(x) for x in g[::-1]]


def cluster_losses(preps: list[Prep], bank: Bank, pol: Policy) -> dict:
    """Per calibration cluster: induced error, repair and net loss, each the mean over the calibration streams
    containing the cluster of the share of its turns with that event; plus the mean reuse rate."""
    n_cl = len(bank.cid)
    t_ind, t_fix, cnt = np.zeros(n_cl), np.zeros(n_cl), np.zeros(n_cl)
    reuse = []
    for P in preps:
        S = simulate(P, bank, pol)
        O = outcome(P, bank, S)
        a = P.start                                       # turns before `start` only fill the cache
        fr_ind, den = cluster_frac(P.cl[a:], O["induced"][a:], n_cl)
        t_ind += fr_ind
        t_fix += cluster_frac(P.cl[a:], O["fix"][a:], n_cl)[0]
        cnt += den > 0
        reuse.append(float((S["kind"][a:] != MISS).mean()))
    seen = cnt > 0
    ind, fix = t_ind[seen] / cnt[seen], t_fix[seen] / cnt[seen]
    return {"induced": ind, "fix": fix, "net": ind - fix, "n": int(seen.sum()), "reuse": float(np.mean(reuse))}


def _pvalue(x: np.ndarray, m0: float, bound: str, delta: float) -> float:
    """p-value for H0: E[x] >= m0, x in [0, 1]."""
    if len(x) == 0:
        return 1.0
    if bound == "bet":
        return betting_pvalue(x, m0, alpha=delta, seed=0)
    if bound == "hb":
        return hb_pvalue(float(x.mean()), len(x), m0)
    raise ValueError(bound)


def risk_and_pvalue(u: dict, risk: str, target: float, bound: str, delta: float,
                    eps_ind: float | None = None) -> tuple[float, float]:
    net = u["net"]
    if risk == "ind":
        return float(u["induced"].mean()), _pvalue(u["induced"], target, bound, delta)
    p_net = _pvalue((net + 1.0) / 2.0, (1.0 + target) / 2.0, bound, delta)     # net in [-1, 1] -> [0, 1]
    if risk == "net":
        return float(net.mean()), p_net
    if risk == "net+ind":
        return float(net.mean()), max(p_net, _pvalue(u["induced"], float(eps_ind), bound, delta))
    raise ValueError(risk)


def calibrate(preps: list[Prep], bank: Bank, targets: list[float], risk: str = "net+ind", bound: str = "bet",
              delta: float = 0.1, eps_ind: float | None = 0.05, n_grid: int = 40, min_cos: float = 0.5,
              base: Policy | None = None, grid: list[float] | None = None) -> dict[float, dict]:
    """Returns {target: {lam, risk_cal, reuse_cal, n_units}} for every target level (m, or eps for 'ind').
    `grid`: a fixed strict-to-loose threshold grid starting with inf (default: quantiles of the calibration
    cosines, see lam_grid; the quantiles use only cosines, not losses)."""
    base = base or Policy("VeriGov", kind="verigov")
    grid = grid if grid is not None else lam_grid(preps, n_grid, min_cos)
    targets = sorted(float(e) for e in targets)
    u0 = cluster_losses(preps, bank, replace(base, lam=INF))
    r0 = float(u0["induced" if risk == "ind" else "net"].mean())
    best = {e: {"lam": INF, "risk_cal": r0, "reuse_cal": u0["reuse"], "n_units": u0["n"]} for e in targets}
    alive = set(targets)
    for lam in grid[1:]:
        u = cluster_losses(preps, bank, replace(base, lam=lam))
        for e in sorted(alive):
            r, pv = risk_and_pvalue(u, risk, e, bound, delta, eps_ind)
            if pv <= delta:
                if u["reuse"] > best[e]["reuse_cal"]:
                    best[e] = {"lam": lam, "risk_cal": r, "reuse_cal": u["reuse"], "n_units": u["n"]}
            else:
                alive.discard(e)                          # fixed-sequence testing: stop at the first failure
        if not alive:
            break
    return best
