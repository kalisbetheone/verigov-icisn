"""Replay of answer-cache policies on a query stream (no model calls: fresh answers are precomputed).

Every turn is labelled MISS (fresh RAG answer), EXACT (exact-match hash hit) or SEM (semantic reuse) together
with the question whose stored answer was served (`src`).

Policies
  none        plain RAG
  exact       exact-match hash only
  threshold   exact match + reuse the answer of the nearest stored question if cosine >= lam
  verigov     exact match + reuse the answer of the nearest previously seen phrasing's intent if cosine >= lam;
              a reused phrasing is stored as an alias of that intent (Sect. 3, "Serving path")
  vcache      reimplementation of vCache's per-entry online thresholds (optional exact-match layer); the official
              implementation is in verigov/vcache_official.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from verigov.answers import answers_agree
from verigov.data import Bank

INF = float("inf")
MISS, EXACT, SEM = 0, 1, 2


@dataclass
class Prep:
    uniq: list            # distinct phrasings in order of first appearance
    u: np.ndarray         # [T] phrasing index of each turn
    C: np.ndarray | None  # [U, U] cosine between phrasings (None when prepared with dense=False)
    nn: np.ndarray        # [U] nearest phrasing among those seen earlier (-1: none)
    cs: np.ndarray        # [U] cosine to nn
    cl: np.ndarray        # [T] cluster index (Bank.cid) of each turn
    own: np.ndarray       # [T] is the fresh answer correct
    cache: dict = field(default_factory=dict)
    start: int = 0        # turns before `start` only fill the cache (distractors); losses count from `start`


def prepare(stream: list[str], bank: Bank, dense: bool = True, block: int = 2048) -> Prep:
    """`dense=False` computes only the nearest earlier phrasing, block by block, without keeping the U x U cosine
    matrix (enough for plain RAG, exact match and VeriGov; the threshold and vCache baselines need dense=True)."""
    idx: dict = {}
    for k in stream:
        idx.setdefault(k, len(idx))
    uniq = list(idx)
    n = len(uniq)
    E = np.stack([bank.emb[k] for k in uniq]).astype(np.float32)
    if dense:
        C = E @ E.T
        L = C.copy()
        L[np.triu_indices(n)] = -np.inf                   # only phrasings that appeared earlier
        nn = np.argmax(L, axis=1)
        cs = L[np.arange(n), nn]
    else:
        C = None
        nn = np.zeros(n, dtype=np.int64)
        cs = np.full(n, -np.inf, dtype=np.float32)
        for s in range(0, n, block):
            e = min(n, s + block)
            L = E[s:e] @ E[:e].T
            L[np.arange(e - s)[:, None] <= (np.arange(e)[None, :] - s)] = -np.inf
            nn[s:e] = np.argmax(L, axis=1)
            cs[s:e] = L[np.arange(e - s), nn[s:e]]
    nn[0], cs[0] = -1, -np.inf
    return Prep(uniq=uniq, u=np.array([idx[k] for k in stream], dtype=np.int64), C=C, nn=nn, cs=cs,
                cl=np.array([bank.cid[bank.q[k]["cluster"]] for k in stream], dtype=np.int64),
                own=np.array([bank.own[k] for k in stream], dtype=bool))


def ceiling(P: Prep) -> float:
    """Same-intent reuse ceiling: share of turns whose cluster already appeared earlier."""
    _, first = np.unique(P.cl, return_index=True)
    return 1.0 - len(first) / max(len(P.cl), 1)


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str = "verigov"      # none | exact | threshold | verigov | vcache
    lam: float = INF           # cosine threshold (threshold, verigov)
    exact: bool = True         # vcache: exact-match layer in front
    delta: float = 0.05        # vcache
    min_obs: int = 2           # vcache


def sim_verigov(P: Prep, pol: Policy) -> dict:
    """Every seen phrasing is an alias of exactly one intent, so the nearest earlier phrasing (P.nn) does not
    depend on the threshold; only the assignment of intents does."""
    T, U = len(P.u), len(P.uniq)
    kind = np.zeros(T, dtype=np.int8)
    src = np.empty(T, dtype=np.int64)
    emb = np.zeros(T, dtype=bool)
    intent = [-1] * U
    first: list[int] = []                                 # answer served by each intent: its first phrasing
    nn, cs, lam = P.nn.tolist(), P.cs.tolist(), pol.lam
    for t, u in enumerate(P.u.tolist()):
        i = intent[u]
        if i >= 0:                                        # exact repeat of a known phrasing
            kind[t], src[t] = EXACT, first[i]
            continue
        emb[t] = True
        if nn[u] >= 0 and cs[u] >= lam:                   # same intent as the nearest earlier phrasing
            i = intent[u] = intent[nn[u]]
            kind[t], src[t] = SEM, first[i]
        else:                                             # new intent: retrieve and generate
            intent[u] = len(first)
            first.append(u)
            src[t] = u
    return {"kind": kind, "src": src, "emb": emb}


def fit_logistic(s: np.ndarray, y: np.ndarray, prior: tuple[float, float], reg: float = 1.0,
                 iters: int = 25) -> tuple[float, float]:
    """MAP logistic regression P(y=1 | s) = sigmoid(a + b s) with a Gaussian prior around `prior` (Newton)."""
    a, b = prior
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a + b * s)))
        g_a = np.sum(y - p) - reg * (a - prior[0])
        g_b = np.sum((y - p) * s) - reg * (b - prior[1])
        w = p * (1 - p)
        h_aa, h_bb, h_ab = -np.sum(w) - reg, -np.sum(w * s * s) - reg, -np.sum(w * s)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-6:
            break
    return float(a), float(b)


def vcache_prior(preps: list[Prep], bank: Bank) -> tuple[float, float]:
    """Shared prior of the vCache reimplementation: logistic P(agree | cosine) on (phrasing, nearest earlier
    phrasing) pairs of the calibration streams."""
    s, y = [], []
    for P in preps:
        for u in range(1, len(P.uniq)):
            s.append(float(P.cs[u]))
            y.append(answers_agree(bank.ans[P.uniq[int(P.nn[u])]], bank.ans[P.uniq[u]]))
    s, y = np.array(s), np.array(y, dtype=float)
    if len(s) < 4 or y.min() == y.max():
        return (-5.0, 8.0)
    return fit_logistic(s, y, (0.0, 1.0), reg=1e-3)


def sim_store(P: Prep, bank: Bank, pol: Policy, prior: tuple = (-5.0, 8.0)) -> dict:
    """Caches that store generated answers only (no aliases): none, exact, threshold and the vCache
    reimplementation (per-entry logistic P(agree | cosine) learnt online from exploration turns; reuse when
    P >= 1 - delta; a new entry is added only when the fresh answer disagrees with the stored one)."""
    T, U = len(P.u), len(P.uniq)
    kind = np.zeros(T, dtype=np.int8)
    src = np.empty(T, dtype=np.int64)
    emb = np.zeros(T, dtype=bool)
    resp = [-1] * U                                       # exact-match layer: phrasing -> served answer
    stored: list[int] = []
    obs: dict = {}
    z_min = float(np.log((1.0 - pol.delta) / pol.delta)) if pol.kind == "vcache" else 0.0
    for t, u in enumerate(P.u.tolist()):
        if pol.kind == "none":
            src[t] = u
            continue
        if (pol.exact or pol.kind == "exact") and resp[u] >= 0:
            kind[t], src[t] = EXACT, resp[u]
            continue
        hit, j, c = False, -1, -1.0
        if pol.kind != "exact":
            emb[t] = True
            if stored:
                sims = P.C[u, stored]
                k = int(np.argmax(sims))
                j, c = stored[k], float(sims[k])
                if pol.kind == "threshold":
                    hit = c >= pol.lam
                else:
                    o = obs.setdefault(j, ([], []))
                    if len(o[0]) >= pol.min_obs:
                        a, b = fit_logistic(np.array(o[0]), np.array(o[1], dtype=float), prior)
                        hit = bool(a + b * c >= z_min)
        if hit:
            kind[t], src[t] = SEM, j
            resp[u] = j
            continue
        src[t] = u
        resp[u] = u
        if pol.kind == "vcache" and j >= 0:
            ag = answers_agree(bank.ans[P.uniq[j]], bank.ans[P.uniq[u]])
            obs[j][0].append(c)
            obs[j][1].append(float(ag))
            if not ag:
                stored.append(u)
        elif pol.kind != "exact":
            stored.append(u)
    return {"kind": kind, "src": src, "emb": emb}


def simulate(P: Prep, bank: Bank, pol: Policy, prior: tuple = (-5.0, 8.0)) -> dict:
    return sim_verigov(P, pol) if pol.kind == "verigov" else sim_store(P, bank, pol, prior)
