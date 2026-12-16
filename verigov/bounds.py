"""p-values for H0: E[X] >= m0 with X in [0, 1] (Sect. 3 of the paper)."""

from __future__ import annotations

import numpy as np


def betting_pvalue(x, m0: float, alpha: float = 0.1, seed: int = 0, c: float = 0.75) -> float:
    """Variance-adaptive betting p-value (Waudby-Smith and Ramdas, 2024).

    Units are visited in a random order fixed by `seed`. The wealth K_t = prod_{i<=t} (1 - eta_i (x_i - m0)) uses
    bets eta_i in [0, c / (1 - m0)] that depend only on x_1..x_{i-1}, so every factor is >= 1 - c > 0 and has
    conditional mean <= 1 under H0; K is a nonnegative supermartingale and Ville's inequality makes
    min(1, 1 / max_t K_t) a valid p-value.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0 or not (0.0 < m0 < 1.0):
        return 1.0
    x = np.clip(x, 0.0, 1.0)
    x = x[np.random.default_rng(seed).permutation(n)]
    lam_max = c / (1.0 - m0)
    s, s2, k = 0.5, 0.25 + 0.25, 1                       # prior pseudo-observation: mean 1/2, variance 1/4
    log_k, best = 0.0, 0.0
    for xi in x:
        var = max(s2 / k - (s / k) ** 2, 1e-6)
        lam = min(lam_max, float(np.sqrt(2.0 * np.log(1.0 / alpha) / (n * var))))
        log_k += float(np.log1p(-lam * (xi - m0)))
        best = max(best, log_k)
        s, s2, k = s + xi, s2 + xi * xi, k + 1
    return float(min(1.0, np.exp(-best)))


def hb_pvalue(risk_hat: float, n: int, eps: float) -> float:
    """Hoeffding-Bentkus p-value of RCPS (Bates et al., 2021) for H0: R >= eps given the mean of n losses in [0, 1].
    Used for the induced-error-only baseline and to show that this bound cannot certify a 1-point margin."""
    from scipy.stats import binom

    r_hat = float(risk_hat)
    if r_hat >= eps:
        return 1.0
    r = min(r_hat, eps)
    h = (r * np.log(r / eps) if r > 0 else 0.0) + ((1 - r) * np.log((1 - r) / (1 - eps)) if r < 1 else 0.0)
    p = min(float(np.exp(-n * h)), float(np.e * binom.cdf(np.ceil(n * r_hat), n, eps)))
    return min(p, 1.0)
