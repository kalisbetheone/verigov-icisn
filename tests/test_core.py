"""Fast unit tests on synthetic data (no data bundle needed): python -m pytest -q"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verigov.answers import answers_agree, is_correct  # noqa: E402
from verigov.bounds import betting_pvalue, hb_pvalue  # noqa: E402
from verigov.cache import EXACT, INF, MISS, SEM, Policy, prepare, simulate  # noqa: E402
from verigov.calibration import calibrate  # noqa: E402
from verigov.data import Bank  # noqa: E402
from verigov.evaluate import metrics, outcome  # noqa: E402
from verigov.streams import make_stream  # noqa: E402


def _bank(correct: list[list[bool]], cos: list[list[float]]) -> Bank:
    """Cluster c has phrasings q{c}_{j}; phrasing j of cluster c has cosine cos[c][j] to the cluster's direction."""
    qs, emb = [], {}
    dim = 2 * len(correct) + 2
    for c, (cc, ss) in enumerate(zip(correct, cos, strict=True)):
        for j, (ok, s) in enumerate(zip(cc, ss, strict=True)):
            v = np.zeros(dim)
            v[2 * c], v[2 * c + 1] = s, np.sqrt(1 - s * s) * (1 if j % 2 else -1)
            qid = f"q{c}_{j}"
            emb[qid] = v.astype(np.float32)
            qs.append({"qid": qid, "cluster": f"c{c}", "text": qid, "gold": [f"g{c}"], "unans": False,
                       "answer": f"g{c}" if ok else "wrong", "correct": ok})
    return Bank(qs, emb)


def test_answers():
    assert is_correct("The Eiffel Tower", ["eiffel tower"])
    assert not is_correct("unanswerable", ["paris"])
    assert is_correct("unanswerable", [], unanswerable=True)
    assert is_correct("January 30, 1933", ["1933-01-30"])
    assert answers_agree("Paris, France", "paris")


def test_bounds_edge_cases():
    assert betting_pvalue([], 0.5) == 1.0
    assert betting_pvalue([0.0, 0.0], 0.0) == 1.0
    assert hb_pvalue(0.06, 600, 0.05) == 1.0
    assert hb_pvalue(0.0, 600, 0.05) < 1e-6


def test_betting_is_valid_at_the_null():
    """Mean exactly at the boundary m0: rejections at level alpha must not exceed alpha (+ Monte Carlo slack)."""
    rng = np.random.default_rng(0)
    m, alpha, n, trials = 0.01, 0.1, 600, 400
    probs, vals = [0.0063, 0.9774, 0.0163], np.array([-1.0, 0.0, 1.0])      # E[L] = 0.01
    rej = sum(betting_pvalue((rng.choice(vals, size=n, p=probs) + 1) / 2, (1 + m) / 2, alpha, seed=t) <= alpha
              for t in range(trials))
    assert rej / trials <= alpha + 0.04


def test_betting_has_power_where_hoeffding_bentkus_has_none():
    rng = np.random.default_rng(1)
    x = (rng.choice([-1.0, 0.0, 1.0], size=600, p=[0.005, 0.99, 0.005]) + 1) / 2     # true net loss 0
    assert betting_pvalue(x, (1 + 0.01) / 2, 0.1) <= 0.1
    assert hb_pvalue(float(x.mean()), 600, (1 + 0.01) / 2) > 0.1


def test_policies_on_a_toy_stream():
    bank = _bank([[True, False], [False, True]], [[0.99, 0.95], [0.99, 0.95]])
    stream = ["q0_0", "q0_1", "q0_0", "q1_0", "q1_1"]
    P = prepare(stream, bank)
    S = simulate(P, bank, Policy("rag", kind="none"))
    assert (S["kind"] == MISS).all()
    S = simulate(P, bank, Policy("exact", kind="exact"))
    assert S["kind"].tolist() == [MISS, MISS, EXACT, MISS, MISS]
    S = simulate(P, bank, Policy("v", kind="verigov", lam=0.8))
    assert S["kind"].tolist() == [MISS, SEM, EXACT, MISS, SEM]
    O = outcome(P, bank, S)
    # q0_1 is served q0_0's (correct) answer although its own answer is wrong: a repair (net -1);
    # q1_1 is served q1_0's (wrong) answer although its own is right: an induced error (net +1).
    assert O["net"].tolist() == [0.0, -1.0, 0.0, 0.0, 1.0]
    m = metrics(P, bank, Policy("v", kind="verigov", lam=0.8), S)
    assert abs(m["delta_acc_macro"] + m["macro_net"]) < 1e-12


def test_calibration_is_conservative_when_reuse_hurts():
    """Paired clusters whose phrasings are near each other but have different gold answers: every semantic reuse
    is an induced error, so a strict target must keep exact matching only."""
    rng = np.random.default_rng(8)
    dim, qs, emb = 32, [], {}
    for p in range(60):
        base = rng.normal(size=dim)
        base /= np.linalg.norm(base)
        for j in range(2):
            c = 2 * p + j
            v = base + 0.08 * rng.normal(size=dim)
            emb[f"q{c}"] = (v / np.linalg.norm(v)).astype(np.float32)
            qs.append({"qid": f"q{c}", "cluster": f"c{c}", "text": f"q{c}", "gold": [f"g{c}"], "unans": False,
                       "answer": f"g{c}", "correct": True})
    bank = Bank(qs, emb)
    preps = [prepare(make_stream(list(bank.q.values()), "para", s), bank) for s in range(3)]
    got = calibrate(preps, bank, [0.01, 0.70], risk="net", bound="bet", n_grid=15)
    assert got[0.01]["lam"] == INF and got[0.01]["reuse_cal"] == 0.0
    assert np.isfinite(got[0.70]["lam"]) and got[0.70]["reuse_cal"] > got[0.01]["reuse_cal"]
    strict = calibrate(preps, bank, [0.70], risk="net+ind", bound="bet", eps_ind=0.001, n_grid=15)
    assert strict[0.70]["lam"] == INF


def test_sparse_prepare_and_fill_turns():
    """dense=False gives the same nearest neighbours; turns before `start` only fill the cache in calibration."""
    rng = np.random.default_rng(3)
    qs, emb = [], {}
    for c in range(30):
        base = rng.normal(size=16)
        for j in range(2):
            v = base + 0.3 * rng.normal(size=16)
            emb[f"q{c}_{j}"] = (v / np.linalg.norm(v)).astype(np.float32)
            qs.append({"qid": f"q{c}_{j}", "cluster": f"c{c}", "text": "", "gold": ["g"], "unans": False,
                       "answer": "g", "correct": True})
    bank = Bank(qs, emb)
    stream = make_stream(list(bank.q.values()), "para", 1)
    a, b = prepare(stream, bank), prepare(stream, bank, dense=False, block=7)
    assert (a.nn == b.nn).all() and np.allclose(a.cs[1:], b.cs[1:], atol=1e-6)
    from verigov.calibration import cluster_losses
    b.start = 20
    u = cluster_losses([b], bank, Policy("v", kind="verigov", lam=0.0))
    assert u["n"] == len({bank.q[k]["cluster"] for k in stream[20:]})
