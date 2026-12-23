"""Robustness analyses of Sect. 5.2-5.4 and Table 3 of the paper (CPU replay, no model calls).

    python scripts/robustness.py splits    # 50 extra random cluster splits: violation rate per setting
    python scripts/robustness.py grid      # fixed threshold grid 0.99, 0.98, ..., 0.50 instead of quantiles
    python scripts/robustness.py sweep     # fixed thresholds 0.80-0.98 for the four embedders
    python scripts/robustness.py cache     # cache enlarged with distractor questions, threshold held fixed
    python scripts/robustness.py cacheaware  # threshold calibrated with the cache filled to the deployment size
    python scripts/robustness.py pararate  # Track C latency at lower paraphrase rates
    python scripts/robustness.py vcache    # vCache (reimplementation) at several error targets

Each writes results/robustness/<name>.json and prints a markdown table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verigov.cache import INF, Policy, prepare, simulate, vcache_prior  # noqa: E402
from verigov.calibration import calibrate  # noqa: E402
from verigov.data import EMBEDDERS, TRACKS, Bank, load_embeddings, load_latency, load_track  # noqa: E402
from verigov.evaluate import Latency, metrics  # noqa: E402
from verigov.streams import cluster_subset, make_stream, n_clusters  # noqa: E402

M, EPS_IND, DELTA = 0.01, 0.05, 0.1
KW = {"zipf": {"turns_per_cluster": 3.333, "zipf_s": 1.1}, "para": {}}
STREAMS = ("zipf", "para")


def calibrated_lam(bank, pool_cal, kind, seed0, grid=None) -> float:
    cal = [prepare(make_stream(pool_cal, kind, seed0 + k, **KW[kind]), bank) for k in range(5)]
    return calibrate(cal, bank, [M], "net+ind", "bet", DELTA, EPS_IND, grid=grid)[M]["lam"]


def test_preps(bank, pool_test, n_cal, kind, seed0, n=20, dense=True):
    return [prepare(make_stream(cluster_subset(pool_test, n_cal, seed0 + k), kind, seed0 + k, **KW[kind]), bank,
                    dense=dense) for k in range(n)]


def split_summary(ms: list[dict]) -> dict:
    mean = {k: float(np.mean([m[k] for m in ms])) for k in ("reuse", "delta_acc", "macro_net", "macro_induced",
                                                              "cross_intent", "cross_intent_both_wrong")}
    mean["violates"] = bool(mean["macro_net"] > M or mean["macro_induced"] > EPS_IND)
    mean["stream_viol"] = float(np.mean([m["macro_net"] > M or m["macro_induced"] > EPS_IND for m in ms]))
    mean["query_loss_above_m"] = float(np.mean([-m["delta_acc"] > M for m in ms]))
    return mean


def random_split(bank: Bank, seed: int) -> dict:
    cl = sorted(bank.cid)
    random.Random(seed).shuffle(cl)
    a, b = int(0.2 * len(cl)), int(0.4 * len(cl))
    return {c: ("dev" if i < a else "calib" if i < b else "test") for i, c in enumerate(cl)}


def run_splits(data: Path, n_splits: int, grid=None, use_released: bool = False) -> dict:
    """VeriGov on many cluster splits: per setting, the share of splits whose mean over 20 test streams exceeds
    m or eps_ind, plus per-stream and per-query exceedance and cross-intent reuse."""
    emb = load_embeddings(data)
    out: dict = {}
    for tr in TRACKS:
        bank, released = load_track(data, tr, emb)
        splits = released if use_released else [random_split(bank, 1000 + i) for i in range(n_splits)]
        for kind in STREAMS:
            t0 = time.time()
            rows = []
            for r, sp in enumerate(splits):
                pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
                seed = 100000 * (r + 1) if not use_released else 1000 * r
                lam = calibrated_lam(bank, pool_cal, kind, seed, grid)
                pol = Policy("VeriGov", kind="verigov", lam=lam)
                ms = [metrics(P, bank, pol, simulate(P, bank, pol))
                      for P in test_preps(bank, pool_test, n_clusters(pool_cal), kind, seed + 500)]
                rows.append({"split": r, "lam": None if not np.isfinite(lam) else lam, **split_summary(ms)})
            out[f"{tr} {kind}"] = {"splits": rows,
                                   "split_viol": float(np.mean([x["violates"] for x in rows])),
                                   "stream_viol": float(np.mean([x["stream_viol"] for x in rows])),
                                   "query_loss_above_m": float(np.mean([x["query_loss_above_m"] for x in rows])),
                                   **{k: float(np.mean([x[k] for x in rows])) for k in
                                      ("reuse", "delta_acc", "macro_net", "cross_intent", "cross_intent_both_wrong")}}
            print(f"  {tr} {kind}: {len(splits)} splits, {time.time() - t0:.0f}s", flush=True)
    return out


def run_sweep(data: Path, thresholds: list[float]) -> dict:
    """Fixed thresholds (with exact match) on the 5 released splits x 20 test streams, for every embedder."""
    out: dict = {}
    for name in EMBEDDERS:
        emb = load_embeddings(data, name)
        for tr in TRACKS:
            bank, splits = load_track(data, tr, emb)
            for kind in STREAMS:
                acc = {t: [] for t in thresholds}
                for r, sp in enumerate(splits):
                    pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
                    for P in test_preps(bank, pool_test, n_clusters(pool_cal), kind, 1000 * r + 500):
                        for t in thresholds:
                            pol = Policy(f"cos>={t}", kind="threshold", lam=t)
                            acc[t].append(metrics(P, bank, pol, simulate(P, bank, pol)))
                out[f"{name} {tr} {kind}"] = {
                    f"{t:.2f}": {"reuse": float(np.mean([m["reuse"] for m in acc[t]])),
                                 "macro_net": float(np.mean([m["macro_net"] for m in acc[t]])),
                                 "macro_induced": float(np.mean([m["macro_induced"] for m in acc[t]]))}
                    for t in thresholds}
            print(f"  {name} {tr}", flush=True)
    return out


def run_cache(data: Path, factors: list[int], n_streams: int = 2) -> dict:
    """Hold VeriGov's calibrated threshold fixed and prepend distractor questions (every phrasing of clusters not in
    the test stream, same track first, then the other tracks) so that the cache holds `factor` times as many
    clusters as the calibrated stream. Losses are measured on the test turns only."""
    emb = load_embeddings(data)
    tracks = {tr: load_track(data, tr, emb) for tr in TRACKS}
    allq = [q for tr in TRACKS for q in tracks[tr][0].q.values()]
    big = Bank(allq, emb)
    out: dict = {}
    for tr in TRACKS:
        bank, splits = tracks[tr]
        others = [q for t2 in TRACKS if t2 != tr for q in tracks[t2][0].q.values()]
        for kind in STREAMS:
            res = {f: [] for f in factors}
            t0 = time.time()
            for r, sp in enumerate(splits):
                pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
                n_cal = n_clusters(pool_cal)
                lam = calibrated_lam(bank, pool_cal, kind, 1000 * r)
                pol = Policy("VeriGov", kind="verigov", lam=lam)
                for k in range(n_streams):
                    s = 1000 * r + 500 + k
                    sub = cluster_subset(pool_test, n_cal, s)
                    stream = make_stream(sub, kind, s, **KW[kind])
                    used = {q["cluster"] for q in sub}
                    rng = random.Random(s)
                    same = sorted({q["cluster"] for q in bank.q.values()} - used)
                    other = sorted({q["cluster"] for q in others})
                    rng.shuffle(same)
                    rng.shuffle(other)
                    order = same + other
                    by_c: dict = {}
                    for q in allq:
                        by_c.setdefault(q["cluster"], []).append(q["qid"])
                    for f in factors:
                        extra = order[: (f - 1) * n_cal]
                        if len(extra) < (f - 1) * n_cal:
                            continue
                        dis = [qid for c in extra for qid in sorted(by_c[c])]
                        rng2 = random.Random(s + f)
                        rng2.shuffle(dis)
                        P = prepare(dis + stream, big, dense=False)
                        S = simulate(P, big, pol)
                        T0 = len(dis)
                        cut = {k2: (v[T0:] if isinstance(v, np.ndarray) else v) for k2, v in S.items()}
                        Pt = type(P)(uniq=P.uniq, u=P.u[T0:], C=None, nn=P.nn, cs=P.cs, cl=P.cl[T0:],
                                     own=P.own[T0:])
                        res[f].append(metrics(Pt, big, pol, cut))
            out[f"{tr} {kind}"] = {str(f): {k2: float(np.mean([m[k2] for m in ms])) for k2 in
                                            ("reuse", "delta_acc", "macro_net", "macro_induced", "cross_intent")}
                                   | {"stream_viol": float(np.mean([m["macro_net"] > M or m["macro_induced"] > EPS_IND
                                                                    for m in ms])), "n": len(ms)}
                                   for f, ms in res.items() if ms}
            print(f"  {tr} {kind}: {time.time() - t0:.0f}s", flush=True)
    return out


def _distractor_order(bank_clusters: set, used: set, others: list[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    same = sorted(bank_clusters - used)
    rng.shuffle(same)
    other = sorted(set(others))
    rng.shuffle(other)
    return same + other


def run_cache_aware(data: Path, factors: list[int], n_streams: int = 2) -> dict:
    """Size-matched calibration: each calibration stream is preceded by distractor phrasings (clusters outside the
    calibration set, same track first) so that the cache holds `factor` times the calibrated number of clusters;
    losses are counted on the calibration clusters only. Test streams are filled the same way (Sect. 5.3)."""
    emb = load_embeddings(data)
    tracks = {tr: load_track(data, tr, emb) for tr in TRACKS}
    allq = [q for tr in TRACKS for q in tracks[tr][0].q.values()]
    big = Bank(allq, emb)
    by_c: dict = {}
    for q in allq:
        by_c.setdefault(q["cluster"], []).append(q["qid"])
    out: dict = {}
    for tr in TRACKS:
        bank, splits = tracks[tr]
        own_cl = {q["cluster"] for q in bank.q.values()}
        others = [q["cluster"] for t2 in TRACKS if t2 != tr for q in tracks[t2][0].q.values()]
        for kind in STREAMS:
            res: dict = {f: [] for f in factors}
            lams: dict = {f: [] for f in factors}
            t0 = time.time()
            for r, sp in enumerate(splits):
                pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
                n_cal = n_clusters(pool_cal)
                cal_cl = {q["cluster"] for q in pool_cal}
                for f in factors:
                    cal = []
                    for k in range(5):
                        s = 1000 * r + k
                        extra = _distractor_order(own_cl, cal_cl, others, s + 77)[: (f - 1) * n_cal]
                        dis = [qid for c in extra for qid in sorted(by_c[c])]
                        random.Random(s + f).shuffle(dis)
                        P = prepare(dis + make_stream(pool_cal, kind, s, **KW[kind]), big, dense=False)
                        P.start = len(dis)
                        cal.append(P)
                    lam = calibrate(cal, big, [M], "net+ind", "bet", DELTA, EPS_IND)[M]["lam"]
                    lams[f].append(None if not np.isfinite(lam) else lam)
                    pol = Policy("VeriGov", kind="verigov", lam=lam)
                    for k in range(n_streams):
                        s = 1000 * r + 500 + k
                        sub = cluster_subset(pool_test, n_cal, s)
                        stream = make_stream(sub, kind, s, **KW[kind])
                        extra = _distractor_order(own_cl, {q["cluster"] for q in sub}, others, s)[: (f - 1) * n_cal]
                        dis = [qid for c in extra for qid in sorted(by_c[c])]
                        random.Random(s + f).shuffle(dis)
                        P = prepare(dis + stream, big, dense=False)
                        S = simulate(P, big, pol)
                        T0 = len(dis)
                        cut = {k2: v[T0:] for k2, v in S.items()}
                        Pt = type(P)(uniq=P.uniq, u=P.u[T0:], C=None, nn=P.nn, cs=P.cs, cl=P.cl[T0:], own=P.own[T0:])
                        res[f].append(metrics(Pt, big, pol, cut))
            out[f"{tr} {kind}"] = {str(f): {k2: float(np.mean([m[k2] for m in ms])) for k2 in
                                            ("reuse", "delta_acc", "macro_net", "macro_induced", "cross_intent")}
                                   | {"stream_viol": float(np.mean([m["macro_net"] > M or m["macro_induced"] > EPS_IND
                                                                    for m in ms])), "lams": lams[f], "n": len(ms)}
                                   for f, ms in res.items()}
            print(f"  {tr} {kind}: {time.time() - t0:.0f}s", flush=True)
    return out


def run_pararate(data: Path, rates: list[float]) -> dict:
    """Track C streams in which each test cluster contributes its first phrasing and each further phrasing with
    probability q (q = 1 is the `para` stream). Replay latency uses the A100 step times."""
    emb = load_embeddings(data)
    bank, splits = load_track(data, "C", emb)
    keys = list(emb)[:3000]
    E = np.stack([emb[k] for k in keys]).astype(np.float32)
    t0 = time.perf_counter()
    for i in range(200):
        int(np.argmax(E @ E[i]))
    lat = Latency(load_latency(data), (time.perf_counter() - t0) / 200, 0.0)
    out: dict = {}
    for q in rates:
        rows = {"Plain RAG": [], "Exact + cos>=0.9": [], "VeriGov": []}
        for r, sp in enumerate(splits):
            pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
            lam = calibrated_lam(bank, pool_cal, "para", 1000 * r)
            for k in range(20):
                s = 1000 * r + 500 + k
                sub = cluster_subset(pool_test, n_clusters(pool_cal), s)
                rng = random.Random(s * 7 + int(100 * q))
                by_c: dict = {}
                for x in sorted(sub, key=lambda z: z["qid"]):
                    by_c.setdefault(x["cluster"], []).append(x["qid"])
                keep = [ids[0] for ids in by_c.values()] + [i for ids in by_c.values() for i in ids[1:]
                                                            if rng.random() < q]
                rng.shuffle(keep)
                P = prepare(keep, bank)
                for name, pol in (("Plain RAG", Policy("rag", kind="none")),
                                  ("Exact + cos>=0.9", Policy("t", kind="threshold", lam=0.9)),
                                  ("VeriGov", Policy("v", kind="verigov", lam=lam))):
                    rows[name].append(metrics(P, bank, pol, simulate(P, bank, pol), lat))
        rag = float(np.mean([m["lat_mean"] for m in rows["Plain RAG"]]))
        out[f"{q:.2f}"] = {"ceiling": float(np.mean([m["ceiling"] for m in rows["VeriGov"]]))} | {
            name: {"reuse": float(np.mean([m["reuse"] for m in ms])),
                   "lat_mean_ms": 1000 * float(np.mean([m["lat_mean"] for m in ms])),
                   "lat_rel": float(np.mean([m["lat_mean"] for m in ms])) / rag - 1.0,
                   "delta_acc_macro": float(np.mean([m["delta_acc_macro"] for m in ms]))}
            for name, ms in rows.items()}
        print(f"  q = {q}", flush=True)
    return out


def run_vcache(data: Path, deltas: list[float]) -> dict:
    """Reimplemented vCache (with and without the exact-match layer) at several error targets delta, on the
    5 released splits x 5 test streams."""
    emb = load_embeddings(data)
    out: dict = {}
    for tr in TRACKS:
        bank, splits = load_track(data, tr, emb)
        for kind in STREAMS:
            acc: dict = {}
            for r, sp in enumerate(splits):
                pool_cal, pool_test = bank.pool(sp, ("dev", "calib")), bank.pool(sp, ("test",))
                n_cal = n_clusters(pool_cal)
                cal = [prepare(make_stream(pool_cal, kind, 1000 * r + k, **KW[kind]), bank) for k in range(5)]
                prior = vcache_prior(cal, bank)
                for P in test_preps(bank, pool_test, n_cal, kind, 1000 * r + 500, n=5):
                    for d in deltas:
                        for ex in (False, True):
                            pol = Policy("vc", kind="vcache", delta=d, exact=ex)
                            acc.setdefault((d, ex), []).append(metrics(P, bank, pol, simulate(P, bank, pol, prior)))
            out[f"{tr} {kind}"] = {f"{d}{' +exact' if ex else ''}": {
                k2: float(np.mean([m[k2] for m in ms])) for k2 in ("reuse", "delta_acc", "macro_net")}
                for (d, ex), ms in acc.items()}
            print(f"  {tr} {kind}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", choices=["splits", "grid", "sweep", "cache", "cacheaware", "pararate", "vcache"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--n-splits", type=int, default=50)
    args = ap.parse_args()
    data = Path(args.data)
    t0 = time.time()
    if args.analysis == "splits":
        res = run_splits(data, args.n_splits)
    elif args.analysis == "grid":
        res = run_splits(data, 5, grid=[INF] + [round(0.99 - 0.01 * i, 2) for i in range(50)], use_released=True)
    elif args.analysis == "sweep":
        res = run_sweep(data, [round(0.80 + 0.02 * i, 2) for i in range(10)])
    elif args.analysis == "cache":
        res = run_cache(data, [1, 2, 4, 6])
    elif args.analysis == "cacheaware":
        res = run_cache_aware(data, [2, 4])
    elif args.analysis == "pararate":
        res = run_pararate(data, [0.0, 0.25, 0.5, 1.0])
    else:
        res = run_vcache(data, [0.01, 0.05, 0.1, 0.2])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.analysis}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:4000])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
