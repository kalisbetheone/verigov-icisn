"""Reproduce Table 1 (bge-m3) and Table 2 (other embedders) of the paper by offline replay. CPU only.

For each track, stream type and split: calibrate on 5 streams built from the dev + calibration clusters, then
evaluate on 20 test streams drawn from an equally sized subset of the test clusters.

    python scripts/replay.py                                   # Table 1, all tracks (about 3 min)
    python scripts/replay.py --embedder e5-base-v2             # one column group of Table 2
    python scripts/replay.py --tracks C --streams para --splits 0 --official-vcache
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verigov.cache import INF, Policy, prepare, simulate, vcache_prior  # noqa: E402
from verigov.calibration import calibrate  # noqa: E402
from verigov.data import EMBEDDERS, TRACKS, load_embeddings, load_latency, load_track  # noqa: E402
from verigov.evaluate import Latency, aggregate, metrics  # noqa: E402
from verigov.streams import cluster_subset, make_stream, n_clusters  # noqa: E402

SEED = 0
N_CAL, N_TEST = 5, 20
DELTA = 0.1
BASELINES = [Policy("Plain RAG", kind="none"), Policy("Exact match", kind="exact"),
             Policy("Exact + cos>=0.9", kind="threshold", lam=0.9),
             Policy("Exact + cos>=0.95", kind="threshold", lam=0.95),
             Policy("Exact + vCache (reimpl.)", kind="vcache", delta=0.05, exact=True)]
# name -> (risk, bound, target, eps_ind)
CALIBRATED = {"VeriGov": ("net+ind", "bet", 0.01, 0.05),
              "Ablation: net loss only": ("net", "bet", 0.01, None),
              "Baseline: induced error only (HB)": ("ind", "hb", 0.05, None)}
STREAM_KW = {"zipf": {"turns_per_cluster": 3.333, "zipf_s": 1.1}, "para": {}}


def measure_search_times(emb: dict) -> tuple[float, float]:
    """(nearest-neighbour search over ~3,000 entries, hash lookup) on this machine, seconds."""
    keys = list(emb)[:3000]
    E = np.stack([emb[k] for k in keys]).astype(np.float32)
    t0 = time.perf_counter()
    for i in range(200):
        int(np.argmax(E @ E[i]))
    t_search = (time.perf_counter() - t0) / 200
    d = {k: i for i, k in enumerate(keys)}
    t0 = time.perf_counter()
    for k in keys:
        d.get(k)
    return t_search, (time.perf_counter() - t0) / len(keys)


def violates(m: dict, risk: str, target: float, eps_ind: float | None) -> bool:
    if risk == "ind":
        return m["macro_induced"] > target
    return m["macro_net"] > target or (eps_ind is not None and m["macro_induced"] > eps_ind)


def run_setting(bank, splits, kind, split_ids, lat, V=None, n_official=5) -> dict:
    base_runs: dict = {}
    cal_runs: dict = {}
    calib_log: dict = {}
    for r in split_ids:
        t0 = time.time()
        pool_cal = bank.pool(splits[r], ("dev", "calib"))
        pool_test = bank.pool(splits[r], ("test",))
        n_cal = n_clusters(pool_cal)
        cal = [prepare(make_stream(pool_cal, kind, SEED + 1000 * r + k, **STREAM_KW[kind]), bank) for k in range(N_CAL)]
        test = [prepare(make_stream(cluster_subset(pool_test, n_cal, SEED + 1000 * r + 500 + k), kind,
                                    SEED + 1000 * r + 500 + k, **STREAM_KW[kind]), bank) for k in range(N_TEST)]
        prior = vcache_prior(cal, bank)
        for pol in BASELINES:
            base_runs.setdefault(pol.name, []).append(
                [metrics(P, bank, pol, simulate(P, bank, pol, prior), lat) for P in test])
        if V is not None:
            from verigov.vcache_official import official_decisions
            pol = Policy("vCache (official)", kind="vcache", exact=False)
            base_runs.setdefault(pol.name, []).append(
                [metrics(P, bank, pol, official_decisions(V, P, bank, 0.05), lat) for P in test[:n_official]])
        for name, (risk, bound, target, eps_ind) in CALIBRATED.items():
            c = calibrate(cal, bank, [target], risk, bound, DELTA, eps_ind)[target]
            pol = replace(Policy(name, kind="verigov"), lam=c["lam"])
            ms = [metrics(P, bank, pol, simulate(P, bank, pol), lat) for P in test]
            cal_runs.setdefault(name, []).append(ms)
            calib_log.setdefault(name, []).append({"split": r, **c})
        print(f"  split {r}: {n_cal} calibration clusters, {time.time() - t0:.0f}s", flush=True)
    out = {"baselines": {k: aggregate(v) for k, v in base_runs.items()}, "calibrated": {}}
    for name, per_split in cal_runs.items():
        risk, bound, target, eps_ind = CALIBRATED[name]
        a = aggregate(per_split)
        lams = [c["lam"] for c in calib_log[name]]
        a.update(risk=risk, bound=bound, target=target, eps_ind=eps_ind,
                 lam_mean=float(np.mean([x if np.isfinite(x) else 1.0 for x in lams])), lams=lams,
                 viol_split=float(np.mean([violates({k: float(np.mean([m[k] for m in ms])) for k in
                                                     ("macro_net", "macro_induced")}, risk, target, eps_ind)
                                           for ms in per_split])),
                 viol_stream=float(np.mean([violates(m, risk, target, eps_ind) for ms in per_split for m in ms])),
                 viol_by_split=[bool(violates({k: float(np.mean([m[k] for m in ms])) for k in
                                               ("macro_net", "macro_induced")}, risk, target, eps_ind))
                                for ms in per_split],
                 query_loss_above_target=float(np.mean([-m["delta_acc"] > target for ms in per_split for m in ms])),
                 calib=calib_log[name])
        out["calibrated"][name] = a
    return out


def fmt(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def report(res: dict) -> str:
    L = [f"# Replay results ({res['embedder']}, {len(res['splits'])} splits x {N_TEST} test streams)", "",
         "| Track / stream | System | lambda | Reuse % (exact + sem) | dAcc micro (+-SE) | dAcc macro | "
         "cross-intent % (both wrong) | split viol | stream viol |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tr, ts in res["tracks"].items():
        for sn, s in ts.items():
            rows = [(k, v, None) for k, v in s["baselines"].items()] + [(k, v, v) for k, v in s["calibrated"].items()]
            for name, m, c in rows:
                se = f" +- {fmt(m['delta_acc_se'], 2)}" if m.get("delta_acc_se") is not None else ""
                lam = f"{c['lam_mean']:.3f}" if c else ""
                vs = (f"{fmt(c['viol_split'], 0)}%", f"{fmt(c['viol_stream'], 0)}%") if c else ("", "")
                L.append(f"| {tr} {sn} | {name} | {lam} | {fmt(m['reuse'])} ({fmt(m['reuse_exact'])} + "
                         f"{fmt(m['reuse_sem'])}) | {100 * m['delta_acc']:+.2f}{se} | "
                         f"{100 * m['delta_acc_macro']:+.2f} | {fmt(m['cross_intent'], 2)} "
                         f"({fmt(m['cross_intent_both_wrong'], 2)}) | {vs[0]} | {vs[1]} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--embedder", default="bge-m3", choices=EMBEDDERS)
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS), choices=TRACKS)
    ap.add_argument("--streams", nargs="+", default=["zipf", "para"], choices=["zipf", "para"])
    ap.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--official-vcache", action="store_true", help="also run official vCache (5 streams per split)")
    ap.add_argument("--vcache-dir", default=".cache/vCache")
    args = ap.parse_args()
    data = Path(args.data)
    emb = load_embeddings(data, args.embedder)
    lat_rows = load_latency(data) if args.embedder == "bge-m3" else {}
    V = None
    if args.official_vcache:
        from verigov.vcache_official import load_vcache
        V = load_vcache(Path(args.vcache_dir))
    res = {"embedder": args.embedder, "splits": args.splits, "tracks": {}}
    t_all = time.time()
    for tr in args.tracks:
        bank, splits = load_track(data, tr, emb)
        lat = None
        if tr == "C" and lat_rows:
            t_search, t_exact = measure_search_times(emb)
            lat = Latency(lat_rows, t_search, t_exact)
        res["tracks"][tr] = {}
        for sn in args.streams:
            print(f"Track {tr} / {sn}: {len(bank.q)} questions, {len(bank.cid)} clusters", flush=True)
            res["tracks"][tr][sn] = run_setting(bank, splits, sn, args.splits, lat, V)
    res["seconds"] = time.time() - t_all
    out = Path(args.out) / args.embedder
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.json").write_text(json.dumps(res, indent=1, default=lambda x: None if x == INF else x),
                                     encoding="utf-8")
    md = report(res)
    (out / "replay.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
