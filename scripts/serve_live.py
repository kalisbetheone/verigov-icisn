"""Live sequential serving of Track C on one GPU (Table 4). Writes one JSON line per turn.

Each system serves the stream turn by turn (batch 1) after 20 warm-up RAG turns on dev questions; every turn is
timed end to end with CUDA synchronisation.

  rag       plain RAG
  exact     exact-match hash; misses run plain RAG
  cos09     exact match + reuse the nearest stored answer if cosine >= 0.9; misses reuse the query embedding
  verigov   exact match + intent cache with the calibrated threshold --lam; misses reuse the query embedding

Thresholds used in the paper (split 0): zipf3k 0.8917, para 0.8769 (`python scripts/replay.py` reproduces the
para value as split 0 of Track C para; the Zipf-3k value was calibrated on Zipf streams of the same length over the
split-0 calibration clusters).

On an NVIDIA L4 (22 GiB) the paper used: --gpu-mem 0.83 --enforce-eager --small-gpu.

    python scripts/serve_live.py --stream para --system verigov --lam 0.8769 --out results/live
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verigov.answers import is_correct  # noqa: E402
from verigov.cache import EXACT, MISS, SEM  # noqa: E402
from verigov.data import load_embeddings, load_track, read_jsonl  # noqa: E402
from verigov.streams import cluster_subset, make_stream, n_clusters, zipf_stream  # noqa: E402

SEED = 0
KIND_NAME = {MISS: "miss", EXACT: "exact", SEM: "sem"}


def build_streams(data: Path) -> tuple[dict[str, list[str]], list[str], dict[str, dict]]:
    """The two Track C streams of split 0 and 20 warm-up questions from the dev clusters."""
    bank, splits = load_track(data, "C", load_embeddings(data, "bge-m3"))
    split = splits[0]
    pool_dev, pool_cal = bank.pool(split, ("dev",)), bank.pool(split, ("dev", "calib"))
    pool_test = bank.pool(split, ("test",))
    streams = {"zipf3k": zipf_stream(pool_test, 3000, 1.1, SEED + 3),
               "para": make_stream(cluster_subset(pool_test, n_clusters(pool_cal), SEED + 500), "para", SEED + 500)}
    warmup = [q["qid"] for q in sorted(pool_dev, key=lambda x: x["qid"])[:20]]
    return streams, warmup, bank.q


def serve(stream: list[str], qmap: dict, engine, system: str, lam: float, warmup: list[str]) -> list[dict]:
    for w in warmup:                                      # warm-up: full RAG, results discarded
        v, _ = engine.embed(qmap[w]["text"])
        ch, _ = engine.retrieve(qmap[w]["text"], qvec=v)
        engine.generate(qmap[w]["text"], ch)
    exact_map: dict[str, tuple[str, str]] = {}            # question text -> (answer, source qid)
    vecs: list[np.ndarray] = []
    meta: list[tuple[str, str]] = []                      # cos09: stored answer; verigov: answer of the intent
    mat = None
    rows = []
    for turn, qid in enumerate(stream):
        q = qmap[qid]
        txt = q["text"]
        t_emb = t_search = t_ret = t_gen = 0.0
        kind, ans, src, max_cos = MISS, "", qid, None
        engine.sync()
        t0 = time.perf_counter()
        if system == "rag":
            chunks, t_ret = engine.retrieve(txt)
            ans, t_gen = engine.generate(txt, chunks)
        elif txt in exact_map:
            kind, (ans, src) = EXACT, exact_map[txt]
        elif system == "exact":
            chunks, t_ret = engine.retrieve(txt)
            ans, t_gen = engine.generate(txt, chunks)
            exact_map[txt] = (ans, qid)
        else:
            qv, t_emb = engine.embed(txt)
            thr = 0.9 if system == "cos09" else lam
            j = -1
            if vecs:
                ts = time.perf_counter()
                if mat is None or len(mat) != len(vecs):
                    mat = np.stack(vecs).astype(np.float32)
                sims = mat @ qv
                j = int(np.argmax(sims))
                max_cos = float(sims[j])
                t_search = time.perf_counter() - ts
                if max_cos < thr:
                    j = -1
            if j >= 0:
                kind, (ans, src) = SEM, meta[j]
                exact_map[txt] = (ans, src)
                if system == "verigov":                   # the new phrasing becomes an alias of the intent
                    vecs.append(qv)
                    meta.append((ans, src))
            else:
                chunks, t_ret = engine.retrieve(txt, qvec=qv)
                ans, t_gen = engine.generate(txt, chunks)
                exact_map[txt] = (ans, qid)
                vecs.append(qv)
                meta.append((ans, qid))
        engine.sync()
        rows.append({"turn": turn, "qid": qid, "cluster": q["cluster"], "kind": int(kind),
                     "kind_name": KIND_NAME[kind], "src_qid": src, "max_cos": max_cos, "answer": ans,
                     "correct": bool(is_correct(ans, q["gold"], q.get("unans", False))),
                     "t_total": time.perf_counter() - t0, "t_emb": t_emb, "t_search": t_search,
                     "t_ret": t_ret, "t_gen": t_gen})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/live")
    ap.add_argument("--stream", required=True, choices=["zipf3k", "para"])
    ap.add_argument("--system", required=True, choices=["rag", "exact", "cos09", "verigov"])
    ap.add_argument("--lam", type=float, default=None, help="calibrated threshold (verigov only)")
    ap.add_argument("--gpu-mem", type=float, default=0.72)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--small-gpu", action="store_true")
    ap.add_argument("--max-turns", type=int, default=None, help="smoke test on the first turns only")
    args = ap.parse_args()
    if args.system == "verigov" and args.lam is None:
        ap.error("--lam is required for --system verigov")
    from verigov.rag import RAGEngine

    data = Path(args.data)
    streams, warmup, qmap = build_streams(data)
    stream = streams[args.stream][: args.max_turns]
    corpus = [c["text"] for c in read_jsonl(data / "trackC_corpus.jsonl")]
    engine = RAGEngine(corpus, gpu_mem=args.gpu_mem, enforce_eager=args.enforce_eager, seed=SEED,
                       small_gpu=args.small_gpu)
    rows = serve(stream, qmap, engine, args.system, float(args.lam or 0.0), warmup)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"turns_{args.stream}_{args.system}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} turns, mean {1000 * np.mean([r['t_total'] for r in rows]):.1f} ms")


if __name__ == "__main__":
    main()
