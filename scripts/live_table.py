"""Table 4 of the paper from per-turn live logs (data/live_l4 or the output of scripts/serve_live.py).

    python scripts/live_table.py --logs data/live_l4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verigov.cache import EXACT, MISS  # noqa: E402
from verigov.data import read_jsonl  # noqa: E402

SYSTEMS = (("rag", "Plain RAG"), ("exact", "Exact match"), ("cos09", "Exact + cos>=0.9"), ("verigov", "VeriGov"))
BOOT_SEED, N_BOOT = 77, 1000


def cluster_diff_ci(rows_a: list[dict], rows_b: list[dict], field: str) -> tuple[float, float, float]:
    """Mean paired difference (a - b) over turns with a 95% bootstrap interval resampling question clusters."""
    by_c: dict[str, list[int]] = {}
    for i, r in enumerate(rows_a):
        by_c.setdefault(r["cluster"], []).append(i)
    groups = [np.array(v, dtype=np.int64) for v in by_c.values()]
    diff = np.array([float(a[field]) - float(b[field]) for a, b in zip(rows_a, rows_b, strict=True)])
    rng = np.random.default_rng(BOOT_SEED)
    boots = [float(diff[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean())
             for _ in range(N_BOOT)]
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def miss_overhead_ms(rows: list[dict], rows_rag: list[dict]) -> float | None:
    """Median over missed turns of (latency - plain-RAG latency of the same question), in ms."""
    rag: dict[str, list[float]] = {}
    for r in rows_rag:
        rag.setdefault(r["qid"], []).append(float(r["t_total"]))
    med = {q: float(np.median(v)) for q, v in rag.items()}
    d = [1000 * (float(r["t_total"]) - med[r["qid"]]) for r in rows if int(r["kind"]) == MISS and r["qid"] in med]
    return float(np.median(d)) if d else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="data/live_l4")
    logs = Path(ap.parse_args().logs)
    print("| Stream | System | Reuse | dAcc (pts) [95% CI] | Mean ms (vs RAG) | p50 / p95 ms | Hit ms | Miss ms | "
          "exact / sem |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for stream in ("zipf3k", "para"):
        runs = {s: read_jsonl(logs / f"turns_{stream}_{s}.jsonl") for s, _ in SYSTEMS
                if (logs / f"turns_{stream}_{s}.jsonl").exists()}
        rag = runs.get("rag")
        for s, label in SYSTEMS:
            if s not in runs:
                continue
            rows = runs[s]
            t = np.array([float(r["t_total"]) for r in rows])
            kind = np.array([int(r["kind"]) for r in rows])
            mean = 1000 * t.mean()
            if s == "rag" or rag is None:
                acc, rel, miss = "--", f"{mean:.1f}", "--"
            else:
                d, lo, hi = cluster_diff_ci(rows, rag, "correct")
                acc = f"{100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
                rel = f"{mean:.1f} ({100 * (t.mean() / np.mean([float(r['t_total']) for r in rag]) - 1):+.1f}%)"
                mo = miss_overhead_ms(rows, rag)
                miss = f"{mo:+.1f}" if mo is not None else "--"
            hit_ms = f"{1000 * t[kind != MISS].mean():.1f}" if (kind != MISS).any() else "--"
            print(f"| {stream} | {label} | {100 * (kind != MISS).mean():.1f}% | {acc} | {rel} | "
                  f"{1000 * np.percentile(t, 50):.1f} / {1000 * np.percentile(t, 95):.1f} | {hit_ms} | {miss} | "
                  f"{100 * (kind == EXACT).mean():.1f} / "
                  f"{100 * ((kind != MISS) & (kind != EXACT)).mean():.1f} |")


if __name__ == "__main__":
    main()
