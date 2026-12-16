"""Loading the released data bundle (see README, section "Data")."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from verigov.answers import is_correct

TRACKS = ("C", "A", "P")
EMBEDDERS = ("bge-m3", "all-MiniLM-L6-v2", "bge-small-en-v1.5", "e5-base-v2")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Bank:
    """Everything known about one track, keyed by question id: text, cluster, gold answers, the fresh greedy RAG
    answer and whether it is correct, and the query embedding."""

    def __init__(self, questions: list[dict], emb: dict[str, np.ndarray]):
        self.q = {q["qid"]: q for q in questions if q["qid"] in emb}
        self.ans = {k: q["answer"] for k, q in self.q.items()}
        self.own = {k: bool(q["correct"]) for k, q in self.q.items()}
        self.emb = emb
        self.cid = {c: i for i, c in enumerate(sorted({q["cluster"] for q in self.q.values()}))}
        self._ok: dict = {}

    def ok(self, src: str, tgt: str) -> bool:
        """Is the answer generated for question `src` correct for question `tgt`?"""
        if src == tgt:
            return self.own[tgt]
        t = self.q[tgt]
        key = (src, t["cluster"])
        v = self._ok.get(key)
        if v is None:
            v = self._ok[key] = bool(is_correct(self.ans[src], t["gold"], t.get("unans", False)))
        return v

    def pool(self, split: dict, parts: tuple) -> list[dict]:
        """Questions whose cluster belongs to the given parts ('dev', 'calib', 'test') of a split."""
        return [q for q in self.q.values() if split.get(q["cluster"]) in parts]


def load_embeddings(data: Path, name: str = "bge-m3") -> dict[str, np.ndarray]:
    z = np.load(Path(data) / "embeddings" / f"{name}.npz", allow_pickle=True)
    return {str(k): v.astype(np.float32) for k, v in zip(z["ids"], z["vecs"], strict=True)}


def load_track(data: Path, track: str, emb: dict[str, np.ndarray]) -> tuple[Bank, list[dict]]:
    """(Bank, list of 5 splits). A split maps cluster id -> 'dev' | 'calib' | 'test'."""
    d = Path(data) / "tracks" / track
    splits = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    return Bank(read_jsonl(d / "questions.jsonl"), emb), splits


def load_latency(data: Path) -> dict[str, dict]:
    """Per-question step times (seconds) measured on an A100 for Track C: embed, retrieve (own embedding),
    retrieve (shared embedding) and generate."""
    p = Path(data) / "latency" / "trackC_a100_steps.jsonl"
    return {r["qid"]: r for r in read_jsonl(p)} if p.exists() else {}
