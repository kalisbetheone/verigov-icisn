"""Running the official vCache implementation (github.com/vcache-project/vCache) on our streams.

The vCache package is not pip-installed (its pinned dependencies conflict with recent environments). Instead the
repository is cloned at the commit used in the paper and imported with placeholder modules for dependencies that
`import vcache` loads but the benchmark path never uses (vllm, chromadb, faiss, langchain*, openai). The decision
path itself (VerifiedDecisionPolicy, HNSWLibVectorDB, benchmark inference/embedding engines, id_set comparison) is
vCache's own code; it needs hnswlib, statsmodels, scipy and scikit-learn. vCache has no exact-match layer.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

from verigov.answers import answers_agree
from verigov.cache import MISS, SEM, Prep
from verigov.data import Bank

REPO = "https://github.com/vcache-project/vCache"
COMMIT = "50694ee"
STUB_ROOTS = ("vllm", "chromadb", "faiss", "langchain", "langchain_core", "langchain_community", "langchain_openai",
              "langchain_anthropic", "langchain_huggingface", "langchain_google_genai", "openai")


class _Dummy:
    """Placeholder value: callable, has any attribute, can be subclassed."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Dummy()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Dummy()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Dummy,), {"__module__": self.__name__})


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, roots):
        self.roots = set(roots)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.roots:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        return None


def load_vcache(dst: Path):
    """Clone vCache at COMMIT into `dst` (if needed) and import it. Returns the `vcache` module."""
    dst = Path(dst)
    if not (dst / "vcache" / "__init__.py").exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", REPO, str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "checkout", COMMIT], check=True)
    stubs = [r for r in STUB_ROOTS if r not in sys.modules]
    if stubs:
        sys.meta_path.insert(0, _StubFinder(stubs))
    os.environ.setdefault("OPENAI_API_KEY", "unused")    # VCacheConfig builds an OpenAI client at import time
    if str(dst) not in sys.path:
        sys.path.insert(0, str(dst))
    import vcache as V
    return V


def drain(policy, timeout: float = 2.0) -> None:
    """Wait until vCache has applied the background update of the previous turn. vCache records observations and
    adds entries on background threads; without waiting, the next turn does not see them and vCache almost never
    reuses (its own benchmark sleeps 2 ms per turn for the same reason)."""
    ex, q = getattr(policy, "executor", None), getattr(policy, "callback_queue", None)
    t0, calm = time.perf_counter(), 0
    while time.perf_counter() - t0 < timeout:
        time.sleep(0)
        wq = getattr(ex, "_work_queue", None)
        busy = (wq is not None and not wq.empty()) or (q is not None and getattr(q, "unfinished_tasks", 0) > 0)
        calm = 0 if busy else calm + 1
        if calm >= 5 and time.perf_counter() - t0 >= 0.0005:
            return


def run_official(V, E: np.ndarray, labels: np.ndarray, delta: float) -> dict:
    """One pass of official vCache over (E[i], labels[i]). Returns hit flags and the label of the served entry."""
    cfg = V.VCacheConfig(inference_engine=V.BenchmarkInferenceEngine(),
                         embedding_engine=V.BenchmarkEmbeddingEngine(),
                         vector_db=V.HNSWLibVectorDB(similarity_metric_type=V.SimilarityMetricType.COSINE,
                                                     max_capacity=max(150000, len(E) + 1)),
                         embedding_metadata_storage=V.InMemoryEmbeddingMetadataStorage(),
                         similarity_evaluator=V.BenchmarkComparisonSimilarityEvaluator())
    policy = V.VerifiedDecisionPolicy(delta=float(delta))
    cache = V.VCache(cfg, policy)
    hit = np.zeros(len(E), dtype=bool)
    served = np.full(len(E), -1, dtype=np.int64)
    try:
        for i in range(len(E)):
            lab = int(labels[i])
            cfg.embedding_engine.set_next_embedding(E[i].astype(float).tolist())
            cfg.inference_engine.set_next_response(str(lab), cost=1.0)
            is_hit, resp, meta, _ = cache.infer_with_cache_info(prompt=str(i), id_set=lab)
            if not is_hit:
                drain(policy)
                continue
            hit[i] = True
            mid = getattr(meta, "id_set", None)
            try:
                served[i] = int(resp)
            except (TypeError, ValueError):
                served[i] = int(mid) if mid is not None else -1
    finally:
        for obj in (policy, cache):
            fn = getattr(obj, "shutdown", None)
            if callable(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass
    return {"hit": hit, "label": served}


def answer_classes(P: Prep, bank: Bank, k_near: int = 3) -> np.ndarray:
    """Answer-equivalence class of every phrasing (vCache's label for "the two answers match"): phrasings of the
    same cluster with agreeing answers, and each phrasing with its k nearest neighbours if the answers agree."""
    U = len(P.uniq)
    par = list(range(U))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    cl_u: dict = {}
    for t, u in enumerate(P.u.tolist()):
        cl_u.setdefault(u, int(P.cl[t]))
    by: dict = {}
    for u, c in cl_u.items():
        by.setdefault(c, []).append(u)
    pairs = [(a, b) for m in by.values() for i, a in enumerate(m) for b in m[i + 1:]]
    Cn = P.C.copy()
    np.fill_diagonal(Cn, -np.inf)
    near = np.argsort(-Cn, axis=1)[:, :k_near]
    pairs += [(u, int(v)) for u in range(U) for v in near[u]]
    for a, b in pairs:
        if answers_agree(bank.ans[P.uniq[a]], bank.ans[P.uniq[b]]):
            par[find(a)] = find(b)
    return np.array([find(u) for u in range(U)], dtype=np.int64)


def official_decisions(V, P: Prep, bank: Bank, delta: float) -> dict:
    """Replay official vCache on a prepared stream; returns the same decision dict as verigov.cache.simulate."""
    cls = answer_classes(P, bank)
    E = np.stack([bank.emb[k] for k in P.uniq]).astype(np.float32)[P.u]
    o = run_official(V, E, cls[P.u], float(delta))
    rep: dict = {}
    for u in P.u.tolist():                                # representative of a class: its earliest phrasing
        rep.setdefault(int(cls[u]), u)
    hit = o["hit"] & np.array([int(x) in rep for x in o["label"]])
    src = np.where(hit, [rep.get(int(x), 0) for x in o["label"]], P.u)
    return {"kind": np.where(hit, SEM, MISS).astype(np.int8), "src": src.astype(np.int64),
            "emb": np.ones(len(P.u), dtype=bool)}
