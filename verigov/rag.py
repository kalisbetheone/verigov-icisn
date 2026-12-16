"""The RAG pipeline used for live serving (Track C): bge-m3 dense + BM25 retrieval fused by reciprocal rank
fusion (k = 60), bge-reranker-v2-m3 reranking, top-3 passages, and greedy Qwen3.5-9B decoding through vLLM.
Requires a GPU and the packages in requirements-live.txt."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from verigov.answers import clean_answer

_TOK = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOK.findall((text or "").lower())


def rrf_merge(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    score: dict[int, float] = {}
    for lst in rank_lists:
        for r, idx in enumerate(lst):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + r + 1)
    return score


@dataclass
class Hit:
    idx: int
    rrf: float
    rerank: float | None = None


class HybridIndex:
    def __init__(self, texts: list[str], embedder, rrf_k: int = 60, batch: int = 64):
        from rank_bm25 import BM25Okapi

        self.texts = texts
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.emb = np.asarray(embedder.encode(texts, batch_size=batch, normalize_embeddings=True,
                                              show_progress_bar=False), dtype=np.float32)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 10, qvec: np.ndarray | None = None) -> list[Hit]:
        """`qvec`: an already computed normalised query embedding (shared with the cache lookup)."""
        if qvec is None:
            qvec = np.asarray(self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False),
                              dtype=np.float32)[0]
        dense = self.emb @ np.asarray(qvec, dtype=np.float32)
        bm = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        d_rank = list(np.argsort(-dense)[: max(k * 3, 30)])
        b_rank = list(np.argsort(-bm)[: max(k * 3, 30)])
        top = sorted(rrf_merge([d_rank, b_rank], self.rrf_k).items(), key=lambda kv: -kv[1])[:k]
        return [Hit(int(i), float(s)) for i, s in top]

    def rerank(self, cross_encoder, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = cross_encoder.predict([(query, self.texts[h.idx]) for h in hits], show_progress_bar=False)
        for h, s in zip(hits, scores, strict=True):
            h.rerank = float(s)
        return sorted(hits, key=lambda h: -(h.rerank if h.rerank is not None else -1e9))


def answer_messages(question: str, chunks: list[str]) -> list[dict]:
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(chunks))
    user = ("Answer the question using ONLY the context below. Reply with a short phrase "
            "(a name, number, date or a few words), no explanation. If the context does not "
            "contain the answer, reply exactly: unanswerable\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    return [{"role": "user", "content": user}]


class Generator:
    """Greedy short-answer generation with vLLM; thinking is disabled through the chat template (Qwen3.5)."""

    def __init__(self, model: str, max_model_len: int = 4096, gpu_mem: float = 0.72, seed: int = 0,
                 enforce_eager: bool = False, max_num_seqs: int = 8):
        from vllm import LLM

        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem, seed=seed,
                       trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0},
                       enforce_eager=enforce_eager, max_num_seqs=max_num_seqs)
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len

    def render(self, messages: list[dict]) -> str:
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def answer(self, messages: list[dict], max_tokens: int = 32) -> str:
        from vllm import SamplingParams

        prompt = self.render(messages)
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        limit = self.max_model_len - max_tokens - 16
        if len(ids) > limit:                              # keep the instruction head and the question tail
            prompt = self.tok.decode(ids[:256]) + " … " + self.tok.decode(ids[-(limit - 256):])
        out = self.llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
        return clean_answer(out[0].outputs[0].text)


class RAGEngine:
    """Embedding, retrieval and generation with CUDA-synchronised timing of every step."""

    def __init__(self, corpus: list[str], generator: str = "Qwen/Qwen3.5-9B", embedder: str = "BAAI/bge-m3",
                 reranker: str = "BAAI/bge-reranker-v2-m3", topk: int = 10, ctx_k: int = 3, max_tokens: int = 32,
                 gpu_mem: float = 0.72, enforce_eager: bool = False, max_num_seqs: int = 8, seed: int = 0,
                 small_gpu: bool = False):
        """`small_gpu` (e.g. L4, 22 GiB): cap the embedder sequence length at 2,048 and index in batches of 16."""
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.torch = torch
        self.topk, self.ctx_k, self.max_tokens = topk, ctx_k, max_tokens
        self.gen = Generator(generator, gpu_mem=gpu_mem, seed=seed, enforce_eager=enforce_eager,
                             max_num_seqs=max_num_seqs)
        self.emb_m = SentenceTransformer(embedder, device="cpu")   # load in fp32 on CPU, then fp16 on GPU
        self.emb_m.half()
        self.emb_m.to("cuda")
        if small_gpu:
            self.emb_m.max_seq_length = min(int(self.emb_m.max_seq_length or 8192), 2048)
        self.rr = CrossEncoder(reranker, device="cuda", max_length=512, model_kwargs={"torch_dtype": torch.float16})
        self.corpus = corpus
        self.index = HybridIndex(corpus, self.emb_m, batch=16 if small_gpu else 64)

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def embed(self, text: str) -> tuple[np.ndarray, float]:
        self.sync()
        t0 = time.perf_counter()
        v = self.emb_m.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        self.sync()
        return np.asarray(v, dtype=np.float32), time.perf_counter() - t0

    def retrieve(self, text: str, qvec: np.ndarray | None = None) -> tuple[list[str], float]:
        self.sync()
        t0 = time.perf_counter()
        hits = self.index.rerank(self.rr, text, self.index.search(text, k=self.topk, qvec=qvec))
        chunks = [self.corpus[h.idx] for h in hits[: self.ctx_k]]
        self.sync()
        return chunks, time.perf_counter() - t0

    def generate(self, text: str, chunks: list[str]) -> tuple[str, float]:
        self.sync()
        t0 = time.perf_counter()
        a = self.gen.answer(answer_messages(text, chunks), self.max_tokens)
        self.sync()
        return a, time.perf_counter() - t0
