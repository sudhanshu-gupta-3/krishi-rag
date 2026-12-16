"""Hybrid retrieval: multilingual dense (e5 + FAISS) + BM25, fused with Reciprocal Rank Fusion.

Why hybrid: dense vectors handle paraphrase and cross-lingual queries (a Hindi question
matching an English guideline); BM25 nails exact terms the embedding model blurs —
scheme names, form numbers, "Rs. 6000", "Section 4(b)".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import INDEX_DIR, RRF_K, TOP_K, e5_prefixes
from .text import tokenize

MODES = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    chunk: dict
    score: float
    ranks: dict = field(default_factory=dict)  # per-retriever rank, for debugging / UI


def rrf_fuse(rankings: dict[str, list[int]], k: int = RRF_K) -> list[tuple[int, float, dict]]:
    """Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (k + rank(d))."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict] = {}
    for name, ids in rankings.items():
        for rank, idx in enumerate(ids, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(idx, {})[name] = rank
    order = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [(i, scores[i], ranks[i]) for i in order]


class Retriever:
    def __init__(self, index_dir: Path = INDEX_DIR, model=None):
        import faiss
        from rank_bm25 import BM25Okapi

        meta = json.loads((index_dir / "meta.json").read_text())
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.index = faiss.read_index(str(index_dir / "dense.faiss"))
        self.bm25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in self.chunks])
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(meta["embed_model"])
        self.model = model
        self.meta = meta
        self.query_prefix = e5_prefixes(meta["embed_model"])[0]

    def _dense(self, query: str, n: int) -> list[int]:
        q = self.model.encode([f"{self.query_prefix}{query}"], normalize_embeddings=True).astype("float32")
        _, ids = self.index.search(q, n)
        return [int(i) for i in ids[0] if i >= 0]

    def _bm25(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:n]
        return [int(i) for i in top if scores[i] > 0]

    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid", pool: int = 40,
               extra_queries: list[str] | None = None) -> list[Hit]:
        """Retrieve top-k chunks.

        extra_queries: alternative phrasings of the same question (e.g. an English rewrite of a
        Hindi/Hinglish query). Each is retrieved independently and all rankings are fused, so a
        Hindi question can still hit English-only guidelines.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        rankings = {}
        for qi, q in enumerate([query, *(extra_queries or [])]):
            tag = "" if qi == 0 else f"@{qi}"
            if mode in ("dense", "hybrid"):
                rankings[f"dense{tag}"] = self._dense(q, pool)
            if mode in ("bm25", "hybrid"):
                rankings[f"bm25{tag}"] = self._bm25(q, pool)
        fused = rrf_fuse(rankings)[:k]
        return [Hit(self.chunks[i], s, r) for i, s, r in fused]
