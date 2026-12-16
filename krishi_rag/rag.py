"""End-to-end pipeline: (rewrite) -> hybrid retrieve -> grounded generation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import GROQ_MODEL, TOP_K
from .generate import Answer, generate, get_client, rewrite_query
from .retrieve import Hit, Retriever


@dataclass
class Result:
    question: str
    rewrite: str | None
    hits: list[Hit]
    answer: Answer | None
    error: str | None = None
    timings: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, retriever: Retriever | None = None, model: str = GROQ_MODEL):
        self.retriever = retriever or Retriever()
        self.client = get_client()
        self.model = model

    @property
    def llm_enabled(self) -> bool:
        return self.client is not None

    def ask(self, question: str, k: int = TOP_K, use_rewrite: bool = True) -> Result:
        t = {}
        error = None
        rewrite = None
        t0 = time.perf_counter()
        if use_rewrite and self.llm_enabled:
            try:
                rewrite = rewrite_query(question, self.client, self.model)
            except Exception as e:  # noqa: BLE001 - degrade to plain retrieval
                error = f"query rewrite failed: {e}"
        t["rewrite_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        hits = self.retriever.search(question, k=k, extra_queries=[rewrite] if rewrite else None)
        t["retrieve_s"] = time.perf_counter() - t0

        answer = None
        if self.llm_enabled:
            t0 = time.perf_counter()
            try:
                answer = generate(question, hits, self.client, self.model)
            except Exception as e:  # noqa: BLE001 - UI still shows retrieved sources
                error = f"generation failed: {e}"
            t["generate_s"] = time.perf_counter() - t0
        return Result(question, rewrite, hits, answer, error, t)
