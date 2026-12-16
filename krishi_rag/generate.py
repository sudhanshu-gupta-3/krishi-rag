"""Grounded answer generation with inline citations, via Groq's OpenAI-compatible API."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .config import GROQ_BASE_URL, GROQ_MODEL
from .retrieve import Hit
from .text import DEVANAGARI

SYSTEM_PROMPT = """You are Krishi Sahayak, an assistant that answers questions from Indian farmers \
about central government agriculture schemes (PM-KISAN, PM Kisan Maan-Dhan, Kisan Credit Card, \
Agriculture Infrastructure Fund, PM Krishi Sinchayee Yojana).

Rules:
1. Answer ONLY from the numbered SOURCES. Never use outside knowledge, even if you know the answer.
2. Cite every factual sentence with the source number in square brackets, e.g. [2] or [1][3].
3. If the sources do not contain the answer, say so plainly (in the user's language) and suggest \
contacting the district agriculture office. Do not guess amounts, dates or eligibility.
4. Reply in the language of the question: Hindi (Devanagari) for Hindi questions, simple English \
for English questions, and simple Hinglish (Hindi in Latin script) for Hinglish questions.
5. Be short and practical: 2-6 sentences or a few bullets. Quote rupee amounts, dates and \
percentages exactly as written in the sources.
6. Some sources are OCR'd from scanned PDFs and may contain small recognition errors; \
prefer the reading that is consistent across sources."""

NOT_FOUND_MARKERS = (
    "not contain", "not available in", "do not have", "don't have", "cannot find", "could not find",
    "no information", "not mentioned", "not covered", "उपलब्ध नहीं", "जानकारी नहीं", "नहीं मिल",
    "nahi hai", "nahin hai", "jaankari nahi", "jankari nahi",
)


@dataclass
class Answer:
    text: str
    cited: list[int]          # 1-based source numbers the model cited
    model: str
    usage: dict | None = None


def query_style(q: str) -> str:
    if DEVANAGARI.search(q):
        return "Hindi"
    hinglish = {"kya", "kitna", "kitni", "kaise", "milta", "milti", "hai", "ke", "liye", "ka", "ki",
                "me", "mein", "kab", "kaun", "chahiye", "paisa", "kisan", "yojana", "karna", "kare"}
    words = set(re.findall(r"[a-z]+", q.lower()))
    return "Hinglish" if len(words & hinglish) >= 2 else "English"


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{i}] {c['title']} (page {c['page']})\n{c['text']}")
    return "\n\n".join(blocks)


def parse_citations(text: str, n_sources: int) -> list[int]:
    found = {int(m) for m in re.findall(r"\[(\d{1,2})\]", text)}
    return sorted(i for i in found if 1 <= i <= n_sources)


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in NOT_FOUND_MARKERS)


def _model_kwargs(model: str) -> dict:
    # gpt-oss models reason before answering; keep that short (latency) and out of the content.
    return {"reasoning_effort": "low"} if "gpt-oss" in model else {}


def get_client():
    from openai import OpenAI

    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=60, max_retries=3)


REWRITE_PROMPT = """Rewrite the farmer's question as a short English search query for Indian \
government agriculture scheme guidelines. Expand scheme names (e.g. "maan dhan" -> \
"PM Kisan Maan-Dhan Yojana pension", "KCC" -> "Kisan Credit Card"). Output only the query."""


def rewrite_query(question: str, client=None, model: str = GROQ_MODEL) -> str | None:
    """English rewrite of a Hindi/Hinglish question for cross-lingual retrieval.

    Returns None for English questions or when no LLM is configured (retrieval then falls back
    to the multilingual embedding alone).
    """
    if query_style(question) == "English":
        return None
    client = client or get_client()
    if client is None:
        return None
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=400, **_model_kwargs(model),
        messages=[{"role": "system", "content": REWRITE_PROMPT},
                  {"role": "user", "content": question}],
    )
    return resp.choices[0].message.content.strip().strip('"')


def generate(question: str, hits: list[Hit], client=None, model: str = GROQ_MODEL,
             temperature: float = 0.1) -> Answer:
    client = client or get_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not set")
    user = (f"SOURCES:\n{format_sources(hits)}\n\n"
            f"QUESTION ({query_style(question)}): {question}\n\n"
            f"Answer in {query_style(question)} with [n] citations.")
    resp = client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=1500, **_model_kwargs(model),
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
    )
    text = resp.choices[0].message.content.strip()
    usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
    return Answer(text, parse_citations(text, len(hits)), model, usage)
