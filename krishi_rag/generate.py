"""Grounded answer generation with inline citations, via Groq's OpenAI-compatible API."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .config import ANSWER_MODELS, GROQ_BASE_URL, REWRITE_MODELS
from .retrieve import Hit
from .text import DEVANAGARI

SYSTEM_PROMPT = """You are Krishi Sahayak, an assistant that answers questions from Indian farmers \
about central government agriculture schemes (PM-KISAN, PM Kisan Maan-Dhan, Kisan Credit Card, \
Agriculture Infrastructure Fund, PM Krishi Sinchayee Yojana).

Rules:
1. Answer ONLY from the numbered SOURCES. Never use outside knowledge, even if you know the answer.
2. Cite every factual sentence with the source number in square brackets, e.g. [2] or [1][3].
3. If the sources do not contain the answer, say so plainly and suggest contacting the district \
agriculture office. Do not guess amounts, dates or eligibility.
4. Write the WHOLE reply, including any "not found" message, in the language of the question: \
Hindi (Devanagari) for Hindi questions, simple English for English questions, and simple \
Hinglish (Hindi in Latin script) for Hinglish questions. Never mix languages.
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
    # Hindi function words only: scheme names ("Kisan", "Yojana") appear in English questions too
    hinglish = {"kya", "kitna", "kitni", "kitne", "kaise", "milta", "milti", "milega", "hai", "hain",
                "ke", "liye", "ka", "ki", "ko", "se", "me", "mein", "par", "kab", "kaun", "kahan",
                "chahiye", "paisa", "karna", "kare", "karein", "nahi", "aur", "wapas"}
    words = set(re.findall(r"[a-z]+", q.lower()))
    return "Hinglish" if len(words & hinglish) >= 2 else "English"


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{i}] {c['title']} (page {c['page']})\n{c['text']}")
    return "\n\n".join(blocks)


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Source numbers cited as [1], [1, 3], [1][2] or 【1】."""
    found = set()
    for group in re.findall(r"[\[【]\s*(\d{1,2}(?:\s*[,،]\s*\d{1,2})*)\s*[\]】]", text):
        found.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(i for i in found if 1 <= i <= n_sources)


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in NOT_FOUND_MARKERS)


class QuotaExhausted(RuntimeError):
    """Every configured model hit its rate limit (Groq free tier: 100 requests/day per model)."""


def _model_kwargs(model: str) -> dict:
    # gpt-oss models reason before answering; keep that short (latency) and out of the content.
    return {"reasoning_effort": "low"} if "gpt-oss" in model else {}


def get_client():
    from openai import OpenAI

    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    # One quick retry only: a daily-quota 429 should fail over to the next model, not stall.
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=60, max_retries=1)


def _complete(client, models: list[str], messages: list[dict], **kwargs):
    """Chat completion with fallback to the next model when one is rate-limited."""
    from openai import RateLimitError

    last = None
    for model in models:
        try:
            resp = client.chat.completions.create(model=model, messages=messages,
                                                  **_model_kwargs(model), **kwargs)
            return resp, model
        except RateLimitError as e:
            last = e
    raise QuotaExhausted(f"all models rate-limited ({', '.join(models)})") from last


REWRITE_PROMPT = """Translate the farmer's question into a short English search query for Indian \
government agriculture scheme guidelines. Keep the meaning exactly; do not add any scheme the \
question does not mention or clearly imply. Use these official names when they apply:
- "PM Kisan", "पीएम किसान", "किसान सम्मान निधि" -> PM-KISAN (Pradhan Mantri Kisan Samman Nidhi)
- "maan dhan", "मान धन", farmer pension -> PM Kisan Maan-Dhan Yojana (PM-KMY) pension
- "KCC", "kisan credit card", "क्रेडिट कार्ड" -> Kisan Credit Card (KCC)
- drip / sprinkler / micro irrigation, "सिंचाई" -> PMKSY Per Drop More Crop micro irrigation
- "एग्रीकल्चर इंफ्रास्ट्रक्चर फंड", "कृषि अवसंरचना कोष" -> Agriculture Infrastructure Fund (AIF)
Output only the English query, nothing else."""


def rewrite_query(question: str, client=None, models: list[str] = REWRITE_MODELS) -> str | None:
    """English rewrite of a Hindi/Hinglish question for cross-lingual retrieval.

    Returns None for English questions, when no LLM is configured, or when every model returns
    an empty rewrite (retrieval then uses the original question).
    """
    if query_style(question) == "English":
        return None
    client = client or get_client()
    if client is None:
        return None
    messages = [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}]
    for i in range(len(models)):
        # reasoning models occasionally spend the whole budget thinking and return nothing
        resp, _ = _complete(client, models[i:], temperature=0, max_tokens=400, messages=messages)
        text = (resp.choices[0].message.content or "").strip().strip('"')
        if text:
            return text
    return None


def generate(question: str, hits: list[Hit], client=None, models: list[str] = ANSWER_MODELS,
             temperature: float = 0.1) -> Answer:
    client = client or get_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not set")
    style = query_style(question)
    user = (f"SOURCES:\n{format_sources(hits)}\n\n"
            f"QUESTION ({style}): {question}\n\n"
            f"Answer in {style}. Cite sources as [1], [2] after each fact.")
    resp, model = _complete(client, models, temperature=temperature, max_tokens=1500,
                            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                      {"role": "user", "content": user}])
    text = resp.choices[0].message.content.strip()
    usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
    return Answer(text, parse_citations(text, len(hits)), model, usage)
