"""Central configuration. Everything can be overridden with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=value lines); real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


_load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
SOURCES_FILE = DATA_DIR / "sources.json"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = Path(os.getenv("KRISHI_INDEX_DIR", DATA_DIR / "index"))

# Multilingual embedding model (supports Hindi + English, ~118M params, CPU friendly).
EMBED_MODEL = os.getenv("KRISHI_EMBED_MODEL", "intfloat/multilingual-e5-small")



def e5_prefixes(model_name: str) -> tuple[str, str]:
    """(query_prefix, passage_prefix). e5 models are trained with these; others are not."""
    return ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")


# Chunking
CHUNK_CHARS = int(os.getenv("KRISHI_CHUNK_CHARS", 900))
CHUNK_OVERLAP = int(os.getenv("KRISHI_CHUNK_OVERLAP", 150))

# Retrieval
TOP_K = int(os.getenv("KRISHI_TOP_K", 6))
RRF_K = 60  # standard reciprocal-rank-fusion constant

# Generation (Groq, OpenAI-compatible API)
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Groq's free tier allows 100 requests/day *per model*, so the rewrite and the answer use different
# models, and each falls back to the next model when its daily quota runs out.
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
ANSWER_MODELS = [GROQ_MODEL] + [m for m in os.getenv(
    "GROQ_FALLBACK_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b").split(",") if m and m != GROQ_MODEL]
REWRITE_MODELS = [m for m in os.getenv(
    "GROQ_REWRITE_MODELS", "openai/gpt-oss-20b,qwen/qwen3.8-27b").split(",") if m]
