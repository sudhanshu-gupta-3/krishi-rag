"""Krishi Sahayak — bilingual Q&A over Indian farmer-welfare scheme guidelines.

    streamlit run app.py
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # keep sentence-transformers from importing TensorFlow

import streamlit as st

# On Streamlit Community Cloud the key lives in the app's Secrets; expose it the same way
# a local .env does, before krishi_rag reads its config.
try:
    for _key in ("GROQ_API_KEY", "GROQ_MODEL"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:  # noqa: BLE001 - no secrets.toml locally: .env / environment is used instead
    pass

from krishi_rag.config import ANSWER_MODELS  # noqa: E402
from krishi_rag.rag import Pipeline  # noqa: E402

st.set_page_config(page_title="Krishi Sahayak · Farmer Scheme Q&A", page_icon="🌾", layout="wide")

EXAMPLES = [
    "पीएम किसान में साल में कितने रुपये मिलते हैं?",
    "ड्रिप सिंचाई पर छोटे किसानों को कितनी सब्सिडी मिलती है?",
    "Who is not eligible for PM-KISAN?",
    "What is the monthly pension under PM Kisan Maan-Dhan Yojana?",
    "kisan credit card ke liye kya documents chahiye",
    "Which projects can get a loan under the Agriculture Infrastructure Fund?",
]


@st.cache_resource(show_spinner="Loading the search index and embedding model…")
def load_pipeline() -> Pipeline:
    return Pipeline()


pipe = load_pipeline()


class _DontCache(Exception):
    def __init__(self, result):
        self.result = result


@st.cache_data(ttl=24 * 3600, max_entries=2000, show_spinner=False)
def _cached_ask(question: str, k: int, use_rewrite: bool):
    res = pipe.ask(question, k=k, use_rewrite=use_rewrite)
    if res.error or (pipe.llm_enabled and res.answer is None):
        raise _DontCache(res)  # never cache failures (e.g. quota hit): retry next time
    return res


def ask(question: str, k: int, use_rewrite: bool):
    """Repeat questions (e.g. the example buttons) are served from cache, saving LLM quota."""
    try:
        return _cached_ask(question, k, use_rewrite)
    except _DontCache as e:
        return e.result

with st.sidebar:
    st.header("🌾 Krishi Sahayak")
    st.write(
        "Ask questions in **Hindi, English or Hinglish** about central farmer-welfare schemes. "
        "Answers come only from official guideline PDFs, and each one cites the page it is based on."
    )
    st.markdown(
        "**Covered:** PM-KISAN · PM Kisan Maan-Dhan (pension) · Kisan Credit Card · "
        "Agriculture Infrastructure Fund · PM Krishi Sinchayee Yojana (micro-irrigation)"
    )
    k = st.slider("Sources to retrieve", 3, 10, 6)
    use_rewrite = st.toggle("Cross-lingual query rewrite", value=True,
                            help="Search with an English rewrite of Hindi/Hinglish questions, so "
                                 "they also find guidelines that exist only in English.")
    st.divider()
    st.caption(f"Retrieval: BM25 + `{pipe.retriever.meta['embed_model']}` (RRF fusion) over "
               f"{len(pipe.retriever.chunks)} chunks")
    st.caption(f"LLM: `{ANSWER_MODELS[0]}` via Groq (falls back to other models)" if pipe.llm_enabled
               else "LLM: not configured, so only retrieved sources are shown")
    st.caption("Not official advice. Always confirm with your district agriculture office.")

st.title("Ask about farmer schemes · किसान योजनाओं के बारे में पूछें")

if "q" not in st.session_state:
    st.session_state.q = ""
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.q = ex

question = st.text_input("Your question / आपका प्रश्न", key="q",
                         placeholder="e.g. मान धन योजना में पेंशन कितनी मिलती है?")

if question.strip():
    with st.spinner("Searching guidelines and drafting an answer…"):
        res = ask(question.strip(), k, use_rewrite)

    if res.error and "rate-limited" in res.error:
        st.info("Today's free AI quota is used up, so no answer can be written right now. "
                "The most relevant official passages are below. Please try again tomorrow.")
    elif res.error:
        st.warning(res.error)
    if res.answer:
        st.subheader("Answer")
        st.markdown(res.answer.text)
    elif not pipe.llm_enabled:
        st.info("No LLM key is configured, so here are the most relevant passages.")

    meta = []
    if res.rewrite:
        meta.append(f"English search query: *{res.rewrite}*")
    meta.append(" · ".join(f"{name.replace('_s', '')} {secs:.2f}s"
                           for name, secs in res.timings.items()))
    if res.answer:
        meta.append(f"model: {res.answer.model}")
    st.caption("  \n".join(meta))

    st.subheader("Sources")
    cited = set(res.answer.cited) if res.answer else set()
    for i, h in enumerate(res.hits, 1):
        c = h.chunk
        mark = "✅ cited · " if i in cited else ""
        with st.expander(f"[{i}] {mark}{c['title']} · page {c['page']} · {c['lang'].upper()}",
                         expanded=(i in cited and len(cited) <= 2)):
            st.text(c["text"])
            st.markdown(f"[Open source PDF]({c['url'].replace(' ', '%20')}) · "
                        f"retriever ranks: `{h.ranks}`")
