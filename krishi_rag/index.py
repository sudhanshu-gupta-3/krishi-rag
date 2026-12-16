"""Build the retrieval index: chunks + multilingual dense vectors (FAISS) + BM25 tokens.

    python -m krishi_rag.index
"""
from __future__ import annotations

import json
import time

import numpy as np

from .config import CHUNK_CHARS, CHUNK_OVERLAP, EMBED_MODEL, INDEX_DIR, SOURCES_FILE, e5_prefixes
from .text import chunk_text, detect_lang


def build_chunks() -> list[dict]:
    from .parse import load_pages

    sources = {s["id"]: s for s in json.loads(SOURCES_FILE.read_text(encoding="utf-8"))}
    chunks = []
    for page in load_pages():
        src = sources[page["doc_id"]]
        for j, text in enumerate(chunk_text(page["text"], CHUNK_CHARS, CHUNK_OVERLAP)):
            if len(text) < 60:  # headers, page numbers, signatures
                continue
            chunks.append({
                "id": f"{page['doc_id']}:p{page['page']}:{j}",
                "doc_id": page["doc_id"],
                "title": src["title"],
                "scheme": src["scheme"],
                "url": src["url"],
                "page": page["page"],
                "lang": detect_lang(text),
                "text": text,
            })
    return chunks


def embed_passages(model, chunks: list[dict], model_name: str) -> np.ndarray:
    # e5 models expect "passage: " / "query: " prefixes. Prepending the document title
    # gives short chunks (e.g. a single FAQ answer) the context of which scheme they're from.
    prefix = e5_prefixes(model_name)[1]
    texts = [f"{prefix}{c['title']} | {c['scheme']}\n{c['text']}" for c in chunks]
    return model.encode(texts, batch_size=32, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True).astype("float32")


def build(model_name: str = EMBED_MODEL, out_dir=INDEX_DIR) -> None:
    import faiss
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    chunks = build_chunks()
    model = SentenceTransformer(model_name)
    vecs = embed_passages(model, chunks, model_name)
    index = faiss.IndexFlatIP(vecs.shape[1])  # exact cosine search; corpus is small
    index.add(vecs)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "dense.faiss"))
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out_dir / "meta.json").write_text(json.dumps({
        "embed_model": model_name, "n_chunks": len(chunks), "dim": int(vecs.shape[1]),
        "chunk_chars": CHUNK_CHARS, "chunk_overlap": CHUNK_OVERLAP,
    }, indent=2))
    langs = {lang: sum(c["lang"] == lang for c in chunks) for lang in ("en", "hi")}
    print(f"{len(chunks)} chunks {langs} indexed with {model_name} "
          f"in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # optional: python -m krishi_rag.index <model_name> <out_dir>
    if len(sys.argv) == 3:
        build(sys.argv[1], Path(sys.argv[2]))
    else:
        build()
