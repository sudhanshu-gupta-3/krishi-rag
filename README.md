# 🌾 Krishi Sahayak: bilingual RAG over Indian farmer-scheme guidelines

Ask questions in **Hindi, English or Hinglish** about central government farmer-welfare schemes, and get
short answers **grounded in the official guideline PDFs, with page-level citations**.

> *"ड्रिप सिंचाई पर छोटे किसानों को कितनी सब्सिडी मिलती है?"* (How much drip-irrigation subsidy do small farmers get?) The answer is written in Hindi, but the fact lives in an English-only guideline, so the system has to retrieve across languages and then cite the page.

**Live demo:** _coming soon (Hugging Face Space)_ · **Stack:** Python · Tesseract OCR · multilingual-e5 · FAISS · BM25 · Groq (gpt-oss-120b) · Streamlit · Docker

---

## Why this is harder than a typical "chat with PDF" demo

| Problem | What I found | What I did |
|---|---|---|
| **Broken Hindi text** | Hindi PDFs use legacy (non-Unicode) fonts. The text layer *looks* like Devanagari but is garbage: "सम्मान निधि" extracts as "सम्मान ननधध". | Detect Devanagari pages and re-read them with **Tesseract OCR (`hin+eng`)**. |
| **Scanned circulars** | Key letters (KCC drive, refunds, grievances) are scans with no text layer. | OCR any page with < 80 chars of text. 63 of 202 pages go through OCR, logged per page in `pages.jsonl`. |
| **Cross-lingual questions** | Most guidelines exist only in English, but farmers ask in Hindi/Hinglish. A Hindi question about an English-only document got **0–17 % Hit@5**. | An LLM writes an English version of the question, both are searched, and the rankings are merged with Reciprocal Rank Fusion. |
| **Exact facts** | Embeddings blur exact terms like "Rs. 6000", "90:10", "PMJJBY". | **Hybrid retrieval:** BM25 (with a Devanagari-aware tokenizer) + dense vectors, merged with RRF. |
| **Hallucination risk** | Wrong amounts or eligibility rules cause real harm. | The answer must use only the given sources, cite `[n]` per sentence, and say "not in the sources" otherwise. The eval includes out-of-scope questions to check this. |

## Architecture

```
 PDFs (19 official docs, EN + HI)
   │  download.py   (OS trust store: some .gov.in sites send incomplete TLS chains)
   ▼
 parse.py ── native text layer ───────────────┐
          └─ OCR (Tesseract hin+eng) for      │──► pages.jsonl (202 pages, committed)
             scanned / legacy-font Hindi pages┘
   ▼
 index.py ── line-aware chunking (900 chars, 150 overlap) → 553 chunks (444 EN / 109 HI)
          ├─ multilingual-e5-small embeddings → FAISS (exact inner product)
          └─ BM25 tokens (stop-words, Devanagari-safe)
   ▼
 query ──► [Hindi/Hinglish?] LLM English rewrite
       ──► BM25 + dense for original and rewrite ──► RRF fusion ──► top-6 chunks
       ──► Groq LLM: grounded answer in the question's language, with [n] citations
       ──► Streamlit UI: answer + expandable cited sources + link to the PDF
```

## Evaluation

`eval/questions.jsonl` has **73 hand-written questions**:

| Type | n | Example |
|---|---|---|
| English | 49 | *Up to what loan amount is credit guarantee available under AIF?* |
| Hindi (answer in Hindi docs) | 9 | *मान धन योजना का पेंशन कोष प्रबंधक कौन है?* |
| Hindi → English-only docs | 6 | *कृषि अवसंरचना कोष का कुल आकार कितना है?* |
| Hinglish | 5 | *kisan credit card banwane ke liye kya documents chahiye* |
| Out-of-scope (should refuse) | 4 | *What is the MSP of wheat for 2025-26?* |

**Labels are auditable, not hand-picked chunk IDs.** Each question names candidate documents plus an
evidence regex, and every page that matches counts as gold (3.6 pages per question on average). That way
the Hindi and English versions of the same fact both count as correct.

### Retrieval (69 answerable questions, Hit@k = a gold page is in the top-k)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |
|---|---|---|---|---|---|---|---|---|
| BM25 | 72.5 | 81.2 | 87.0 | 77.6 | 98.0 | 100 | 0.0 | 60.0 |
| Dense (e5-small) | 71.0 | 87.0 | 87.0 | 78.4 | 95.9 | 100 | 16.7 | 60.0 |
| **Hybrid (RRF)** | 73.9 | 85.5 | 88.4 | 80.4 | 98.0 | 100 | 0.0 | 80.0 |
| Dense (e5-base, 2× size) | 73.9 | 89.9 | 91.3 | 81.3 | 98.0 | 100 | 33.3 | 80.0 |
| Hybrid (e5-base) | 76.8 | 84.1 | 87.0 | 81.3 | 98.0 | 88.9 | 0.0 | 80.0 |
| Dense (bge-m3, 568M) | 75.4 | 85.5 | 94.2 | 82.7 | 100 | 100 | 66.7 | 60.0 |
| Hybrid (bge-m3) | 75.4 | 84.1 | 88.4 | 81.0 | 100 | 88.9 | 0.0 | 80.0 |
<!-- REWRITE_ROW -->

Per-language columns are Hit@5. Takeaways:
- Hybrid beats either retriever alone on Hit@1 and MRR. BM25 handles exact amounts and scheme names, and dense handles paraphrases.
- **Cross-lingual retrieval is the real weakness.** Bigger embedders help the dense retriever (17 % → 33 % → 67 % for e5-small → e5-base → bge-m3). But fusing in Hindi BM25, which can only match Hindi documents, drags hybrid back to 0 %. A bigger model alone doesn't fix it; rewriting the query into English targets the actual cause.
- **e5-small is the default.** Once BM25 is fused in, the larger models gain little, and they cost 2–5× the RAM and latency. bge-m3 needs about 2.3 GB of RAM and took about 20 minutes on an 8 GB laptop CPU to download (2.2 GB) and embed the corpus, which is too heavy for a free CPU Space.

<!-- GENERATION_RESULTS -->

Small-sample caveat: the Hindi→English (n=6) and Hinglish (n=5) slices are small, so read them as directional.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
cp .env.example .env            # add a free GROQ_API_KEY (console.groq.com)
streamlit run app.py            # works without a key too (retrieval-only mode)
```

The processed pages and the search index are committed, so the app runs immediately. To rebuild from the source PDFs:

```bash
python -m krishi_rag.download   # 19 PDFs from pmkisan.gov.in / pmksy.gov.in
python -m krishi_rag.parse      # needs Tesseract + hin.traineddata (put it in .tessdata/ or set TESSDATA_PREFIX)
python -m krishi_rag.index      # chunks + embeddings + FAISS
python -m eval.run_eval [--generate]
pytest -q tests                 # 16 unit tests, no models needed
```

## Project layout

```
krishi_rag/   download · parse (OCR routing) · text (lang-id, tokenizer, chunker) · index · retrieve (BM25+dense+RRF) · generate (Groq, citations, rewrite) · rag (pipeline)
eval/         questions.jsonl · run_eval.py · results/
app.py        Streamlit UI
Dockerfile    Hugging Face Spaces image (CPU torch, embedding model baked in)
scripts/      deploy_space.py
```

## Limitations and next steps

- OCR has some character errors (e.g. "2019" read as "209" on a few scanned letters). The prompt tells the model to prefer readings that agree across sources, and the native-text English version of the same fact usually exists.
- The corpus covers five central schemes. Next additions: PMFBY crop insurance, Soil Health Card, state schemes.
- Possible upgrades: a cross-encoder reranker (bge-reranker-v2-m3) if GPU hosting is available; voice input (Whisper) for low-literacy users.

**Disclaimer:** this is an independent educational project, not an official government service. Always confirm with your district agriculture office or the official scheme portals.

Source documents are publications of the Government of India (Ministry of Agriculture & Farmers Welfare), used here for research and education.
