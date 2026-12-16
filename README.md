# 🌾 Krishi Sahayak: bilingual RAG over Indian farmer-scheme guidelines

Ask questions in **Hindi, English or Hinglish** about central government farmer-welfare schemes, and get
short answers **grounded in the official guideline PDFs, with page-level citations**.

> *"ड्रिप सिंचाई पर छोटे किसानों को कितनी सब्सिडी मिलती है?"* (How much drip-irrigation subsidy do small farmers get?) The answer is written in Hindi, but the fact lives in an English-only guideline, so the system has to retrieve across languages and then cite the page.

**Live demo:** **[krishi-rag.streamlit.app](https://krishi-rag.streamlit.app)** (may take ~30 s to wake up) · **Stack:** Python · Tesseract OCR · multilingual-e5 · FAISS · BM25 · Groq (Qwen 3.8 27B, gpt-oss) · Streamlit · Docker

**Results on a 73-question bilingual test set:** 97.1 % retrieval Hit@5 · 97.1 % answer accuracy · 100 % of answers cited · 100 % correct refusals on out-of-scope questions · Hindi→English-only retrieval 0 % → 83 %

---

## Why this is harder than a typical "chat with PDF" demo

| Problem | What I found | What I did |
|---|---|---|
| **Broken Hindi text** | Hindi PDFs use legacy (non-Unicode) fonts. The text layer *looks* like Devanagari but is garbage: "सम्मान निधि" extracts as "सम्मान ननधध". | Detect Devanagari pages and re-read them with **Tesseract OCR (`hin+eng`)**. |
| **Scanned circulars** | Key letters (KCC drive, refunds, grievances) are scans with no text layer. | OCR any page with < 80 chars of text. 63 of 202 pages go through OCR, logged per page in `pages.jsonl`. |
| **Cross-lingual questions** | Most guidelines exist only in English, but farmers ask in Hindi/Hinglish. A Hindi question about an English-only document got **0–17 % Hit@5**. | A small LLM translates the question into an English search query using a scheme-name glossary, and retrieval runs on that query. Hindi→English-only Hit@5 went from **0 % to 83 %**. |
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
       ──► BM25 + dense on that query ──► RRF fusion ──► top-6 chunks
       ──► Groq LLM: grounded answer in the question's language, with [n] citations
           (model fallback chain: free tier allows 100 requests/day per model)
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
| Hybrid + fuse original & English rewrite | 78.3 | 94.2 | 97.1 | 86.3 | 98.0 | 100 | 83.3 | 100 |
| **Hybrid on English rewrite (shipped)** | **82.6** | **92.8** | **97.1** | **88.7** | 98.0 | 100 | **83.3** | **100** |

Per-language columns are Hit@5. Takeaways:
- Hybrid beats either retriever alone on Hit@1 and MRR. BM25 handles exact amounts and scheme names, and dense handles paraphrases.
- **Cross-lingual retrieval is the real weakness.** Bigger embedders help the dense retriever (17 % → 33 % → 67 % for e5-small → e5-base → bge-m3). But fusing in Hindi BM25, which can only match Hindi documents, drags hybrid back to 0 %. A bigger model alone doesn't fix it. Rewriting the query into English targets the actual cause, and lifts it to 83 % with the *smallest* model.
- **Rewrite quality matters as much as retrieval.** A first version of the rewrite prompt pulled in the wrong scheme (it turned "PM Kisan" into "PM Kisan *Maan-Dhan*") and sometimes returned empty strings. A scheme-name glossary plus an empty-output fallback raised Hindi→English from 50 % to 83 % and overall Hit@5 from 92.8 % to 97.1 %.
- Searching with the rewrite alone ranks better (MRR 88.7) than fusing the original Hindi query back in (86.3), because Hindi BM25 pulls in Hindi-only pages.
- **e5-small is the default.** Once BM25 is fused in, the larger models gain little, and they cost 2–5× the RAM and latency. bge-m3 needs about 2.3 GB of RAM and took about 20 minutes on an 8 GB laptop CPU to download (2.2 GB) and embed the corpus, which is too heavy for a free CPU Space.

### Answer quality (all 73 questions, `qwen/qwen3.8-27b`, top-6 chunks)

| Metric | Value |
|---|---|
| Answer accuracy (every key fact present, regex-checked) | **97.1 %** |
| Answers with at least one `[n]` citation | **100 %** |
| Citation precision (cited page actually contains the answer) | **91.2 %** |
| Correct refusal on out-of-scope questions (MSP, PMFBY claims, PM-KUSUM, DAP price) | **100 %** (4/4) |
| False refusal on answerable questions | 2.9 % |
| Reply written in the question's language (Hindi / English / Hinglish) | **100 %** |

Accuracy by type: English 100 %, Hindi 100 %, Hinglish 100 %, Hindi→English-only 66.7 % (4/6).
The two misses: one answer described AIF projects correctly but without the specific words the grader
checks for, and one Hindi KCC answer missed "land records". When the model lacked an answer it
**refused instead of guessing**, which is the safe failure mode.

Latency: one question takes about 1 s for the LLM answer plus about 1–2 s for the rewrite (Groq). Back-to-back
eval runs are slower (median 11.6 s) because of the free tier's tokens-per-minute throttling.

Per-question answers, citations and retrieved chunks are in `eval/results/generation_rows.json`.

Small-sample caveat: the Hindi→English (n=6) and Hinglish (n=5) slices are small, so read them as directional.

## Run it locally

```bash
python3.14 -m venv .venv && source .venv/bin/activate   # Python 3.11+; Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                 # includes CPU-only torch
cp .env.example .env            # add a free GROQ_API_KEY (console.groq.com)
streamlit run app.py            # works without a key too (retrieval-only mode)
```

The processed pages and the search index are committed, so the app runs immediately. To rebuild from the source PDFs:

```bash
python -m krishi_rag.download   # 19 PDFs from pmkisan.gov.in / pmksy.gov.in
python -m krishi_rag.parse      # needs Tesseract + hin.traineddata (put it in .tessdata/ or set TESSDATA_PREFIX)
python -m krishi_rag.index      # chunks + embeddings + FAISS
python -m eval.run_eval [--generate]
pytest -q tests                 # 17 unit tests, no models needed
```

## Project layout

```
krishi_rag/   download · parse (OCR routing) · text (lang-id, tokenizer, chunker) · index · retrieve (BM25+dense+RRF) · generate (Groq, citations, rewrite) · rag (pipeline)
eval/         questions.jsonl · run_eval.py · results/
app.py        Streamlit UI
Dockerfile    portable container image (CPU torch, embedding model baked in)
```

## Deploy (free)

**Streamlit Community Cloud:** go to share.streamlit.io → *Create app* → pick this repo, branch `main`,
file `app.py` (Python 3.14, the default). Under *Advanced settings → Secrets* add `GROQ_API_KEY = "gsk_..."`.

Any Docker host also works: `docker build -t krishi . && docker run -p 7860:7860 -e GROQ_API_KEY=... krishi`.

Free-tier note: Groq allows about 100 requests/day per model. The app spreads load across models
(rewrite on `gpt-oss-20b`, answers on `qwen3.8-27b` with fallbacks), caches repeated questions,
and shows retrieved sources if every quota is used up.

## Limitations and next steps

- OCR has some character errors (e.g. "2019" read as "209" on a few scanned letters). The prompt tells the model to prefer readings that agree across sources, and the native-text English version of the same fact usually exists.
- The corpus covers five central schemes. Next additions: PMFBY crop insurance, Soil Health Card, state schemes.
- Possible upgrades: a cross-encoder reranker (bge-reranker-v2-m3) if GPU hosting is available; voice input (Whisper) for low-literacy users.

**Disclaimer:** this is an independent educational project, not an official government service. Always confirm with your district agriculture office or the official scheme portals.

Source documents are publications of the Government of India (Ministry of Agriculture & Farmers Welfare), used here for research and education.
