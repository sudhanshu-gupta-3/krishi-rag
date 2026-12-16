### Retrieval (69 answerable questions, 553 chunks, `intfloat/multilingual-e5-small`)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |
|---|---|---|---|---|---|---|---|---|
| bm25 | 72.5 | 81.2 | 87.0 | 77.6 | 98.0 | 100.0 | 0.0 | 60.0 |
| dense | 71.0 | 87.0 | 87.0 | 78.4 | 95.9 | 100.0 | 16.7 | 60.0 |
| hybrid | 73.9 | 85.5 | 88.4 | 80.4 | 98.0 | 100.0 | 0.0 | 80.0 |
| hybrid+fused-rewrite | 78.3 | 94.2 | 97.1 | 86.3 | 98.0 | 100.0 | 83.3 | 100.0 |
| hybrid+rewrite | 82.6 | 92.8 | 97.1 | 88.7 | 98.0 | 100.0 | 83.3 | 100.0 |

Per-language columns are Hit@5.

### Generation (73/73 questions; models: `qwen/qwen3.8-27b`; hybrid+rewrite retrieval, top-6 chunks)

| Metric | Value |
|---|---|
| Answer accuracy (all key facts present) | 97.1% |
| ...when retrieved context contains the answer | 97.1% |
| Answers with ≥1 citation | 100.0% |
| Citation precision (cited page is a gold page) | 91.2% |
| Correct refusal on out-of-scope questions | 100.0% |
| False refusal on answerable questions | 2.9% |
| Reply language matches question | 100.0% |
| Median generation latency | 11.65s |

Accuracy by question type: en 100.0%, hi 100.0%, cross 66.7%, hinglish 100.0%
