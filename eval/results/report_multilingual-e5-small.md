### Retrieval (69 answerable questions, 553 chunks, `intfloat/multilingual-e5-small`)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |
|---|---|---|---|---|---|---|---|---|
| bm25 | 72.5 | 81.2 | 87.0 | 77.6 | 98.0 | 100.0 | 0.0 | 60.0 |
| dense | 71.0 | 87.0 | 87.0 | 78.4 | 95.9 | 100.0 | 16.7 | 60.0 |
| hybrid | 73.9 | 85.5 | 88.4 | 80.4 | 98.0 | 100.0 | 0.0 | 80.0 |

Per-language columns are Hit@5.
