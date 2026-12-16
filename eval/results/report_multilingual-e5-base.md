### Retrieval (69 answerable questions, 553 chunks, `intfloat/multilingual-e5-base`)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |
|---|---|---|---|---|---|---|---|---|
| bm25 | 72.5 | 81.2 | 87.0 | 77.6 | 98.0 | 100.0 | 0.0 | 60.0 |
| dense | 73.9 | 89.9 | 91.3 | 81.3 | 98.0 | 100.0 | 33.3 | 80.0 |
| hybrid | 76.8 | 84.1 | 87.0 | 81.3 | 98.0 | 88.9 | 0.0 | 80.0 |

Per-language columns are Hit@5.
