### Retrieval (69 answerable questions, 553 chunks, `BAAI/bge-m3`)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | EN | HI | HI→EN docs | Hinglish |
|---|---|---|---|---|---|---|---|---|
| bm25 | 72.5 | 81.2 | 87.0 | 77.6 | 98.0 | 100.0 | 0.0 | 60.0 |
| dense | 75.4 | 85.5 | 94.2 | 82.7 | 100.0 | 100.0 | 66.7 | 60.0 |
| hybrid | 75.4 | 84.1 | 88.4 | 81.0 | 100.0 | 88.9 | 0.0 | 80.0 |

Per-language columns are Hit@5.
