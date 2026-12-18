# TAT-QA open-corpus retrieval · dev · 1668 questions

Corpus: 15910 chunks from 2756 contexts (all splits pooled); 1.32 gold chunks per question. Embedding `BAAI/bge-small-en-v1.5`.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Right context@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 25.2% | 34.6% | 39.2% | 46.6% | 60.2% | 36.4% |
| dense | 20.0% | 29.1% | 33.7% | 41.7% | 53.7% | 31.0% |
| dense, own context only | 66.9% | 92.0% | 98.6% | 100.0% | 100.0% | 90.1% |
| dense+instruction | 20.9% | 30.6% | 35.1% | 42.8% | 55.5% | 32.1% |
| hybrid (dense + bm25, RRF) | 25.4% | 37.0% | 42.9% | 51.4% | 64.0% | 38.9% |

Recall@3 by answer source:

| Method | Table | Text | Table + text |
|---|---:|---:|---:|
| bm25 | 30.2% | 64.9% | 18.0% |
| dense | 25.8% | 52.8% | 15.9% |
| dense, own context only | 95.3% | 97.9% | 82.3% |
| dense+instruction | 26.2% | 57.6% | 16.5% |
| hybrid (dense + bm25, RRF) | 33.4% | 65.0% | 21.0% |
