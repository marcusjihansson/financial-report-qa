---
license: mit
language: en
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: BAAI/bge-small-en-v1.5
tags:
- feature-extraction
- finance
- information-retrieval
- matryoshka
- sentence-transformers
---

# BGE-small for financial report retrieval

This English encoder ranks financial tables and paragraphs against a question.
It produces 384-dimensional embeddings with trained prefixes at 256, 128 and
64 dimensions. Use it for retrieval. The [companion application](https://github.com/marcusjihansson/learned-retrieval-policy)
handles cited answers and arithmetic separately.

## Run on CPU

Install `sentence-transformers>=6.3,<7`. Use the same encoding for questions
and passages, with no added prompt. For cosine search, normalize after truncation.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("marcusfridjohansson/bge-small-finance-matryoshka", device="cpu")
model.max_seq_length = 512
examples = [
    "What was card revenue in 2024?",
    "Card revenue | 2024 | 2023\nUSD millions | 42 | 37",
    "The loan portfolio is reviewed quarterly.",
]
vectors = model.encode(examples, truncate_dim=128, normalize_embeddings=True)
print(vectors.shape)                   # (3, 128)
print(vectors[1:] @ vectors[0])        # cosine similarities
```

## Training and evaluation

This is seed 0 of a fine-tune of [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
Training used 17,643 question–positive pairs from TAT-QA **train**, with one
mined negative per pair, multiple-negatives ranking loss and Matryoshka loss.
We trained for two epochs on a Modal L4 with BF16, batch size 64, learning rate
5e-5 and 10% warmup. Mean development Recall@5 across three seeds selected the
configuration from four alternatives.

The test retrieved evidence for 1,663 questions from 15,910 passages pooled
across TAT-QA splits. We rendered each table as rows of pipe-separated cells
and kept each paragraph as a separate passage. Exact cosine ranking gave:

| Dimensions | Base Recall@5 | Fine-tuned Recall@5 |
|---:|---:|---:|
| 384 | 33.2% | 51.1% |
| 256 | 31.6% | 50.3% |
| 128 | 30.0% | 49.0% |
| 64 | 22.8% | 45.4% |

At full width the paired gain was 17.9 percentage points (95% bootstrap
interval +15.8 to +19.9). See the [model study](https://github.com/marcusjihansson/learned-retrieval-policy/blob/v0.2.0/results/phase12b/README.md)
and [training code](https://github.com/marcusjihansson/learned-retrieval-policy/blob/v0.2.0/src/learned_retrieval_policy/finance/finetune.py).

## Limitations and attribution

Most benchmark questions omit the issuer. A similar row can come from the
wrong report. Check the company, dates, scale and units. Inputs beyond 512
tokens are truncated. Performance on other filings, languages and production
traffic has not been established. This encoder cannot verify a claim or give
financial advice.

The base model and this fine-tune use the MIT license. The upstream
[FlagEmbedding license](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE)
is included. Training and evaluation used [TAT-QA, Zhu et al., ACL 2021](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data was
reformatted into passages and training triplets. No dataset files are bundled.

`model.safetensors` SHA-256: `0a49be6fb0ff228472678d54fc3a7de3538ec3a8c314db5943d38b5fc618dba0`
