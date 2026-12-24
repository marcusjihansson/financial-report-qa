# Phase 12b: finance embedding fine-tune · model card and test result

**Result (2026-12-18, protocol [finance-12b](../../src/learned_retrieval_policy/experiments/protocol-12b.json)): the fine-tuned embedder passed the preregistered gate.** On the 1,663 TAT-QA test questions, retrieving from the pooled 15,910-chunk corpus, recall@5 rose from **33.2% to 51.1–51.3%** for all three seeds: **+17.9 to +18.1 points**, with each 95% CI about [+0.16, +0.20]. Total GPU cost on Modal L4: about **$1.07**.

## Model

| | |
|---|---|
| Base | `BAAI/bge-small-en-v1.5` (33M parameters, MIT), revision `5c38ec7c` |
| Objective | MultipleNegativesRanking inside MatryoshkaLoss (dims 384/256/128/64), one mined hard negative per row |
| Data | 17,643 (question, gold chunk) rows from TAT-QA train (CC BY 4.0) only, [hash in protocol](../../src/learned_retrieval_policy/experiments/protocol-12b.json) |
| Hard negatives | base-model top-ranked train chunks, never from the question's own context or containing its answer; below 0.95 × the positive's score, else from base ranks 20–70 |
| Training | 2 epochs, batch 64 without duplicate texts, lr 5e-5, 10% warmup, bf16, ≈ 7 min per seed on one L4 |
| Selected on | dev recall@5, mean of 3 seeds, from a grid of lr {2e-5, 5e-5} × {mined, in-batch-only} negatives ([selection](selection.json)) |
| Weights | [Public seed 0](https://huggingface.co/marcusfridjohansson/bge-small-finance-matryoshka/tree/af929b1b78bfd9b998adb1f812cadc4bf36a8792) · [independent training workflow](../../REPRODUCING.md#independent-finance-retraining). All three original fits were saved in the training workspace. |

## Development selection (1,668 dev questions)

| Grid cell | Dev recall@5 (mean of 3 seeds) |
|---|---:|
| Base | 33.6% |
| lr 2e-5, in-batch negatives only | 42.1% |
| lr 5e-5, in-batch negatives only | 44.7% |
| lr 2e-5, mined negatives | 47.6% |
| **lr 5e-5, mined negatives** | **50.5%** |

Mined hard negatives added 3–5 points over in-batch negatives alone at both learning rates. Seeds agree within 0.5 points. The selected learning rate is the grid maximum, so a higher rate might do better; the grid was fixed in advance and was not extended.

## Test result (1,663 questions, scored once)

| Model | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Right context@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | | 35.5% | 39.8% | 46.6% | | |
| Base dense | 17.6% | 28.8% | 33.2% | 39.7% | 53.3% | 29.3% |
| Base dense + BM25 (RRF) | | 37.5% | 42.9% | 50.4% | | |
| Fine-tuned, seed 0 | 30.0% | 44.7% | **51.1%** | 59.8% | 71.1% | 46.3% |
| Fine-tuned, seed 1 | 29.8% | 45.1% | **51.1%** | 60.5% | 71.5% | 46.4% |
| Fine-tuned, seed 2 | 28.7% | 44.7% | **51.3%** | 59.9% | 71.1% | 45.7% |
| Fine-tuned (seed 0) + BM25 (RRF) | | 45.0% | 51.0% | 59.4% | | |

Paired ΔRecall@5 against the base, 95% bootstrap CI ([full report](test.json)):

| View | n | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| **All test questions (gate)** | 1,663 | +0.179 [+0.158, +0.199] | +0.179 [+0.159, +0.200] | +0.181 [+0.160, +0.200] |
| Questions identifying their report | 152 | +0.091 [+0.041, +0.143] | +0.095 [+0.043, +0.148] | +0.080 [+0.029, +0.133] |
| Excluding train overlap | 1,573 | +0.183 [+0.162, +0.204] | +0.183 [+0.161, +0.204] | +0.186 [+0.164, +0.207] |

- **The gain is not memorization.** Excluding the 90 test questions whose text repeats a train question, or whose table also appears in train, leaves the gain unchanged (+18.3 to +18.6).
- **Questions that identify their report gain less (+8 to +10 points)** because the base already finds 74.9% of them; the fine-tuned model reaches 83–84%. Most of the gain is on generic questions: the model learned to rank the right kind of table or paragraph for a line item, which is what the [Phase 12a analysis](../phase12a/README.md) predicted.
- **BM25 no longer helps.** Fusion lifted the base model by 9.7 points but adds nothing to the fine-tuned one. The vocabulary gap that let BM25 beat the base embedder is closed.

## Matryoshka truncation (recall@5, seed 0)

| Dimensions | Base (truncated) | Fine-tuned | Index size vs 384-d |
|---:|---:|---:|---:|
| 384 | 33.2% | 51.1% | 1× |
| 256 | 31.6% | 50.3% | 0.67× |
| 128 | 30.0% | 49.0% | 0.33× |
| 64 | 22.8% | 45.4% | 0.17× |

The fine-tuned model at 64 dimensions beats the base model at its full 384. Phase N builds on this: quantized, truncated vectors with exact rescoring.

## Limits

TAT-QA questions were written beside their context; in a pooled corpus most do not say which company they mean. The corpus covers 2,756 report excerpts. A [separate answer evaluation](../finance/README.md) compared both embedders.

Cost: GPU 77 min for the dev grid plus 3 min for test scoring at the L4 list price, about $1.07. Test-question specificity labels (Gemma, made before scoring): about $0.20.
