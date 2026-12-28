# Training a financial retriever with hard negatives

The first [development benchmark](../results/phase12a/README.md) exposed a practical problem: at rank three, generic dense search recovered 29.1% of the evidence and BM25 recovered 34.6%. We tested whether supervision from the financial tables and paragraphs could close that gap.

## Constructing the training examples

The [training pipeline](../src/learned_retrieval_policy/finance/finetune.py) creates 17,643 question–passage pairs from TAT-QA train. For each positive it mines a plausible alternative from the base encoder's ranked training passages. It always excludes the question's own context. The first pass also excludes duplicate positives and passages containing answer strings of at least four characters, except four-digit years. A similarity cutoff reduces the chance of treating an equivalent passage as a negative. If no candidate qualifies, the miner tries lower ranks and relaxes these filters.

The model starts from BGE-small. A multiple-negatives ranking objective trains at widths 384, 256, 128 and 64 through Matryoshka loss. This gives a CPU search implementation the option of scanning short prefixes before rescoring candidates at full width.

## Which change helped?

We fixed a [two-by-two grid](../src/learned_retrieval_policy/experiments/protocol-12b.json) and ran three seeds per cell on [Modal L4](../modal_finetune.py). Each fit used two epochs, BF16 and batches of 64. Mean dev Recall@5 on 1,668 questions selected the configuration.

| Learning rate | In-batch negatives | With mined negatives |
|---|---:|---:|
| 2e-5 | 42.1% | 47.6% |
| 5e-5 | 44.7% | **50.5%** |

Mining helped at both learning rates. We kept the grid fixed when its highest learning rate won. On 1,663 test questions, all three selected fits reached 51.1–51.3% Recall@5 versus 33.2% for the base model. The first 64 dimensions alone reached 45.4% for seed 0.

The [model card](../results/phase12b/README.md) records the data, settings, costs and uncertainty. The [reproduction guide](../REPRODUCING.md) includes the paid GPU commands. The [CPU study](native-retrieval-case-study.md) then tested whether shorter vectors reduced latency under a fixed recall tolerance.
