# Historical audit: the v6 retrieval policy

## Where the labels came from

The training corpus combined labels derived from reference evidence chains with paired retrieval experiments. The evaluation used reference-chain labels. A row is a retrieval state, not an independent user or question. The split unit was a question family, identified by a stored question hash.

| Partition | Families | Stop | Retrieve | Rerank | Total |
|---|---:|---:|---:|---:|---:|
| Train | 62 | 1,426 | 32 | 62 | 1,520 |
| Calibration | 3 | 134 | 2 | 0 | 136 |
| Evaluation | 6 | 113 | 9 | 0 | 122 |

The original training and calibration files covered all 1,656 source rows exactly once. Pairwise checks found no shared row IDs, family hashes or identical compact or rich state strings across partitions. This checks exact matches, not all forms of semantic similarity. The redacted evaluation copy matched the full-text evaluation IDs and labels. It should not be used to reproduce inference: the model saw the full-text states.

## Why earlier results are not a leaderboard

The following history comes from archived experiment reports and decision records. Only the v6 metrics below were independently recalculated from predictions for this audit.

| Experiment | Observation | Consequence |
|---|---|---|
| Early v2/v3 family | The original 61-row benchmark overlapped training. A later 122-row version reused the benchmark name. | Identify the evaluation population by content and split history. Exclude the earlier headline scores. |
| v3.1 | A 127-row test mixed decision rounds. Of those rows, 104 were later-round states. The question-disjoint D3b test reported 36.25% accuracy versus a 33.33% majority. | A pooled score obscured the initial retrieval decision. |
| D3b / v5 | A model that fit the constructed benchmark scored 0/122 on the target states even with its native three-action input format. A separate positive control deliberately included the answer in its input. | Keep the control out of model comparisons. Test on the intended input distribution. |
| v6 | Rebuilt the training split around target-style states and held out question families. Evaluated three seeds with matched rendering. | Use this study for the deployment decision. |
| v6.1 | The follow-up label audit could not establish usable reranking targets under the proposed input representation. | No completed v6.1 training result. |

## Training record

The base model was [Laya Typed Decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions). The experiment used PyTorch and PEFT LoRA on 28 fused `Wqkv` projections, plus a trainable decision head. The input described five options; scoring masked `traverse` and `escalate`, leaving `stop`, `retrieve` and `rerank`. Changing the list of options in the input changes what the encoder sees, even when the allowed outputs are identical.

| Setting | Archived value |
|---|---|
| Device and schedule | NVIDIA T4, 12 epochs, batch 16, 2 accumulation steps |
| LoRA | Rank 16, learning rate 0.0002 |
| Head | Learning rate 0.0001 |
| Optimisation | AdamW, cosine schedule, weight decay 0.01 |
| Class weighting | Stop 0.3553, retrieve 8, rerank 8; no resampling |
| Calibration | One fitted scalar temperature per run |

These are historical settings, not an exact retraining recipe. The runtime used a trainer overlay. The precise source revision of that overlay and the base snapshot must be resolved before claiming training reproducibility.

## Independent checks

The local audit verified the dataset and split digests against the build manifest, checked the archived checkpoint files against their per-seed SHA-256 lists, and matched predictions to the full evaluation population by ID and reference label. It checked the three probabilities sum to one and that the predicted action has maximum probability. Recomputed metrics matched each original report to four decimal places.

The public [matrices](../src/learned_retrieval_policy/historical-v6.json) store raw counts, with actual rows and predicted columns ordered `stop`, `retrieve`, `rerank`. The CLI derives the always-stop baseline from the row totals and reports accuracy differences in percentage points. The correct baseline is 113/122 = 0.9262; an earlier planning note rounded it incorrectly to 0.9267.

The following **score-based diagnostics require private predictions**. They cannot be derived from confusion counts alone.

| Seed | Temperature | Top-label ECE (10 bins) | Retrieve ROC-AUC | Retrieval hits by family |
|---|---:|---:|---:|---:|
| 20260925 | 1.6253 | 0.0464 | 0.5182 | 2/2 and 0/7 |
| 20260926 | 1.2056 | 0.3159 | 0.3029 | 1/2 and 0/7 |
| 20260927 | 1.2438 | 0.0249 | 0.9705 | 2/2 and 0/7 |

ECE weights the absolute confidence–accuracy gap in each equal-width bin by its share of examples. ROC-AUC compares retrieval scores for positive and negative examples, assigning half credit to ties. A high AUC means good ordering; it does not mean retrieval won the three-way decision. A common positive temperature rescales logits without changing their order. The other seeds also ranked poorly, so a threshold change alone is not an established solution.

## Decision

The stronger criterion required median accuracy of at least 98.36% and a gain of at least five percentage points over majority. The lower bar required 95% accuracy, at least two points over majority and ECE below 0.295, with clean splits. Median accuracy was 93.44%. Even the highest run failed the lower accuracy bar.

The original protocol withheld formal class-level conclusions below 20 examples. Retrieval counts here are descriptive: seven of the nine positives came from one family, and all three seeds saw the same 122 examples. There is no independent evidence for rerank recall, realised cost savings or a production improvement.
