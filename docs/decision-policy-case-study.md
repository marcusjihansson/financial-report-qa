# Case study: a learned retrieval decision policy, considered, built, measured, not adopted

**Question.** After the first search, should a retrieval-augmented assistant stop and answer, search again, or rerank? A learned policy could save searches when evidence is sufficient and recover answers when it is not.

**Conclusion.** On these pipelines, no: always stopping after the first dense search was the best policy we could find or train. Two independent studies reached the same answer: a private Laya study with rule-derived labels, and a public study with outcome-derived labels and a measured ceiling. The track is closed. The hypothesis was tested and rejected with a sound method, not refuted by a flaw in the method.

## Evidence, in order

| Step | What it tested | Result |
|---|---|---|
| Laya v6 ([audit](study.md)) | Fine-tuned 421M Transformer + LoRA, 3 seeds, held-out question families | 91.8–94.3% accuracy vs 92.6% always-stop; at most 2 of 9 retrieve cases found. Labels mostly rule-derived; no outcome-derived rerank label existed. |
| Phase 7b ([report](../results/phase7b/test-top_k/report.md)) | Do adaptive policies improve answers? 300 preregistered HotpotQA test questions | Always-stop F1 45.3%. Fixed-depth, heuristic and Transformer lost 4.7–5.4 F1 points; every 95% CI excludes zero. |
| Phase 8 ([dataset card](../results/phase8/README.md)) | What is the most any first decision could gain? Every action actually executed on 580 train/dev states | Hindsight oracle: +8.0 F1 on dev, +2.5 on train. Only 18 of 501 training states (3.6%) rewarded an action other than stop. |
| Phase 9 ([model card](../results/phase9/README.md)) | Can a model trained on those outcomes find the rare wins? LR, gradient-boosted trees, Transformer, Transformer + LoRA; 5 seeds; regret-weighted loss | Best model tied always-stop; 0 of 8 dev opportunities captured across 20 fits. 13.9 s on a laptop CPU. |

## What made the conclusion stronger than the Laya result

- **Outcome labels, not rules.** Every Phase 8 label comes from running stop, retrieve and rerank from the same state and scoring the answers.
- **A measured ceiling.** The oracle bounds what any first-decision policy can gain. The headroom is real on dev but rare and not predictable from pre-decision evidence features.
- **Preregistration and isolation.** The test protocol was committed before the test split ran. Training, development and test questions are disjoint by ID, question text and passage titles, checked in code.
- **End-to-end metric.** Policies were judged by answer F1 and search cost, not by agreement with a label.

## What was deliberately not done

- **Phase 9 test replay.** No candidate beat always-stop on development data, so the protocol had nothing to promote.
- **More labels.** With 3–4% of states rewarding a change, a few hundred more rows would not change the conclusion; the Laya project's own power analysis needed roughly 40 new question families just to measure retrieval.
- **Contextual bandits (planned Phase 13).** Gated on oracle headroom that a learned model could reach; it was not.

## Limits

The result holds for dense BGE-small retrieval over HotpotQA-style two-passage questions, a three-passage context, Gemma 4 31B generation and first-decision policies. It does not show that adaptive retrieval cannot help on corpora where the first search misses evidence more often, or for multi-step policies.

## What it changed

Phase 7b's failure analysis showed where quality is actually lost: always-stop abstains on 46% of test questions, mostly in generation and verification, while 85.5% of supporting passages were already in the retrieved pool. The next phases follow the cost curve, cheapest intervention on the largest gap first:

1. **Phase 10:** DSPy GEPA optimization of the answer and planning prompts. It cost about $1.20 in API calls and raised test F1 by 4.6 points [+1.6, +7.6] under a preregistered three-draw protocol. That is roughly the gain the decision policies were hoping to find, from the cheaper intervention ([results](../results/phase10/README.md)).
2. **Phase 12b:** fine-tuning a finance embedding model, where contrastive training has plenty of positive examples (GPU cost).
3. **Phase N:** native C++ retrieval kernels for quantized, truncated embeddings, built only where profiling shows a bottleneck.
