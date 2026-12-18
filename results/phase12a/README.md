# Phase 12a: finance data foundation · open-corpus TAT-QA

**Result (2026-12-18, protocol [finance-12a](../../src/learned_retrieval_policy/experiments/protocol-12a.json), dev only):** open-corpus TAT-QA leaves plenty of retrieval headroom for a finance embedding fine-tune. Dense BGE-small finds the gold evidence in its top 3 for **29.1%** of dev questions, below BM25 (34.6%). The Phase 10 prompts **did not transfer** to finance questions (−3.6 F1 [−7.8, +0.3]). The bigger limit is structural: the two-fact planner rejects about half the questions. The test split stays closed for the Phase 12b gate. API cost: $0.27.

## Benchmark

[TAT-QA](https://github.com/NExTplusplus/TAT-QA) (CC BY 4.0) pairs each question with one context from an annual report: a table and the paragraphs around it. Searching within one context is nearly trivial, so all contexts of train, dev and test are pooled into one corpus: **15,910 chunks** (2,756 tables, 13,154 paragraphs). Each question must find its own evidence among all of them. Gold chunks are the table when the answer comes from it, plus the annotated paragraphs; that gives 1.32 gold chunks per question. The data is fetched at a pinned commit and checked by SHA-256; none of it is committed.

## Retrieval baseline (1,668 dev questions)

| Method | Recall@1 | Recall@3 [95% CI] | Recall@10 | Right context@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 25.2% | 34.6% [32.4, 36.7] | 46.6% | 60.2% | 36.4% |
| Dense `bge-small-en-v1.5` | 20.0% | 29.1% [27.1, 31.2] | 41.7% | 53.7% | 31.0% |
| Dense + BGE query instruction | 20.9% | 30.6% [28.5, 32.7] | 42.8% | 55.5% | 32.1% |
| Hybrid (dense + BM25, RRF) | 25.4% | **37.0%** [34.9, 39.2] | 51.4% | 64.0% | 38.9% |
| *Dense, own context only (reference)* | 66.9% | 92.0% | 100% | 100% | 90.1% |

Recall@3 is far below the 95% "too easy" threshold, so the plan's [headroom gate](../../src/learned_retrieval_policy/experiments/protocol-12a.json) is met. Two findings shape Phase 12b:

- **BM25 beats the general-purpose embedder** on finance text, most clearly on questions answered from text (recall@3 64.9% vs 52.8%). Line-item vocabulary matters, and a domain fine-tune can learn it.
- **Many questions are ambiguous in a pooled corpus.** TAT-QA questions were written beside their context. "What was the change in the Total amount in 2019 from 2018?" fits hundreds of tables. Gemma labelled each dev question by whether it names something particular to one report ([labels](specificity.json); a hand check of 40 agreed on all 40). Only **7.6%** do.

| Recall@3 | Identifying (n=126) | Generic (n=1,542) |
|---|---:|---:|
| BM25 | 68.7% | 31.8% |
| Dense | 63.5% [56.3, 70.6] | 26.3% [24.3, 28.4] |
| Hybrid | 71.4% | 34.2% |
| Dense, own context only | 83.7% | 92.7% |

Even questions that identify their report leave about 20 points between dense and the own-context reference. On generic questions part of the gap is irreducible: no embedder can tell which company's "total revenue" was meant. Phase 12b should therefore report both subsets, and expect gains on generic questions to come from ranking the right kind of chunk (a table with the asked-for line item and years), not the right company.

Indexed BM25 costs 9 ms per query in Python over 15,910 chunks; dense scoring by NumPy matrix product costs 2.7 ms including query embedding. These are the reference numbers for Phase N.

## Phase 10 prompt transfer (150 dev questions, 3 draws per arm)

The always-stop program from Phase 10 answered TAT-QA questions using the dense top 3 within each question's own context, which isolates generation from open-corpus recall ([report](transfer.json)).

| Instructions | F1 | EM | Answered | F1 per draw |
|---|---:|---:|---:|---|
| Baseline | **27.7%** | 24.4% | 43.6% | 25.5, 28.8, 28.7 |
| GEPA (Phase 10) | 24.1% | 21.6% | 40.0% | 22.4, 24.1, 25.7 |

Paired ΔF1 −0.036 [−0.078, +0.003]; every draw favoured the baseline. The GEPA instructions were tuned on HotpotQA two-hop questions and do not help here. When either arm answers, it is usually right (baseline: EM 56%, F1 64% of answered runs). The loss comes from **the planner rejecting single-fact questions** as "not two facets": 49% of baseline runs and 53% of GEPA runs stop there, including 151 of 186 span-question runs. Arithmetic questions, which naturally combine two values, score best (F1 46%). A finance answer path needs a planner that accepts one-fact questions, plus a deterministic calculator over cited cells. That is Phase 12c's scope, not a prompt fix.

## Decisions for Phase 12b

- **Training data:** TAT-QA train gives 17,643 human-written (question, gold chunk) pairs from 2,201 contexts, disjoint from dev and test contexts. That is enough for a BGE-small contrastive fine-tune, so EDGAR synthetic queries are not needed (saving up to $5 and avoiding SEC access requirements).
- **Evaluation:** the pooled corpus and gold definition above; test once, reporting all questions, the identifying subset, and a robustness check excluding the 86 test questions whose text also appears in train.
- **Licence check:** FinQA is MIT-licensed (repository licence) and usable if needed; FinanceBench stays local-only.

Spend: specificity labels $0.075, transfer $0.20 (reported).
