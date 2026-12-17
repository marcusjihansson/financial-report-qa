# Phase 10: GEPA prompt optimization · selection record

**Status (2026-12-18): under protocol v3 the baseline instructions were selected on dev. No optimized set was run on test.** Diagnostics after selection show that single-run dev comparisons cannot resolve an effect of this size; see below.

## Optimization

[GEPA](gepa-report.json) (DSPy 3.5.0) rewrote the `DecomposeQuery` and `GroundedAnswer` instructions of the always-stop path on a Modal CPU container: 450 training and 150 validation questions from HotpotQA train shard 0 (disjoint from `hotpot-v2`), 2,092 metric calls, 12 candidates, reflection by `deepseek/deepseek-v4-flash-0731`. Validation F1 rose from 50.0% (baseline) to 59.2% (candidate 8, [instructions](instructions.json)). Reported OpenRouter cost $0.40 ($0.54 including reservations for unpriced failures); reflection was $0.03 of that.

## Selection on dev (protocol v3, real controller)

| Instruction set | Dev F1 | Paired ΔF1 vs baseline [95% CI] | Answered | Cited support |
|---|---:|---:|---:|---:|
| Baseline | **46.0%** | — | 52% | 96.2% |
| GEPA, `GroundedAnswer` only | 42.3% | −0.037 [−0.113, +0.041] | 50% | 94.0% |
| GEPA, both | 45.0% | −0.010 [−0.080, +0.060] | 55% | 91.8% |

The protocol selects the highest dev F1, so the baseline was selected. Reports: [baseline](dev-baseline.md), [answer only](dev-answer.md), [both](dev-full.md), paired comparisons [answer](dev-compare-answer.json) and [both](dev-compare-full.json).

## Diagnostics after selection

These ran after the selection was fixed and cannot change it.

| Comparison, fresh provider calls | Baseline | GEPA candidate 8 | Paired Δ [95% CI] |
|---|---:|---:|---:|
| Dev, GEPA program | 43.1% | 49.5% | +0.064 [+0.006, +0.126] |
| Validation, rescored | 50.7% | 57.6% | +0.069 [+0.007, +0.134] |

The GEPA program and the controller run the same path: precomputed passages match on 94/94 dev questions that reach search, and disagreements go both ways. Executing **identical prompts twice changed the outcome on 14 (baseline) and 13 (GEPA) of 100 dev questions**: quote mismatches, verifier rejections and parse failures appear in either run. Temperature 0 is not deterministic across the roughly ten OpenRouter providers serving Gemma 4 31B. A single 100-question run therefore moves by several F1 points, about the size of the effect being measured, and paired bootstrap intervals only reflect question sampling, not this generation noise. The validation gain shrank from +9.2 to +6.9 points on rescoring, consistent with selecting the best of 12 candidates on the same questions.

Total Phase 10 OpenRouter spend so far: about $0.71 reported (DSPy 3.5 parity $0.07, smoke $0.01, GEPA $0.40, dev selection $0.09, diagnostics $0.14).
