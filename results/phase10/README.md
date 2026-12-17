# Phase 10: GEPA prompt optimization

**Result (2026-12-18, protocol v4): the GEPA instructions passed the preregistered test gate.** On the 300 held-out test questions, averaged over three independent draws per arm, F1 rose from 44.4% to 49.0%: **+4.6 points [95% CI +1.6, +7.6]**. Exact match rose +3.7 [+0.8, +6.7], and the share of answers given rose from 54.3% to 60.7%. Cited support fell 1.3 points, within the 2-point limit. The candidate uses 40% more tokens and costs 25% more per question.

The path there had two protocols. Under v3, a single dev run per arm selected the baseline. Diagnostics then showed that identical prompts change about one outcome in seven between runs, so v4 was frozen (commit `050a75b`) before any test call. It fixed GEPA's own candidate and required three draws per arm. Both records are kept below.

## Test result (protocol v4)

| Arm, mean of 3 draws | EM | F1 | Answered | Cited support | Tokens / run | USD / run |
|---|---:|---:|---:|---:|---:|---:|
| Baseline instructions | 38.9% | 44.4% | 54.3% | 97.4% | 437,503 | 0.077 |
| GEPA instructions ([file](instructions.json), sha `735d585f`) | **42.6%** | **49.0%** | **60.7%** | 96.2% | 610,911 | 0.097 |

Gate: F1 interval above zero (+0.016 to +0.076) ✓; cited support drop 0.013 ≤ 0.02 ✓. Paired by question after averaging each question over its draws; 10,000 bootstrap resamples. [Comparison](test-comparison.json).

| Family (150 each) | ΔF1 | ΔEM | ΔAnswered |
|---|---:|---:|---:|
| Bridge | +3.7 | +2.0 | +7.1 |
| Comparison | +5.5 | +5.3 | +5.6 |

**Caveat: the effect varies a lot between draws.** Paired per draw, ΔF1 was +0.008 [−0.037, +0.053], +0.033 [−0.010, +0.078] and +0.096 [+0.052, +0.141] ([draw 0](test-comparison-draw0.json), [1](test-comparison-draw1.json), [2](test-comparison-draw2.json)). Every draw favoured the candidate, but only the last on its own excludes zero. The candidate's F1 across draws ranged 46.4–52.6%; the baseline's ranged 43.0–45.6%. In each arm, 21–23% of questions changed F1 between draws. The draws ran in sequence, so changes in which OpenRouter providers served Gemma over time may also differ between draws. The preregistered interval accounts for question sampling of draw-averaged scores. With three draws it cannot fully capture variation between runs. Read the result as "a gain of a few F1 points, probably real, size uncertain", not as a precise +4.6.

Per-run reports: baseline [0](test-baseline-0.md) [1](test-baseline-1.md) [2](test-baseline-2.md), candidate [0](test-candidate-0.md) [1](test-candidate-1.md) [2](test-candidate-2.md).

## Optimization

[GEPA](gepa-report.json) (DSPy 3.5.0) rewrote the `DecomposeQuery` and `GroundedAnswer` instructions of the always-stop path on a Modal CPU container: 450 training and 150 validation questions from HotpotQA train shard 0 (disjoint from `hotpot-v2`), 2,092 metric calls, 12 candidates, reflection by `deepseek/deepseek-v4-flash-0731`. Validation F1 rose from 50.0% (baseline) to 59.2% (candidate 8, [instructions](instructions.json)). Reported OpenRouter cost $0.40 ($0.54 including reservations for unpriced failures); reflection was $0.03 of that.

## Superseded: selection on dev (protocol v3, real controller)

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

These diagnostics motivated [protocol v4](../../src/learned_retrieval_policy/experiments/protocol-v4.json).

Total Phase 10 OpenRouter spend: about $1.23 reported (DSPy 3.5 parity $0.07, smoke $0.01, GEPA $0.40, dev selection $0.09, diagnostics $0.14, test $0.52), of a $12 budget.
