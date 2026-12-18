# Finance answer path · end-to-end test result

**Result (2026-12-18, protocol [finance-answer-v1](../../src/learned_retrieval_policy/experiments/protocol-finance.json)): the Phase 12b fine-tuned embedder passed the end-to-end gate.** On 300 TAT-QA test questions over the pooled 15,910-chunk corpus, with the same answer program and three fresh draws per arm, answer F1 rose from **27.1% to 40.3%: +13.1 points [+8.9, +17.5]**. With perfect retrieval (the question's own context) the same program reaches 74.1%.

## The answer program

The Phase 10 HotpotQA program rejected about half of TAT-QA questions because it requires exactly two facts ([Phase 12a](../phase12a/README.md)). The finance path ([`finance/answer.py`](../../src/learned_retrieval_policy/finance/answer.py)) replaces it:

1. **Plan:** 1–3 requirements and an answer kind (span, multi-span, count, arithmetic).
2. **Answer** over the top five chunks. Evidence is either a table cell (passage, row, cell text) or a verbatim quote. For arithmetic, the model writes an expression over evidence ids, such as `(e1 - e2) / e2 * 100`, and never a number.
3. **Code checks:**
   - each cell exists in the cited row;
   - each quote is verbatim;
   - every requirement is covered;
   - span answers appear in the evidence or its header rows;
   - a closed parser (`+ − × ÷`, parentheses, evidence ids) computes the arithmetic.

   Every number in an answer is computed from cited cells.
4. **Verifier:** the model judges only whether the evidence is the right line item, period and context.

On 100 dev questions with own-context passages, the HotpotQA program scored 27.7% F1 ([Phase 12a](../phase12a/README.md)) and this program scored 67.1% on its first full run.

## Test result (300 questions, 3 draws per arm, scored once)

| Arm | F1 | EM | Answered | F1 when answered | Answers from another report | Gold chunk in top 5 |
|---|---:|---:|---:|---:|---:|---:|
| Base embedder | 27.1% | 22.6% | 62.1% | 43.7% | 56.0% | 38.3% |
| **Fine-tuned embedder** | **40.3%** | 33.3% | 73.2% | 55.0% | 41.3% | 59.7% |
| *Own context (ceiling)* | *74.1%* | *65.9%* | *87.1%* | *85.1%* | *0%* | *99.3%* |

Gate: per-question F1 averaged over draws, fine-tuned minus base, paired bootstrap: **+0.131 [+0.089, +0.175]** ✓ ([report](test-report.json), [gate](test-gate.json)). Every draw agreed: fine-tuned 39.1–41.4%, base 26.2–27.7%.

| View | n | Base F1 | Fine-tuned F1 | Δ [95% CI] |
|---|---:|---:|---:|---:|
| Questions naming their report | 22 | 57.1% | 57.1% | +0.000 [−0.136, +0.152] |
| Generic questions | 278 | 24.8% | 38.9% | +0.142 [+0.098, +0.187] |
| Arithmetic | 131 | 20.6% | 37.9% | +0.173 [+0.107, +0.242] |
| Span | 122 | 35.1% | 42.9% | +0.078 [+0.012, +0.146] |
| Multi-span | 40 | 29.1% | 42.9% | +0.138 [+0.046, +0.244] |

The gain comes from generic questions, where the fine-tuned retriever more often surfaces the intended table. On the 22 questions that name their report, both embedders tie; too few to conclude anything.

## Caveats

- **The effect size is uncertain.** On 100 dev questions the same comparison gave only +2.5 to +3.2 F1, with intervals including zero ([hand-written](dev-hand.json), [GEPA](dev-gepa.json)). Yet retrieval improved by a similar amount on both splits: gold in the top five rose about 22 points on dev and 21 on test. Read the result as "fine-tuned retrieval clearly helps; somewhere between a few points and about thirteen", not as a precise +13.
- **Wrong-report answers remain the main failure.** 41% of the fine-tuned arm's answers cite another company's report. Most TAT-QA questions do not name their company, so a correct-looking table from the wrong report passes every check. Only a corpus with company metadata, or questions that name the company, can fix this.
- The 74.1% own-context ceiling shows the answer program itself is no longer the bottleneck.

## Prompt optimization (dev selection only)

GEPA ran on 450 TAT-QA train questions, with 150 more for validation, using base-embedder passages ($0.40 on Modal CPU; [report](gepa-report.json)). Validation F1 rose from 23.7% to 25.3%, with only the planner instructions changed. The [frozen rule](../../src/learned_retrieval_policy/experiments/protocol-finance.json) adopted them because pooled dev F1 rose by 0.016 (threshold 0.01). Per-arm intervals included zero ([selection](selection.json)). The adopted planner text also describes outputs the planner does not produce; the code ignores them. Prompt optimization was not a test hypothesis.

## Cost

OpenRouter: $1.29 reported for all finance-path dev iteration, dev selection and test runs (one shared ledger), plus GEPA $0.40 and GEPA smoke runs $0.14. Total about $1.83 against the $6 cap. Retrieval ran on a laptop CPU.
