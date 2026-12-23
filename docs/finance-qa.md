# When a valid citation is still wrong

The question “How much did revenue increase?” can be easy beside one table and ambiguous across thousands of reports. We pooled 15,910 TAT-QA passages and asked the system to locate its own evidence. Only 7.6% of development questions identified their report under the [specificity rubric](../results/phase12a/README.md).

## What goes into a number?

In the [fictional walkthrough](../README.md#finance-demo), revenue rises from 6,320 to 8,740 in thousands of dollars. The application locates both year columns, checks the cited cells and evaluates `e1 - e2` as 2,420. Swapping the operands would give the wrong sign with two valid citations. The UI shows the expression and the row so the reader can check both.

The guided walkthrough fixes the row selection. In the live system the [DSPy program](../src/learned_retrieval_policy/finance/answer.py) plans one to three requirements, extracts evidence and proposes an answer or calculation. Code checks passage IDs, row membership, quotation text and requirement coverage. A restricted parser evaluates expressions. A separate model call checks relevance. A missing year, an unsupported claim and a provider failure have distinct outcomes.

## Holding generation fixed

We compared three sources of context on the same 300 test questions, with three draws per arm. Dev selection fixed the planner before evaluation. The [paired analysis](../results/finance/README.md) measured a **13.1-point F1 gain** from swapping the base encoder for the trained encoder. The 95% interval was +8.9 to +17.5 points.

| Context source | Answer F1 | Answered | Wrong context among answered runs |
|---|---:|---:|---:|
| Base retrieval | 27.1% | 62.1% | 56.0% |
| Tuned retrieval | 40.3% | 73.2% | 41.3% |
| Question's own context | 74.1% | 85.1% | 0% |

These are FP32 retrieval results. The [accelerated service](native-retrieval-case-study.md) was checked separately. For a product with known issuer and filing metadata, the next experiment would constrain retrieval by report and period, then measure both answer quality and abstentions on ambiguous questions.
