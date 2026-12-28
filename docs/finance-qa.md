# When a valid citation is still wrong

The question “How much did revenue increase?” can be easy beside one table and ambiguous across thousands of reports. We pooled 15,910 TAT-QA passages and asked the system to locate its own evidence. Only 7.6% of development questions identified their report under the [specificity rubric](../results/phase12a/README.md).

## Two-minute walkthrough

![A fictional payments report with 2018 revenue of 8,740 and 2017 revenue of 6,320, both in thousands of dollars](finance-sample.png)

**Check the calculation.** In this [fictional example](../README.md#small-offline-walkthrough), the 2017 citation highlights 6,320. The 2018 cell contains 8,740. The difference is 2,420 **thousand** dollars, or $2.42 million. Swapping the operands would give the wrong sign with two valid citations.

**Check what happens when evidence is missing.** The **Missing year** example asks for 2035 bitcoin costs. The table has no 2035 column. The app withholds the answer and leaves the source visible so the reader can see why.

**Try a question without a company name.** In the [trained demo](../README.md#finance-demo), switch to **Local search** and enter “How much did revenue increase?” Compare the five passages. Which report did the question refer to? A similarity score alone cannot resolve that ambiguity. The trained demo uses TAT-QA and has [different example figures](../results/finance/demo.md) from the fictional screenshot.

## What goes into a number?

The guided walkthrough fixes the row selection. In the live system the [DSPy program](../src/learned_retrieval_policy/finance/answer.py) plans one to three requirements, extracts evidence and proposes an answer or calculation. Code checks passage IDs, row membership, quotation text and requirement coverage. A restricted parser evaluates expressions. A separate model call checks relevance. A missing year, an unsupported claim and a provider failure have distinct outcomes.

## Holding generation fixed

We compared three sources of context on the same 300 test questions, with three draws per arm. Dev selection fixed the planner before evaluation. The [paired analysis](../results/finance/README.md) measured a **13.1-point F1 gain** from swapping the base encoder for the trained encoder. The 95% interval was +8.9 to +17.5 points.

| Context source | Answer F1 | Answered | Wrong context among answered runs |
|---|---:|---:|---:|
| Base retrieval | 27.1% | 62.1% | 56.0% |
| Tuned retrieval | 40.3% | 73.2% | 41.3% |
| Question's own context | 74.1% | 87.1% | 0% |

These are FP32 retrieval results. The [accelerated service](native-retrieval-case-study.md) was checked separately. The [scorer](../src/learned_retrieval_policy/finance/transfer.py) compares numeric values rounded to two decimals and omits the official scale term. A reader still needs to check units.

## What would justify a pilot?

Of [900 runs with tuned retrieval](../results/finance/test-report.json), 659 returned an answer. In 272 of those, the cited context IDs differed from the single expected context. [This check](../src/learned_retrieval_policy/finance/endtoend.py) catches mixed sources too. It cannot establish that every mismatch involves a different issuer.

For an analyst reviewing a particular filing, start with the report they already have open. Compare unrestricted retrieval against search within that filing on new reports. If the filing is ambiguous, ask the analyst to choose one. Measure correct, supported answers per request alongside wrong-report answers, abstentions and time to verify a figure. A system can reduce errors by refusing more questions, so review those measures together.
