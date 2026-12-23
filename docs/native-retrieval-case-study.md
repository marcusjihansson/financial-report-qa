# CPU retrieval for financial reports

The [finance fine-tune](../results/phase12b/README.md) made the first 128
components of a 384-dimensional embedding useful for search. Could a CPU
scan just those components, then use the remaining information only for
the most promising passages?

**Decision:** for the pooled finance corpus, search 128-dimensional INT8
vectors, retain 25 candidates and rescore them in FP32 at full width.
On a Ryzen AI 9 365, median search at 100,000 synthetic rows was **8.24–8.90×
faster** than optimized NumPy across two paired sessions. On 1,663 TAT-QA
test questions, Recall@5 fell **0.27 percentage points**, within the
predeclared one-point tolerance. [Results and reproduction instructions](../results/phaseN/README.md).

## What was expensive?

At 100k rows, sorting every score took the initial search to 9.20 ms. Keeping
a contiguous matrix and selecting only the winners brought that to 4.07 ms.
An isolated dot product still took 3.34 ms. Gathering and rescoring 100 rows
took 0.029 ms. That gap made a short, cheap first pass worth testing.

A C++17 scan with a bounded heap matched all 1,152 ordered comparisons but
took 19.42 ms at 100k against NumPy's 4.34 ms in the same session. It became
the correctness reference. The [SIMD kernels](../native/src/dense.cpp) use
function-specific instruction sets and runtime feature checks. The
[Cython boundary](../native/retrieval.pyx) borrows typed contiguous buffers,
validates their shapes and releases the GIL for the scan.

## Where compression helps

For each normalized prefix, scale its largest absolute component to 127
and round to signed bytes. VNNI multiplies unsigned by signed bytes. Adding
128 to each document component therefore adds `128 × sum(query)` to the
dot product. Subtract that offset in INT32, apply the stored inverse norm,
and keep the best 25 positions. The query norm is common to all candidates.
Sort the positions into corpus order before full-width rescoring so tied
scores follow the same rule as the reference.

At one million rows the first pass reads 132 MB of codes and scales instead
of scanning 1,536 MB of FP32 vectors. The service still needs those FP32
vectors for rescoring: total vector storage rises to **1,668 MB**. The design
trades additional resident storage for less data read per search.

## Why this configuration?

The [development grid](../results/phaseN/cascade-quality.json) covered
60 combinations. The deployment corpus has 15,910 passages. With that corpus
in mind, I prioritized dev Recall@5 among the qualifying N5 finalists and
checked concurrent throughput. Those priorities were set after dev analysis.

| Finalist | Dev Recall@5 | 15,910 p95 | Four-worker queries/s | 100k median |
|---|---:|---:|---:|---:|
| NumPy FP32 | 50.68% | 1.827 ms | 3,335 | 6.831 ms |
| INT8 × 128 → 25 | 50.92% | 0.339 ms | 15,352 | 0.829 ms |
| INT8 × 64 → 50 | 50.72% | 0.277 ms | 14,036 | 0.677 ms |
| FAISS HNSW, efSearch 200 | 50.41% | 0.560 ms | 13,258 | 0.279 ms |

These are [search-only measurements](../results/phaseN/faiss-200.json).
FAISS HNSW deserves another look if the corpus grows; synthetic rows tell
us nothing about its recall on a larger real collection. The [pgvector
comparison](../results/phaseN/pgvector.json) includes a database round trip.
The [lexical comparison](../results/phaseN/lexical.json) found no reliable
gain from fusion, so the service avoids a second index and native RRF code.

## What passed, and what remains uncertain?

The [selection](../results/phaseN/selection.json) was committed before the
single Phase N test run. The shortlist retained 96.25% of FP32's top five.
Recall@5 changed from 51.06% to 50.79% (paired 95% CI for the difference:
−0.66 to +0.12 points). The lower bound cleared the −1.00 point floor.
Earlier finance experiments had used this split, so independent validation
on new reports remains useful.

The application selects the measured VNNI path only for the tuned finance
snapshot. Other CPUs use exact NumPy. Query encoding alone took 12.53 ms
at the median in N1. A user should expect a much smaller improvement in
total request time than the search ratios suggest. Neither the benchmark
nor the [search endpoint](../REPRODUCING.md#finance-search) evaluates answer F1.
