# Phase N — CPU retrieval

**[N7 result](#n7--retrieval-gate):** INT8 × 128 with 25 candidates rescored
in FP32 passed the retrieval gates. [N8](#n8--finance-service) enables it on
supported CPUs for the configured finance endpoint, with exact NumPy fallback.

## N1 — exact NumPy retrieval baseline

The [protocol](../../src/learned_retrieval_policy/experiments/protocol-native.json)
was committed in `310f138` before profiling. We used the Phase 12b seed-0 model and
the first 128 TAT-QA dev questions by SHA-256 of UID. No test questions were scored.

## Single-query search

Milliseconds per query on a Ryzen AI 9 365, one OpenBLAS thread, 384 normalized FP32
dimensions. Both methods return the same ordered top five on all 1,152 paired timings
(128 queries × 3 passes × 3 sizes). Only the first row uses the real TAT-QA corpus.

| Vectors | Full sort p50 | Partial top-k p50 | Partial p95 | Partial p99 | Median speedup |
|---:|---:|---:|---:|---:|---:|
| 15,910 | 1.330 | 0.711 | 0.856 | 0.911 | 1.87× |
| 100,000 synthetic | 9.203 | 4.071 | 4.405 | 4.661 | 2.26× |
| 1,000,000 synthetic | 106.774 | 36.841 | 41.455 | 43.123 | 2.90× |

[Raw results](baseline.json) include input hashes, throughput, build times, matrix bytes
and process high-water RSS (including workload generation and file mappings). Synthetic
vectors are sampled with replacement from real vectors, perturbed and renormalized.
They measure scaling only.

The existing finance path already retains its matrix during a run. The new
[NumPy index](../../src/learned_retrieval_policy/search/index.py) partitions scores
and sorts only the winners, resolving cutoff ties by corpus order. The original
finance path and general store remain unchanged through the benchmark phase.

## Where the time goes

| Median ms, measured separately | 15,910 | 100k | 1M |
|---|---:|---:|---:|
| Dot products | 0.538 | 3.336 | 33.209 |
| Full stable sort | 0.737 | 5.849 | 73.941 |
| Partial selection | 0.118 | 0.714 | 4.114 |
| Gather and rescore 100 FP32 candidates | 0.026 | 0.029 | 0.046 |

These are separate measurements; their medians need not sum to total latency.
Rescoring uses the exact top 100 as a stand-in for a future shortlist. Its timing
excludes candidate generation. The general in-memory store's `np.stack` pattern
alone took 4.484 ms at 15,910 rows. That cost is absent from both finance timings.

Single-query encoding took 12.531 ms median on CPU. At the demo size that dominates
the optimized search. At 100k and 1M, scanning the matrix dominates **search**.
The 100k dot product alone exceeds the provisional 2.036 ms target for a 2× speedup.
Prioritize reducing bytes scanned, then measure full-precision rescoring. Rerun
the NumPy comparison alongside native candidates before making a deployment decision.

## Reproduce from the repository root (Linux)

Use the [seed-0 model](../phase12b/README.md) directory at `runs/finance/tuned-s0`.
Preparation uses the pinned TAT-QA files and reuses the local finance vector cache
if present. The scaling stage uses a temporary file of up to 1.536 GB.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --extra finetune --extra outcomes --extra dspy python benchmarks/retrieval.py --prepare
uv run --locked --extra outcomes python benchmarks/retrieval.py
```

Default output: `runs/native/baseline.json`. No paid API or GPU is required.

## N2 — scalar C++17 reference

The [scalar scan](../../native/src/dense.cpp) computes each FP32 dot product in
column order and retains the best `k` positions in a bounded heap. This uses O(k)
scratch space per query, independent of corpus size. Equal scores favor the earlier
corpus position. The [Cython binding](../../native/retrieval.pyx) borrows contiguous
FP32 buffers and releases the GIL during the scan. `DenseIndex` owns an immutable
matrix snapshot. Callers must keep the query unchanged during search.

The scalar backend agreed with optimized NumPy on the **ordered top five in 1,152
of 1,152 comparisons**. This covers 128 dev queries repeated three times at each
size. Floating-point reduction order can still affect near ties on other inputs.

| Vectors | NumPy p50 ms | Scalar p50 ms | NumPy p95 ms | Scalar p95 ms |
|---|---:|---:|---:|---:|
| 15,910 | 1.129 | 4.436 | 1.407 | 4.506 |
| 100,000 synthetic | 4.344 | 19.422 | 9.562 | 19.556 |
| 1,000,000 synthetic | 39.242 | 195.492 | 44.068 | 198.034 |

[Paired timings](scalar.json) use the same inputs as N1. Eight warm-up queries
precede three passes with alternating backend order. Each call includes validation,
scanning and selection. Encoding metadata comes from N1 preparation. NumPy was
remeasured alongside C++; its timing varied from N1, especially p95 at 100k.

**Decision:** keep NumPy as the default. Scalar search misses both latency gates.
Its sequential accumulation provides a correctness reference for N3 SIMD work.
No test split or retrieval quality gate was used in N2.

### Reproduce N2

After N1 preparation, with the same thread settings, from the repository root:

```sh
uv run --locked --extra native python scripts/build_native.py
uv run --locked --extra native python -m unittest tests.test_native_retrieval tests.test_dense_index
uv run --locked --extra native --extra outcomes python benchmarks/retrieval.py --scalar
```

The extension was built in place with GCC 16.2.1, Cython 3.3.2 and
`-O3 -std=c++17 -ffp-contract=off`. `index.search(query, backend="scalar")`
requires it; `backend="auto"` permits fallback to NumPy if unavailable.
The benchmark explicitly requests scalar so a missing build fails visibly.

Standalone C++ memory and undefined-behavior checks:

```sh
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer -Inative/include \
  native/src/dense.cpp native/tests/scalar.cpp -o build/scalar-sanitized
build/scalar-sanitized
```

## N3 — SIMD and INT8 at 384 dimensions

`DenseIndex.search(..., backend="auto")` checks CPU support and selects AVX-512F,
AVX2 with FMA, or scalar C++. `Int8Index` selects AVX-512 VNNI or scalar C++.
Both auto paths use NumPy when the extension is absent. Explicit native requests
fail if unavailable. Only the SIMD functions use ISA-specific compiler targets.
The [heap](../../native/include/topk.hpp) and tie rule are shared across scans.

For each document and query, divide by the largest absolute component, multiply
by 127 and round to the nearest integer (ties to even). Rank by cosine between
the resulting codes. Each document stores 384 bytes plus a four-byte inverse
norm. The query norm is constant across documents; a zero query returns corpus
order. VNNI takes unsigned documents and signed queries, so the kernel subtracts
`128 * sum(query_codes)` from each INT32 dot product before scaling. The width
limit of 65,536 bounds even the uncorrected accumulator. Search includes query
conversion. Construction and embedding time are separate.

| Backend | 15,910 p50 ms | 15,910 p95 ms | 100k p50 ms | 100k p95 ms |
|---|---:|---:|---:|---:|
| NumPy full sort | 3.014 | 4.956 | 17.107 | 22.786 |
| NumPy partial | 1.728 | 3.023 | 9.293 | 14.140 |
| FP32 scalar | 6.507 | 11.568 | 37.732 | 40.554 |
| FP32 AVX2 | 1.059 | 2.439 | 4.730 | 11.434 |
| FP32 AVX-512 | 1.070 | 2.098 | 4.275 | 5.836 |
| INT8 portable C++ | 0.790 | 1.432 | 3.027 | 4.330 |
| INT8 VNNI | 0.439 | 0.859 | 1.491 | 2.088 |

**Provisional result:** VNNI reached 6.23× the partial NumPy median speed at
100k and reduced deployment-size p95 from 3.023 to 0.859 ms. FP32 AVX-512
reached 2.17×; AVX2 reached 1.96×. The portable INT8 loop reached 3.07×;
the compiler can auto-vectorize integer arithmetic even in this baseline.
The [paired run](simd.json) used the N2 toolchain, one low-priority thread
pinned to CPU 2, eight warmups per backend and three passes reversing method
order on alternating queries and passes. Other workloads were active. The
10-second average of full memory pressure reached 7.96% at a sample boundary,
and NumPy's 100k median more than doubled from N2. Remeasure before promotion.
Available memory dipped to 1.81 GiB; the 1M run was deferred because the two
indexes alone need 1.79 GiB plus the source matrix and working space.

All FP32 paths agreed on ordered top five across 768 comparisons per path
(128 queries × three passes × two sizes). VNNI matched portable INT8 throughout.
On real documents, INT8 preserved the exact FP32 order for 120/128 queries
and 99.375% of top-five membership. The 100k synthetic overlap was 98.438%.
These overlap figures do not measure annotated recall. Keep NumPy as default;
carry INT8 into shortlist rescoring, quality evaluation and library comparisons.
No test questions were scored.

### Reproduce N3

Use the N2 build and N1 thread settings. The command below limits the run to
the two gate sizes. Omit `--max-size 100000` to include the 1M scaling workload.

```sh
nice -n 15 taskset -c 2 uv run --locked --extra native --extra outcomes \
  python benchmarks/retrieval.py --simd --max-size 100000
g++ -std=c++17 -DRETRIEVAL_PORTABLE_ONLY -Inative/include \
  native/src/dense.cpp native/tests/scalar.cpp -o build/portable
build/portable
```

### N3 repeat with lower contention

The [repeat](simd-repeat.json) completed all three sizes. CPU and memory
pressure were low at the measurement boundaries. Compilation, tests and dev
preparation on a separate core overlapped part of the million-row session.
Peak RSS reached 3,220,368 KiB including the file-backed source.

| Rows | NumPy partial p50 ms | AVX-512 p50 ms | INT8 VNNI p50 ms | VNNI speedup |
|---:|---:|---:|---:|---:|
| 15,910 | 1.354 | 1.094 | 0.463 | 2.92× |
| 100,000 | 12.238 | 3.860 | 1.355 | 9.03× |
| 1,000,000 | 60.305 | 37.785 | 13.128 | 4.59× |

Deployment-size p95 was 2.024 ms for NumPy and 0.569 ms for INT8 VNNI.
FP32 matched NumPy and VNNI matched scalar INT8 in all 1,152 comparisons.
The NumPy median varied substantially across sessions even with lower load.
Compare speed ratios within each run; the 9.03× figure is specific to this run.

## N4 — packed signs and FP32 rescoring

The [cascade](../../src/learned_retrieval_policy/search/cascade.py) normalizes
truncated Matryoshka prefixes before conversion. Packed binary assigns a one
to nonnegative components. Its C++ scan ranks by increasing XOR popcount,
breaking ties by corpus position. Runtime dispatch chooses POPCNT when
available. Portable C++ and NumPy paths cover other machines. For rescoring,
sort shortlisted IDs into corpus order and score the original 384-dimensional
rows with the full query. This preserves the tie rule even when the first stage
orders tied documents differently.

The [development evaluation](cascade-quality.json) uses 1,668 annotated
questions and the pooled 15,910 chunks. Each of 12 first stages produces a
deterministic top 200 once per query. Take prefixes for direct ranking and
shortlists of 25, 50, 100 and 200. Coverage measures the fraction of NumPy's
top five present **before** rescoring. In the JSON, direct coverage uses the
top ten, while overlap always compares the final top five. Recall averages
the fraction of gold chunks retrieved per question. Intervals use 10,000
paired question resamples with seed 0. They are exploratory across this grid.

| First stage | Shortlist | FP32 top-five coverage | Final Recall@5 | Lower Δ bound (pp) |
|---|---:|---:|---:|---:|
| NumPy FP32 × 384 | direct | — | 50.68% | 0.00 |
| INT8 × 384 | direct | — | 50.74% | −0.12 |
| INT8 × 128 | direct | — | 49.44% | −2.44 |
| INT8 × 128 | 25 | 96.40% | 50.92% | −0.09 |
| INT8 × 128 | 100 | 99.62% | 50.65% | −0.09 |
| INT8 × 64 | 25 | 89.94% | 49.91% | −1.46 |
| INT8 × 64 | 50 | 94.76% | 50.72% | −0.41 |
| Binary × 384 | direct | — | 45.61% | −6.55 |
| Binary × 384 | 25 | 94.29% | 50.14% | −1.05 |
| Binary × 384 | 50 | 97.95% | 50.68% | −0.27 |

The smallest tested shortlist that clears the dev quality threshold depends
on the representation. For binary × 384, doubling from 25 to 50 recovers
enough evidence to cross the threshold. For INT8 × 128, even 25 suffices.
Full-width FP32 SIMD and NumPy agreed on 99.988% of top-five membership
across dev. Different reduction orders can swap near-tied rows.

### Single-query timings

The [gate-size run](cascade-timings.json) interleaves all 60 configurations
and both NumPy baselines, reversing order on alternating queries and passes.
Each timed call includes query validation, conversion, selection and any
rescoring. The [1M scaling run](cascade-scale.json) limits the grid to four
compact first stages with viable dev shortlists to bound memory. Both use
N3's CPU affinity, priority, compiler flags, warmups and query schedule.

| Method | 15,910 p95 ms | 100k p50 ms | 100k speedup | 1M p50 ms |
|---|---:|---:|---:|---:|
| NumPy partial | 1.213 | 6.798 | 1× | 57.493 |
| AVX-512 FP32 × 384 direct | 0.844 | 4.297 | 1.58× | — |
| INT8 × 384 direct | 0.463 | 1.312 | 5.18× | — |
| INT8 × 128 → 25 | 0.201 | 0.624 | 10.90× | 8.811 |
| INT8 × 64 → 50 | 0.263 | 0.580 | 11.73× | 5.280 |
| Binary × 256 → 50 | 0.236 | 0.633 | 10.75× | 5.593 |
| Binary × 384 → 50 | 0.210 | 0.795 | 8.55× | 7.292 |

32 of 60 configurations cleared the three numerical thresholds on dev and
the two timing workloads. Among them, **INT8 × 128 → 25** had the lowest
deployment p95, and **INT8 × 64 → 50** the lowest 100k median. Carry both
into library comparisons. The latter also ran 10.89× faster than NumPy at 1M.
The 128-dimensional option needs 132 MB per million rows including scales,
the 64-dimensional option 68 MB. Both additionally retain 1,536 MB of FP32
vectors for rescoring. Peak RSS for the combined 1M run was 2,871,148 KiB.
Binary × 256 needs just 32 MB for the first stage but showed a small dev
recall loss (−0.48 points, paired 95% CI −0.84 to −0.15).

Keep NumPy as the deployment default pending N5–N7. These timings exclude
embedding and answer generation; the synthetic workloads establish no quality
claim. Batch and concurrent throughput remain to be measured for finalists.

### Reproduce N4

After N1 preparation and rebuilding the extension, use the same one-thread
settings. The first step needs local seed-0 weights. It encodes only dev
questions. N4 evaluated no test questions.

```sh
uv run --locked --extra finetune --extra outcomes python benchmarks/cascades.py prepare
uv run --locked --extra native --extra outcomes python benchmarks/cascades.py quality
nice -n 15 taskset -c 2 uv run --locked --extra native --extra outcomes \
  python benchmarks/cascades.py timings
nice -n 15 taskset -c 2 uv run --locked --extra native --extra outcomes \
  python benchmarks/cascades.py scale
```

## N5 — exact and approximate library comparisons

The [N5 protocol](../../src/learned_retrieval_policy/experiments/protocol-native-libraries.json)
was committed in `f4530a1` before measuring libraries. We reused N4's 1,668
annotated dev questions and the N1 timing inputs. All methods use inner products
on unit vectors. Both HNSW implementations use M=16 and efConstruction=64.
Increasing `efSearch` expands the search at query time, trading latency for
recall. The quality screen requires the paired lower bound to reach −1.00
percentage point relative to NumPy. We evaluate five-hit and ten-hit searches
separately because approximate rankings can change with the requested depth.
For example, FAISS HNSW at 200 returned the same five IDs in order for 1,623
of 1,668 comparisons between these depths.

### In-process sweep

| Backend | Dev Recall@5 | Lower Δ bound (pp) | 15,910 p95 ms | 100k p50 ms |
|---|---:|---:|---:|---:|
| NumPy partial | 50.68% | 0.00 | 1.903 | 6.726 |
| INT8 × 128 → 25 | 50.92% | −0.09 | 0.337 | 0.756 |
| INT8 × 64 → 50 | 50.72% | −0.41 | 0.324 | 0.683 |
| FAISS FlatIP | 50.68% | 0.00 | 1.847 | 3.906 |
| FAISS HNSW 16 | 47.33% | −4.32 | 0.113 | 0.062 |
| FAISS HNSW 40 | 49.22% | −2.10 | 0.092 | 0.055 |
| FAISS HNSW 100 | 49.96% | −1.14 | 0.175 | 0.095 |
| FAISS HNSW 200 | 50.41% | −0.57 | 0.308 | 0.167 |
| FAISS HNSW 400 | 50.59% | −0.30 | 0.743 | 0.396 |

[FAISS 1.16.1 results](faiss.json) include build times, sizes, latency
percentiles, overlap, recall and throughput. FlatIP matched NumPy's top-five
membership throughout dev, but its 1.72× median speedup missed the 2× target.
The fastest qualifying FAISS setting was HNSW 200. Its mean Recall@5 loss
was 0.27 points (paired 95% CI −0.57 to −0.03), within the specified tolerance.
The synthetic workload measures speed only; it cannot establish graph recall
at 100k. Similar vectors occur repeatedly in the synthetic expansion.

At 100k, building FAISS HNSW took 9.09 s and produced a 168.0 MB serialized
index. FlatIP took 0.022 s and 153.6 MB. The INT8 × 128 and × 64 first stages
took 0.060 and 0.042 s on top of 0.027 s for the shared full matrix, requiring
166.8 and 160.4 MB respectively including rescoring storage. These are payload
or serialized sizes. Process peak RSS includes all competing indexes.

### One HNSW setting alongside the finalists

The sweep repeatedly searched the same graph with the same query. To check
how much the comparison depends on that schedule, we [repeated the run](faiss-200.json)
with only HNSW 200 alongside the other methods. HNSW's deployment p95 rose
from 0.308 to 0.560 ms. The change could reflect caching or other run-to-run
variation. Both INT8 options now had lower deployment p95, and HNSW kept
its lead at 100k. Throughput columns are queries per second at 15,910 rows.

| Backend | 15,910 p95 ms | 100k p50 ms | 100k speedup | Batch 16 | Batch 64 | 4 workers |
|---|---:|---:|---:|---:|---:|---:|
| NumPy partial | 1.827 | 6.831 | 1× | 1,774 | 2,481 | 3,335 |
| INT8 × 128 → 25 | 0.339 | 0.829 | 8.24× | 6,690 | 7,041 | 15,352 |
| INT8 × 64 → 50 | 0.277 | 0.677 | 10.10× | 6,502 | 6,350 | 14,036 |
| FAISS FlatIP | 1.959 | 4.030 | 1.69× | 1,819 | 1,858 | 4,136 |
| FAISS HNSW 200 | 0.560 | 0.279 | 24.45× | 4,571 | 4,587 | 13,258 |

### PostgreSQL round trips

[PostgreSQL 17.11 with pgvector 0.8.7](pgvector.json) used one persistent
loopback connection, binary parameters and results, and a prepared inner-product
query. The client checked `EXPLAIN` for an HNSW index scan at both depths.
Timings include client conversion, query execution, transport and sorting
returned ties. Connection setup and changing `ef_search` were outside the
timer. These measurements have a different boundary from in-process timings.

| ef_search | Dev Recall@5 | Lower Δ bound (pp) | 15,910 p95 ms | 100k p50 ms |
|---:|---:|---:|---:|---:|
| 16 | 49.28% | −2.048 | 0.475 | 0.265 |
| 40 | 50.08% | −0.989 | 0.616 | 0.327 |
| 100 | 50.56% | −0.330 | 1.248 | 0.580 |
| 200 | 50.65% | −0.180 | 2.150 | 1.000 |
| 400 | 50.65% | −0.180 | 3.932 | 2.065 |

The fastest setting meeting the dev quality bound was 40, just 0.011 points
inside the tolerance. Each size used a single graph build. A fresh graph can
change the result, particularly near the threshold. At 100k, binary COPY
took 0.57 s and serial index construction 31.30 s. The table occupied
164.2 MB and the graph another 204.8 MB. RSS and CPU figures in this JSON
cover the Python client only.

**Decision:** retain both INT8 finalists and FAISS HNSW 200 for consideration
at N7. INT8 × 128 → 25 had the highest measured dev recall and concurrent
throughput, INT8 × 64 → 50 the lowest repeat deployment p95, and FAISS HNSW
200 the lowest qualifying 100k median. pgvector remains an option when the
application needs database-backed search. No backend has been promoted.
The speed ratios cover retrieval only. N5 used no test questions and did
not repeat the million-row scaling experiment for the libraries.

### Reproduce N5

After N4 preparation, with one OpenMP, MKL and OpenBLAS thread each:

```sh
uv run --locked --extra comparisons --extra native python scripts/build_native.py
uv run --locked --extra comparisons --extra native python benchmarks/test_libraries.py
nice -n 15 taskset -c 0-3 uv run --locked --extra comparisons --extra native \
  python benchmarks/libraries.py faiss
nice -n 15 taskset -c 0-3 uv run --locked --extra comparisons --extra native \
  python benchmarks/libraries.py faiss --single-ef 200
nice -n 15 taskset -c 0-3 uv run --locked --extra comparisons --extra native \
  python benchmarks/libraries.py pgvector
```

The [driver](../../benchmarks/libraries.py) pins single-query measurements to
CPU 0. The secondary throughput experiment allows cores 0–3. NumPy uses
matrix multiplication for batches, FAISS uses its batch API and INT8 loops
over single calls. Four-worker measurements dispatch independent single queries
through a thread pool. The [database driver](../../benchmarks/pg_benchmark.py)
requires rootless Podman and starts a fresh, digest-pinned PostgreSQL container
per size, bound to localhost. It deletes the container and anonymous volume
on exit. Results default to `runs/native/`; `--output` overrides the path.

## N6 — does lexical retrieval justify native code?

The [N6 protocol](../../src/learned_retrieval_policy/experiments/protocol-native-lexical.json)
was frozen in `65a47ca`. We required evidence that hybrid retrieval improves
dev Recall@5 over the tuned FP32 retriever: the paired 95% lower bound must
exceed zero. We would then consider native BM25 if `bm25s` took longer than
dense retrieval, or native fusion if standalone reciprocal rank fusion (RRF)
exceeded 10% of the `bm25s` hybrid median.

The [benchmark](../../benchmarks/lexical.py) compares the existing Python
postings index with `bm25s` 0.3.17, which precomputes term contributions.
Both use the project's case-folded word tokens, unique query terms, k1=1.2,
b=0.75 and positive scores only. ATIRE term frequency and Lucene IDF match
the Python formula. The adapter uses float64 scores and deterministic partial
top-k with corpus-order ties. RRF combines two lists of up to 100 hits with
equal weights and constant 60, as in Phase 12b.

| Method | Dev Recall@5 | p50 ms | p95 ms |
|---|---:|---:|---:|
| Tuned NumPy FP32 × 384 | 50.68% | 2.024 | 2.650 |
| Indexed Python BM25 | 39.16% | 27.740 | 36.919 |
| bm25s | 39.16% | 0.654 | 0.876 |
| RRF alone, cached lists | — | 0.093 | 0.126 |
| Dense + Python BM25 + RRF | 51.10% | 30.821 | 40.217 |
| Dense + bm25s + RRF | 51.10% | 2.657 | 3.541 |

[Paired measurements](lexical.json) use the N1 real workload, one thread
on CPU 0, eight warmups and 384 timed calls per method. Search returns up to
100 hits per input list, unlike N5's five-hit searches. The sequential hybrid
timings include query tokenization, both searches and fusion. Dense query
vectors were cached; encoding and answer generation are excluded.

`bm25s` reduced median lexical latency **42.45×**. Both implementations
returned identical ordered top-five and top-100 lists for all 1,668 dev
questions. The maximum absolute score difference on Python's top 100 was
1.42 × 10⁻¹⁴. Indexing 531,612 postings took 0.858 s with `bm25s` versus
0.482 s with Python, including tokenization. The `bm25s` score and offset
arrays occupied 6.47 MB excluding vocabulary and object overhead.

**Decision: skip native BM25 and fused RRF.** Hybrid Recall@5 rose by 0.42
percentage points versus tuned dense, with a paired 95% bootstrap interval
of [−1.31, +2.14] points. The data support neither a reliable gain nor a
claim of equivalence. Both cost screens also failed: `bm25s` was already
faster than dense, and standalone RRF took 3.51% of the hybrid median.
Keep `bm25s` in the optional comparisons extra. The original finance evaluator
and deployment defaults are unchanged. N6 used no test questions.

### Reproduce N6

After N1 and N4 input preparation, from the repository root:

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --extra comparisons python benchmarks/test_lexical.py
nice -n 15 taskset -c 0 uv run --locked --extra comparisons python benchmarks/lexical.py
```

## N7 — retrieval gate

**Pass for integration.** We committed [one candidate](selection.json) in
`7aaad7d` and the [evaluator](../../benchmarks/native_gate.py) in `4552782`
before the single Phase N test evaluation. We chose the highest dev Recall@5
among qualifying N5 finalists: INT8 cosine search over the normalized first
128 dimensions, followed by full FP32 × 384 rescoring of 25 rows. This priority
was chosen after reviewing dev results. The same candidate led four-worker
throughput in both N5 sessions. The 64-dimensional alternative had lower
repeat p95, and FAISS HNSW 200 had the lowest qualifying 100k median.

### Quality

The [test report](test.json) covers all 1,663 annotated questions in the
pooled 15,910-chunk corpus. Phase 12b and the finance answer experiment
previously used this split, so it provides no independent replication.
Both arms use identical seed-0 embeddings. Recall averages the fraction
of each question's gold chunks retrieved.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| NumPy FP32 × 384 | 30.00% | 44.65% | 51.06% | 59.82% | 46.31% |
| INT8 × 128 → 25 → FP32 | 30.00% | 44.38% | 50.79% | 59.28% | 46.05% |

Recall@5 fell **0.27 percentage points** (paired 95% bootstrap CI **−0.66
to +0.12**; 10,000 question resamples, seed 0). The lower bound exceeded
the frozen −1.00 point floor. This supports the stated tolerance; a small
loss remains plausible. The shortlist contained 96.25% of FP32's top five
and 69.25% of annotated gold chunks on average. Final top-five overlap was
96.25%. No answer generation or answer F1 was evaluated.

### Performance and correctness

Both frozen N5 sessions cleared the ≥2× median speed requirement and the
deployment p95 requirement on the Ryzen AI 9 365. The speed workload used
100k synthetic rows. The tail workload used the real corpus. All figures
include query conversion and rescoring, excluding query encoding.

| N5 session | 100k speedup | NumPy p95 at 15,910 | INT8 cascade p95 at 15,910 |
|---|---:|---:|---:|
| [Sweep](faiss.json) | 8.90× | 1.903 ms | 0.337 ms |
| [One HNSW setting](faiss-200.json) | 8.24× | 1.827 ms | 0.339 ms |

All 1,668 dev shortlists matched in order across VNNI, scalar C++ and the
NumPy INT8 reference. The rescored top five also matched. The portable-only
build, ASan/UBSan checks and Python fallback tests passed. The measured
speedups apply to the VNNI machine; other CPUs need separate measurements.
The first stage adds 132 bytes per row to the 1,536-byte FP32 matrix.

### Reproduce N7

Use the N1 and N4 caches, pinned local weights and the one-thread settings
above. The default command checks the committed selection, N5 timings and
input hashes, then checks dev parity. `--test` explicitly evaluates both arms
and writes `runs/native/native-gate.json` once in a fresh reproduction.
See N2 and N3 for the standalone sanitizer and portable builds.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
uv run --locked --extra native --extra finetune --extra outcomes python scripts/build_native.py
uv run --locked --extra native --extra finetune --extra outcomes python benchmarks/native_gate.py
uv run --locked --extra native --extra finetune --extra outcomes python benchmarks/native_gate.py --test
```

## N8 — finance service

The [implementation](../../src/learned_retrieval_policy/finance/search.py)
uses the N7 configuration only for its tuned finance snapshot. Ordinary
playground embeddings have no validated Matryoshka prefix. The general
vector stores, HotpotQA path and original finance evaluator are unchanged.
See the [case study](../../docs/native-retrieval-case-study.md) for the
engineering tradeoffs and the [setup instructions](../../REPRODUCING.md#finance-search)
for the endpoint.

Each worker verifies the model weights, corpus order and matrix checksum,
then builds the index once during application startup. `auto` selects VNNI
only when both the extension and the CPU support it. Otherwise the worker
performs exact NumPy search over all 384 components. This fallback changes
the ranking method, so the endpoint and health response identify the
active backend. `vnni` explicitly requires the accelerated path. The
encoder runs under a per-worker lock; N5 concurrent throughput describes
search on precomputed queries, not HTTP throughput.

### Container verification

Both builds passed offline ASGI smoke tests under rootless Podman with the
15,910-passage snapshot. The native image selected `int8_128_25_vnni`;
forcing NumPy in that image and running the extension-free image in auto
mode both selected `numpy_fp32`. All three requests returned HTTP 200 with
five distinct hits. These are functional checks, not new timing measurements.

Build both variants with `WITH_FINANCE=1`. The script below exercises the
FastAPI lifespan, health response and search route through ASGI. It uses
the prepared snapshot and example policy checkpoint, verifies five distinct
passages with finite descending scores and prints no corpus text. The example
assumes a VNNI host. All snapshot files are mounted read-only.

```sh
podman build --build-arg WITH_FINANCE=1 -t localhost/lrp-n8:native .
podman build --build-arg WITH_FINANCE=1 --build-arg BUILD_NATIVE=0 -t localhost/lrp-n8:numpy .
smoke() {
  podman run --rm --network none \
    -v "$PWD/runs/native/serve:/finance:ro" \
    -v "$PWD/runs/example/policy.pt:/policy.pt:ro" \
    -v "$PWD/scripts/smoke_finance.py:/smoke.py:ro" \
    -e POLICY_CHECKPOINT=/policy.pt -e FINANCE_SEARCH_DIR=/finance \
    -e EMBEDDING_BACKEND=hash -e SEED_CORPUS_ON_START=0 -e HF_HUB_OFFLINE=1 \
    -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    "localhost/lrp-n8:$1" python /smoke.py "$2"
}
smoke native int8_128_25_vnni
smoke numpy numpy_fp32
```
