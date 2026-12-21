# Phase N — CPU retrieval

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
