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
questions. No Phase N test questions have been evaluated.

```sh
uv run --locked --extra finetune --extra outcomes python benchmarks/cascades.py prepare
uv run --locked --extra native --extra outcomes python benchmarks/cascades.py quality
nice -n 15 taskset -c 2 uv run --locked --extra native --extra outcomes \
  python benchmarks/cascades.py timings
nice -n 15 taskset -c 2 uv run --locked --extra native --extra outcomes \
  python benchmarks/cascades.py scale
```
