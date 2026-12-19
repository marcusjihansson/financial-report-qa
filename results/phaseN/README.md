# Phase N1 — exact NumPy retrieval baseline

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
