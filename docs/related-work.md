# Related work and reuse decisions

The original training system and two supporting projects are private. The examples below are standalone implementations. No external rows or code from the supporting projects enter the historical evaluation.

## ML and reinforcement learning (`data-models`)

- `src/ml/feature_engineering/data.py` encodes GEPA configuration results. Those features and outcomes do not represent the evidence available before a retrieval action. A future linear baseline should use only pre-decision features such as evidence counts and score margins.
- `src/dl/text_classifier/model.py` configures a Hugging Face binary sequence classifier. Binary classification would confound retrieval and reranking unless the task were redefined.
- `src/rl/trainers/ppo_trainer.py` implements PPO in PyTorch. The repository also contains bandit policies, reward modelling and C++ environments. A supervised target does not tell us what would have happened under every alternative action. A valid RL comparison needs a compatible environment or appropriately logged outcomes.

- The native layer uses pybind11 for C++ bandit rewards, credit assignment, routing entropy and KL divergence. Cython modules cover KNN distances, Naive Bayes vectorisation and SVM optimisation, including GIL-free loops and parallel prediction. The old compiled macOS extensions are platform-specific.

## Document application (`squeel-server`)

`db/data_processing.py` processes PDF documents for PostgreSQL. `retriever.py` loads documents and embeddings through GraphQL and uses similarity search. Ranked document hits are useful inputs for a demonstration, but a similarity score alone cannot label the correct next action.

The server exposes Strawberry GraphQL queries and a document creation mutation through FastAPI. The client retrieves documents, tables, text and embeddings. The [policy service](../src/learned_retrieval_policy/api.py) instead needs a single fixed-size prediction request. Its [client](../src/learned_retrieval_policy/client.py) uses a reusable HTTP connection and an explicit timeout, following the same separation of responsibilities as the Go gateway in [dspy-mcp-tools](https://github.com/marcusjihansson/dspy-mcp-tools).

The next integration would take two query facets, rank candidate passages, and pass their match scores to the service. Document similarity is not a calibrated probability that a fact is present. Validate that mapping on labelled documents before treating these scores as real policy inputs.

## Cloud and serving patterns

The original research project used Modal T4 training jobs, persistent volumes, a GPU embedding and cross-encoder benchmark colocated with a Rust harness, and a shared HTTP client for comparing inference backends. Here the [runner](../modal_train.py) sends only package code, creates separate run directories, and returns both weights and metrics. The API exposes a checkpoint fingerprint so that callers can check which weights served a decision.

## Native scoring benchmark

The [C++17 kernel](../benchmarks/scores.hpp) computes both fact similarities in one pass per document. A [Cython wrapper](../benchmarks/native_scores.pyx) accepts a contiguous float32 buffer and releases the GIL during the loop. Each query has five pre-normalised 128-dimensional vectors: three ranked documents and two facts. Both implementations clip dot products to `[0,1]`.

From the project root on Linux with a C++17 compiler:

```sh
uv sync --extra native
cd benchmarks
../.venv/bin/cythonize -i native_scores.pyx
../.venv/bin/python compare.py
```

The [benchmark](../benchmarks/compare.py) checks agreement within absolute tolerance `1e-6` and reports median microseconds per batch over seven timings. Example: Ryzen AI 9 365, Python 3.11, NumPy 2.4.6.

| Batch | NumPy (µs) | C++ via Cython (µs) |
|---:|---:|---:|
| 1 | 3.95 | 1.05 |
| 64 | 9.41 | 20.74 |
| 4,096 | 365.70 | 1,328.82 |

These are kernel timings including output allocation, excluding normalisation, embeddings, HTTP and model inference. The C++ implementation accumulates in double precision; NumPy uses float32. At batch one the native path saves about 3 µs. At larger sizes NumPy wins. Neither result justifies adding a mandatory compiler to the serving path.
