# Financial report QA with traceable calculations

[![CI](https://github.com/marcusjihansson/learned-retrieval-policy/actions/workflows/ci.yml/badge.svg)](https://github.com/marcusjihansson/learned-retrieval-policy/actions/workflows/ci.yml)

Ask a question about a financial report, inspect the table cells behind the answer, and check the arithmetic. If the evidence is missing, the application explains why it withheld the answer.

The largest measured improvement came from **fine-tuning retrieval**. With the answer program held fixed, finance answer F1 rose from **27.1% to 40.3%** on 300 TAT-QA questions. The original idea behind this repository, learning when to search again, lost to a single search on HotpotQA.

[Run the demo](#finance-demo) · [Architecture](#architecture) · [Results](#evaluation) · [Reproduction guide](REPRODUCING.md)

![Synthetic payment report showing a revenue increase of 2,420 thousand dollars and the two highlighted source cells](docs/finance-sample.png)

## Finance demo

From a fresh clone with [uv](https://docs.astral.sh/uv/) and Python 3.11 on Linux:

```sh
git clone https://github.com/marcusjihansson/learned-retrieval-policy.git
cd learned-retrieval-policy
uv sync --locked --python 3.11 --extra train --extra app
.venv/bin/learned-retrieval-policy train --output runs/example --epochs 1
FINANCE_SAMPLE=1 EMBEDDING_BACKEND=hash .venv/bin/learned-retrieval-policy serve
```

Open [Report explorer](http://127.0.0.1:8000/finance). Select the **2017 citation** to highlight the $6,320 cell. Try **Look up** for a single figure and **Missing year** to see why the app declines a question about 2035.

This walkthrough uses six fictional passages, hash embeddings and hand-selected row rules. It exercises local search, evidence checks and calculation without external calls after installation. The training command creates a small policy for the separate Playground. No GPU, private weights, database or API key is required.

For a policy comparison, run the [offline replay](REPRODUCING.md#phase-7-paired-answer-evaluation) and start the server with `REPLAY_TRACES=runs/fixture/traces.jsonl`. Open [Traces](http://127.0.0.1:8000/traces) to compare actions or [Reports](http://127.0.0.1:8000/reports) to inspect recorded study results.

## Architecture

```mermaid
flowchart LR
    UI[Report explorer] --> API[FastAPI]
    API --> Search[Local retrieval]
    Search --> Sources[Five passages]
    Sources --> Rules[Guided cell selection]
    Sources --> Live[DSPy planner and evidence extraction]
    Rules --> Check[Check citations and calculate]
    Live --> Check
    Check --> Result[Cited answer or abstention]
    Check --> Verify[Live relevance check]
    Verify --> Result
```

The **research configuration** uses a PyTorch fine-tune of BGE-small trained on Modal L4 GPUs. C++17 kernels exposed through Cython shortlist 25 passages using INT8 vectors on VNNI CPUs and rescore them in FP32. Other CPUs use exact NumPy search. The optional live path uses GEPA-selected planner instructions and Gemma via OpenRouter.

The [full snapshot](REPRODUCING.md#finance-search) requires the original, digest-checked checkpoint. The repository includes training code and aggregate results. It excludes model weights, raw datasets, caches and credentials. Retraining can produce a different digest. [Live answers](REPRODUCING.md#finance-demo) send questions and passages to an external provider and incur charges.

## Evaluation

| Study | Comparison | Result |
|---|---|---|
| [Finance retrieval](results/phase12b/README.md) · 1,663 questions | Base → tuned, three seeds | Recall@5 **33.2% → 51.1–51.3%** |
| [Finance answers](results/finance/README.md) · 300 questions, three draws | Base → tuned retrieval, FP32 | F1 **+13.1 points** (95% CI +8.9 to +17.5) |
| [CPU search](results/phaseN/README.md) · 100k synthetic vectors | Optimized NumPy → INT8 shortlist + FP32 rescoring | **8.24–8.90×** median search speedup |
| [Compression quality](results/phaseN/test.json) · 1,663 questions | Exact → accelerated retrieval | Recall@5 **51.06% → 50.79%** |
| [HotpotQA instructions](results/phase10/README.md) · 300 questions | Baseline → GEPA | F1 **44.4% → 49.0%** |
| [HotpotQA decisions](results/phase7b/test-top_k/report.md) · 300 questions | Single search → adaptive strategies | F1 **45.3% → 39.9–40.7%** |

**Main limitation:** a citation can match the wrong report. In the tuned finance evaluation, 41.3% of answered runs used another context. The same program reached 74.1% F1 when given the intended context. Search speed excludes encoding and generation; the accelerated path has a retrieval-quality evaluation and three demo checks, with no measured end-to-end F1.

## Engineering case studies

1. [Financial QA: when a valid citation is still wrong](docs/finance-qa.md)
2. [Training a financial retriever with hard negatives](docs/finance-training.md)
3. [CPU search: from a slower scalar implementation to SIMD](docs/native-retrieval-case-study.md)
4. [Why the learned decision policy lost to a single search](docs/decision-policy-case-study.md)

## Research and operations

- [Historical Laya study](docs/study.md) · [Public outcome labels and oracle headroom](results/phase8/README.md) · [Decision models](results/phase9/README.md)
- [Training, evaluation and benchmark commands](REPRODUCING.md) · [Request tracing and limits](REPRODUCING.md#dashboard-reports-and-traces) · [CI workflow](.github/workflows/ci.yml)
- [Security and deployment limits](SECURITY.md). Keep this unauthenticated research application on localhost. Review report identity, dates and units before using any figure.

## License and data

Original code and documentation: [MIT](LICENSE). Third-party data and models retain their own terms. [TAT-QA](https://github.com/NExTplusplus/TAT-QA) (Zhu et al., 2021) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the research pipeline reformats its tables and paragraphs for retrieval. See [HotpotQA](https://hotpotqa.github.io/) for the source of the policy experiments and the [BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) for the base encoder.
