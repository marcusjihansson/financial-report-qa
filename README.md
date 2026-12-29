# Financial report QA with traceable calculations

[![CI](https://github.com/marcusjihansson/learned-retrieval-policy/actions/workflows/ci.yml/badge.svg)](https://github.com/marcusjihansson/learned-retrieval-policy/actions/workflows/ci.yml)

Ask a question about a financial report, inspect the table cells behind the answer, and check the arithmetic. If the evidence is missing, the application explains why it withheld the answer.

The largest measured improvement came from **fine-tuning retrieval**. With the answer program held fixed, finance answer F1 rose from **27.1% to 40.3%** on 300 TAT-QA questions. The original idea behind this repository, learning when to search again, lost to a single search on HotpotQA.

[Two-minute walkthrough](docs/finance-qa.md) · [Run the demo](#finance-demo) · [Hugging Face model](https://huggingface.co/marcusfridjohansson/bge-small-finance-matryoshka) · [Architecture](#architecture) · [Results](#evaluation) · [Reproduction guide](REPRODUCING.md)

![Synthetic payment report showing a revenue increase of 2,420 thousand dollars and the two highlighted source cells](docs/finance-sample.png)

## Finance demo

**Search 15,910 financial passages on your CPU.** The trained encoder is public.
Search and guided calculations require no account. To ask your own questions
with generated answers, the only credential you need is an OpenRouter key.

```sh
git clone https://github.com/marcusjihansson/learned-retrieval-policy.git
cd learned-retrieval-policy
docker compose -f compose.finance.yaml up --build
```

The first launch downloads the [pinned encoder](https://huggingface.co/marcusfridjohansson/bge-small-finance-matryoshka/tree/af929b1b78bfd9b998adb1f812cadc4bf36a8792)
and TAT-QA, verifies them and builds the index. [First-run preparation](https://github.com/marcusjihansson/learned-retrieval-policy/releases/tag/v0.2.0)
took about 23 minutes with two CPU threads on a Ryzen AI 9 365, excluding the build.
Subsequent launches reuse the local volume. Want to inspect the UI in under a minute
with no downloads? Start with the [offline walkthrough](#small-offline-walkthrough) below.
Open [Report explorer](http://127.0.0.1:8000/finance), click a citation to inspect
the cell, try **Missing year**, then switch to **Local search**.

**Optional live answers:** put `OPENROUTER_API_KEY=your-key` in a private `.env`
at the repository root and restart with the same Compose command. Choose
**Live answer** and press **Ask live** to send your question and retrieved
excerpts to Gemma via OpenRouter. The page starts in free guided mode.
`FINANCE_MAX_USD=1` lowers the default $5 cumulative demo budget to $1.
Keep the service on localhost and use non-sensitive inputs. See
[setup without Docker, spend controls and storage](REPRODUCING.md#finance-search).

### Use the model independently

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "marcusfridjohansson/bge-small-finance-matryoshka",
    revision="af929b1b78bfd9b998adb1f812cadc4bf36a8792",
    device="cpu",
)
vectors = model.encode(["What were card revenues?"], normalize_embeddings=True)
```

Install `sentence-transformers>=6.3,<7`. For the training recipe and a
separate workflow for your own checkpoint, see [retraining](REPRODUCING.md#independent-finance-retraining).

### Small offline walkthrough

To try the fictional example in the screenshot without downloading the model
or dataset, run these commands from the clone with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --python 3.11 --extra train --extra app
FINANCE_SAMPLE=1 EMBEDDING_BACKEND=hash .venv/bin/learned-retrieval-policy serve
```

Open [Report explorer](http://127.0.0.1:8000/finance). Select the **2017 citation** to highlight the $6,320 cell. Try **Look up** for a single figure and **Missing year** to see why the app declines a question about 2035.

This walkthrough uses six fictional passages, hash embeddings and hand-selected row rules. It starts in finance-only mode with no synthetic policy training, GPU, weights, database or API key required. Train a separate policy checkpoint (`learned-retrieval-policy train --output runs/example --epochs 1`) only if you also want to use the Playground.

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

The [full snapshot](REPRODUCING.md#finance-search) is built locally from the published checkpoint and original dataset. The Git repository contains training code, checksums and aggregate results. Model weights, raw datasets, caches and credentials stay outside Git.

## Evaluation

| Study | Comparison | Result |
|---|---|---|
| [Finance retrieval](results/phase12b/README.md) · 1,663 questions | Base → tuned, three seeds | Recall@5 **33.2% → 51.1–51.3%** |
| [Finance answers](results/finance/README.md) · 300 questions, three draws | Base → tuned retrieval, FP32 | F1 **+13.1 points** (95% CI +8.9 to +17.5) |
| [CPU search](results/phaseN/README.md) · 100k synthetic vectors | Optimized NumPy → INT8 shortlist + FP32 rescoring | **8.24–8.90×** median search speedup |
| [Compression quality](results/phaseN/test.json) · 1,663 questions | Exact → accelerated retrieval | Recall@5 **51.06% → 50.79%** |
| [HotpotQA instructions](results/phase10/README.md) · 300 questions | Baseline → GEPA | F1 **44.4% → 49.0%** |
| [HotpotQA decisions](results/phase7b/test-top_k/report.md) · 300 questions | Single search → adaptive strategies | F1 **45.3% → 39.9–40.7%** |

**Main limitation:** a citation can match the wrong report. In the tuned finance evaluation, 41.3% of answered runs used another context. The same program reached 74.1% F1 when given the intended context. Search speed excludes encoding and generation; the accelerated path has a retrieval-quality evaluation and three demo checks, with no measured end-to-end F1. See the [cross-study analysis and limits](results/README.md) (`python3 scripts/analyze_results.py`).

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
