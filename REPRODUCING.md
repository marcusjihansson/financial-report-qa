# Reproduction guide

Start with the [trained finance demo](README.md#finance-demo). This reference
collects the original experiments, setup commands and operating limits. Run commands
from the repository root. Cloud training and live API calls incur charges.

Should a retrieval assistant stop, search again, or rerank its evidence? I fine-tuned a transformer to make that decision and rejected the candidate after testing it on unseen question families.

**The best run was 94.26% accurate, but it found only two of nine cases that needed another search.** Always stopping already scored 92.62%. All three runs missed every retrieval case in the larger of the two question families that needed more evidence.

A public follow-up with outcome-derived labels reached the same conclusion: on 300 preregistered test questions, every adaptive policy lost about five F1 points to always stopping, and models trained on measured outcomes found none of the rare cases where another action helped. [Read the case study](docs/decision-policy-case-study.md).

[CPU retrieval for financial reports](docs/native-retrieval-case-study.md) follows the work from a slower scalar C++ prototype to an INT8 search service, with paired measurements against NumPy, FAISS and a separate pgvector comparison.

The [finance demo](#finance-demo) lets you trace a calculated answer to individual table cells, compare retrieved passages and see why a question about a missing year goes unanswered.

## Reproduce the comparison

From the project root with [uv](https://docs.astral.sh/uv/) and Python 3.11+:

```sh
uv sync --frozen
uv run learned-retrieval-policy evaluate
uv run learned-retrieval-policy evaluate --json
uv run python -m unittest discover -s tests
```

The CLI computes metrics from [three aggregate confusion matrices](src/learned_retrieval_policy/historical-v6.json). It runs on CPU without model weights, a database or API keys. The original training data, per-example predictions and checkpoints are private. For runnable PyTorch code, [train a separate example](#train-a-separate-example).

| Policy | Correct | Accuracy | Retrievals found | Unnecessary searches |
|---|---:|---:|---:|---:|
| Always stop | 113/122 | 92.62% | 0/9 | 0 |
| Seed 20260925 | 114/122 | 93.44% | 2/9 | 1 |
| Seed 20260926 | 112/122 | 91.80% | 1/9 | 2 |
| Seed 20260927 | 115/122 | 94.26% | 2/9 | 0 |

An unnecessary search means choosing `retrieve` when the reference action was `stop`. These are offline action labels, not observed costs or answer-quality measurements.

### Reading one run

For seed 20260926, the model stopped too soon seven times and chose to rerank once when it needed to search. That last error matters: collapsing all non-stop actions into one category would give the model credit for a search it never requested.

| Reference ↓ / Prediction → | Stop | Retrieve | Rerank |
|---|---:|---:|---:|
| Stop | 111 | 2 | 0 |
| Retrieve | 7 | 1 | 1 |
| Rerank | 0 | 0 | 0 |

No example required reranking, so its recall is undefined. The JSON report represents it as `null`.

## Train a separate example

This synthetic experiment lets you train, calibrate and reload a small Transformer on CPU. It requires no pretrained weights. The first run installs the optional PyTorch dependencies.

```sh
uv run --extra train learned-retrieval-policy train
uv run --extra train learned-retrieval-policy predict .1 .1 .9 .95 .2 .3
uv run --extra train python -m unittest discover -s tests
```

Each pair of numbers estimates how well a ranked document covers two facts. Here the second document scores highly on both, so the example model chooses `rerank`. The input is six scores in `[0,1]`, not document text.

### Synthetic test results

Default run: seed 42, 12 epochs per stage, 1,024 held-out examples. These numbers **cannot be compared with the historical v6 study**.

| Model | Trainable parameters on target | Accuracy | Macro recall |
|---|---:|---:|---:|
| Always stop | 0 | 60.55% | 33.33% |
| Multinomial logistic regression | 21 | 80.37% | 77.38% |
| Frozen encoder, head only | 99 | 78.03% | 73.37% |
| Rank-4 LoRA + head | 611 | 84.57% | 85.68% |

The [generator](src/learned_retrieval_policy/dataset.py) samples latent fact coverage, then adds noise to create observable scores. In the source task, either fact is sufficient. In the target task, both must occur in the same document. Stop if the top document qualifies, rerank if only a lower document qualifies, otherwise retrieve. The model sees only the scores.

The [training pipeline](src/learned_retrieval_policy/training.py) uses independent random streams for source training (2,048 examples), target training (1,024), calibration (512) and testing (1,024). It trains a [one-block Transformer](src/learned_retrieval_policy/model.py) from scratch on the source task, then compares head-only adaptation with low-rank updates to fused query/key/value weights. Both start from the same source model. Training uses capped inverse-frequency cross-entropy, AdamW and cosine decay.

Temperature scaling minimises calibration-set negative log likelihood over 0.5–5.0 in steps of 0.1. On the default run the selected temperature of 1.1 slightly **worsened** test loss (0.4361 → 0.4365). It changes confidence without changing the predicted action.

`runs/example/report.json` contains losses, class counts, confusion matrices and test metrics. `runs/example/policy.pt` contains merged weights and the fitted temperature. Use `train --seed 43 --output runs/seed43` and `predict --checkpoint runs/seed43/policy.pt ...` to keep another run separate. This is a single-seed demonstration on simulated data, not evidence of real-world gains.

## Run the retrieval playground

Train the example checkpoint above, then start the application from the repository root:

```sh
uv sync --locked --extra train --extra app --extra retrieval --extra native
.venv/bin/python scripts/build_native.py  # optional, requires a C++17 compiler
.venv/bin/learned-retrieval-policy serve
```

Open [the playground](http://127.0.0.1:8000/), [validation](http://127.0.0.1:8000/validation), [corpus](http://127.0.0.1:8000/corpus) or [dashboard](http://127.0.0.1:8000/dashboard). Local startup uses offline hash embeddings and an in-memory corpus by default. Set `EMBEDDING_BACKEND=fastembed` for BGE (initial download). For PostgreSQL with pgvector, use `docker compose up --build` (defaults to FastEmbed) or set `DATABASE_URL` yourself. `.env.example` lists the Compose settings; export variables explicitly when running locally.

The database records its embedding model, width and preprocessing version. Use a fresh database and re-ingest source documents when switching encoders or upgrading a populated unversioned index. Old vectors cannot be identified by width alone.

Run validation from the UI to fit score mappings and record a live search snapshot. Requests use raw scores until a compatible fit exists. The CLI runs the same check against an isolated in-memory benchmark corpus:

```sh
.venv/bin/learned-retrieval-policy validate-scores --embedder hash --output runs/hash-check
```

The fixed-passage experiment fits on 12 queries and measures the frozen policy on 12 other queries from disjoint families. Its accuracy describes those supplied triples only. Live retrieval searches all 24 queries and reports reference overlap and recall of annotated supporting passages, without assigning action labels to changed rankings. Rerun after changing the corpus.

Run `.venv/bin/python -m unittest discover -s tests -v` for the offline suite. The optional pgvector test needs `LRP_TEST_DATABASE_URL` pointing to an **empty, disposable** database; it creates a two-dimensional test collection and checks encoder isolation across restarts.

### Dashboard, reports and traces

The [dashboard](http://127.0.0.1:8000/dashboard) counts logged score and
retrieval decisions. [Reports](http://127.0.0.1:8000/reports) reads the
aggregate study files under `results/`, the synthetic report next to the
checkpoint, and the compatible validation snapshot. Missing studies are marked
unavailable. The historical action labels, live retrieval metrics, answer F1,
hindsight gains and search benchmarks have different denominators.

1. In **Playground → Answer**, run a policy. With no provider, the preset
   requirements let you inspect policy decisions and the eventual abstention.
2. Select **Inspect stored trace**. The [trace viewer](http://127.0.0.1:8000/traces)
   displays ranked document IDs before and after each step, recommendations,
   executed actions, fallback reasons, usage and citations. Shadow baselines
   see the same inputs without running any retrieval or generation. Quotes
   and answer text appear only in the initial response.
3. To compare independently executed policies, set `REPLAY_TRACES` to a
   trusted [replay](#phase-7-paired-answer-evaluation) `traces.jsonl` file before startup,
   for example `runs/fixture/traces.jsonl`. The app loads one file per worker.
   The viewer compares first recommendations within a case only when the
   context mode, encoder, calibration mode and ordered candidates match.
   Recorded costs can include the original cost of cached calls.

`X-Request-ID` links the HTTP response to a structured event with the route
template, method, status and elapsed time. For `POST /v1/answer`, use that
same UUID with `GET /v1/traces/{request_id}`. PostgreSQL retains traces across
restarts; the in-memory store loses them. These traces omit text. The separate
decision telemetry can contain queries, and server access logs can include URLs.

**Local hosting controls.** Compose binds both services to loopback.
`CORPUS_READ_ONLY=1` skips startup seeding and blocks document creation and
deletion. Populate the database first. Calibration, traces and telemetry can
still be written. `EXPENSIVE_RPM` defaults to 30 requests per rolling minute
per route per worker for answers, retrieval, finance search, ingestion and
experiment discovery. Validation and scoring benchmarks each allow at most
three per minute. Excess requests return 429 with `Retry-After` in seconds.
Limits are shared by clients and reset on restart. The app has no authentication;
use an authenticated gateway with shared limits before exposing it beyond localhost.

### Finance search

With `FINANCE_SAMPLE` unset, `POST /v1/finance/search` returns five ranked TAT-QA passages with IDs, text and
full-width FP32 similarity scores. It runs locally without an LLM. This optional
endpoint uses its own immutable snapshot, separate from the editable playground
corpus. It returns HTTP 503 when `FINANCE_SEARCH_DIR` is unset.

The [finance Compose file](compose.finance.yaml) starts a separate local service
with an in-memory Playground and a persistent `finance-data` volume. The original
`docker-compose.yml` runs the pgvector Playground independently. Stop the other
service first or change `APP_PORT`. From the repository root:

```sh
docker compose -f compose.finance.yaml up --build
# Stop later, retaining downloads, index and budget history:
docker compose -f compose.finance.yaml down
```

For Linux without containers, run the same launcher using [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --python 3.11 --extra train --extra app --extra finance --extra dspy --extra native
.venv/bin/python scripts/build_native.py  # optional, requires C++17
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
# For live generation only, load a trusted .env containing your OpenRouter key:
# set -a && source .env && set +a
.venv/bin/python -m learned_retrieval_policy.finance.launch
```

The launcher starts in finance-only mode without training a synthetic policy
checkpoint; train one separately if you also want the Playground.
It prepares `runs/finance-demo/serve` once, then loads and verifies it on
each restart. The bare API still requires explicit `FINANCE_SEARCH_DIR` and
`FINANCE_LIVE=1` to enable live finance answers. `FINANCE_SAMPLE=1` belongs
to the synthetic demo only.

The [model manifest](src/learned_retrieval_policy/finance/encoder.json)
pins the public [Phase 12b seed-0 model](https://huggingface.co/marcusfridjohansson/bge-small-finance-matryoshka)
and SHA-256 hashes for all inference files. The first preparation downloads
it anonymously to `runs/finance/tuned-s0/` and verifies the pinned
[TAT-QA dataset](https://github.com/NExTplusplus/TAT-QA) (Zhu et al., ACL 2021,
CC BY 4.0). It copies the local model and exports
only passage IDs and text alongside document vectors. It reuses the N7 matrix
when its checksum matches, otherwise encoding the corpus locally. Use a fresh
`--output` directory to rebuild. Keep snapshots private and out of Git.
For manual preparation with an existing Playground checkpoint:

```sh
uv sync --locked --extra train --extra app --extra retrieval --extra finance --extra native
.venv/bin/python scripts/build_native.py
.venv/bin/python -m learned_retrieval_policy.finance.search
export FINANCE_SEARCH_DIR="$PWD/runs/native/serve"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/learned-retrieval-policy serve
```

```sh
curl -s http://127.0.0.1:8000/v1/finance/search \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which operating expenses were incurred during the fiscal year?"}'
```

`FINANCE_SEARCH_BACKEND=auto` uses INT8 × 128 → 25 with the native extension
and AVX-512 VNNI, otherwise exact FP32 NumPy. `numpy` forces exact search;
`vnni` requires hardware support and a compiled extension. Missing or corrupt
configured artifacts fail startup. `GET /health` reports `finance_search_backend`
as `int8_128_25_vnni`, `numpy_fp32` or `null`. The existing `native_available`
field describes the separate policy evidence scorer. `encoding_ms` includes
waiting for the per-worker encoder lock. `search_ms` covers ranking, excluding
response construction. Each worker loads its own model and index.

For a container, mount the prepared directory read-only. Add `--build-arg
BUILD_NATIVE=0` to exercise the exact fallback without compiling extensions.
The default image omits the optional finance encoder dependencies.

```sh
podman build --build-arg WITH_FINANCE=1 -t lrp-finance .
podman run --rm -p 127.0.0.1:8000:8000 -v "$PWD/runs/native/serve:/finance:ro" \
  -e FINANCE_SEARCH_DIR=/finance -e EMBEDDING_BACKEND=hash \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 lrp-finance
```

### Finance demo

After [finance search setup](#finance-search), open [Report explorer](http://127.0.0.1:8000/finance).
The page starts with a local calculation. Click a citation to focus the source
cell, or use the numbered buttons to inspect the other retrieved passages.

| Mode | What happens |
|---|---|
| Guided examples | Three fixed questions run real retrieval. Hand-selected row and year rules locate cells in the retrieved report. The shared evidence checks and calculator run locally. No LLM is involved. |
| Local search | Enter a question to inspect the top five passages without generating an answer. |
| Live answer | Opt in to the dev-selected GEPA planner, Gemma evidence extraction and relevance verification via OpenRouter. The application checks citations and evaluates arithmetic over the cited numbers. |

For **live answers**, use the trusted model snapshot above and a local `.env`
containing `OPENROUTER_API_KEY`. Run from the repository root:

```sh
uv sync --locked --extra train --extra app --extra retrieval --extra finance --extra native --extra dspy
set -a && source .env && set +a
export FINANCE_SEARCH_DIR="$PWD/runs/native/serve" FINANCE_LIVE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/learned-retrieval-policy serve
```

The finance launcher defaults to `FINANCE_LIVE=auto`: a nonempty key enables
the live option. Set `FINANCE_LIVE=0` to disable it even with a key, or `1`
to fail startup if the key is missing. The key stays on the server. Container
administrators can inspect its environment; avoid sharing rendered Compose
configuration or shell logs. Use a dedicated key with a provider-side limit.

`POST /v1/finance/answer` requires `question` and an explicit `mode` of
`guided` or `live`. Live mode sends the question and retrieved excerpts to
OpenRouter. Use non-sensitive inputs and keep the service on localhost:
the demo has no user authentication. The shared SQLite ledger caps demo
spend at $5 **per ledger**. Set `FINANCE_MAX_USD` to a positive amount up to
5. Each model call reserves $0.054 before dispatch and settles to the reported
cost. A smaller remaining balance blocks the call; missing prices retain the
reservation. Expand **Model calls and spend** after a live submission for
timings, token counts, reported costs and the cumulative ledger charge.
Preserve `runs/finance-demo/ledger.sqlite` between runs. Removing the Compose
volume resets this history. Other research commands use their own budgets.

The [demo checks and limitations](results/finance/demo.md) explain what
was verified. The input reports can be ambiguous, and matching a cell
does not establish that it came from the intended company.

### Compare decision policies

Select a policy in the playground or send `policy_id` to `/v1/decide`, `/v1/decide/explain` or `/v1/retrieve-and-decide`. These endpoints recommend one action. They do not execute another search or rerank the passages. `backend` independently controls evidence scoring (`auto`, `numpy`, `cpp`).

| `policy_id` | Decision rule |
|---|---|
| `transformer` (default) | Synthetic Transformer with merged LoRA weights and temperature-scaled probabilities. |
| `heuristic` | Both facet scores must be ≥ 0.5 **in the same passage**. Stop if rank 1 qualifies, rerank if only rank 2 or 3 qualifies, otherwise retrieve. |
| `always-stop` | Stop regardless of scores. |

The heuristic uses mapped scores when available. The midpoint threshold is a baseline, not a fitted cutoff. Both baselines return `probabilities: null`. `GET /v1/policies` lists model IDs, checkpoint hashes, feature schemas, actions, compatible score mappings and capabilities. Only `active` entries can serve requests.

```sh
curl -s http://127.0.0.1:8000/v1/decide/explain \
  -H 'Content-Type: application/json' \
  -d '{"policy_id":"heuristic","documents":[[0.1,0.1],[0.9,0.95],[0.2,0.3]]}'
```

This example recommends `rerank`. Use `/v1/decide` for direct inference without explanations, or set `"explain": false` on retrieval requests to skip attention, occlusion and counterfactual analysis.

### Optional DSPy planning and grounded answers

For a local installation with an Ollama chat model, set `DSPY_MODEL` to an installed tag prefixed with `ollama_chat/`. For example:

```sh
uv sync --locked --extra train --extra app --extra retrieval --extra dspy
DSPY_MODEL=ollama_chat/qwen3:4b OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  .venv/bin/learned-retrieval-policy serve
```

In the playground, clear both facets and select **Generate and verify**. Or send:

```sh
curl -s http://127.0.0.1:8000/v1/retrieve-and-decide \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which operator computes cosine distance in pgvector and which index supports it?","generate_answer":true}'
```

`question` aliases `query`. Supply `fact_a` or `fact_b` to override a requirement; supplying both bypasses planning. With no `DSPY_MODEL`, manual retrieval works offline. DSPy handles text tasks independently of `policy_id`. The default Compose image omits DSPy.

Generation is opt-in. The provider receives the question, requirements and the three selected passage texts, regardless of the recommended action. The service checks each citation against that numbered context and its exact quote, then asks a separate verifier call whether each claim follows from the quote. Model judgments can be wrong. Check `generation.status` for `answered` or `abstained`; a planning failure sets the top-level status to `abstained`. `reasoning` records the program version, model, simulation flag, per-call timing, reported token usage and any failure reason. `DSPY_TIMEOUT_SECONDS` sets the provider request timeout (default 30 seconds).

### Phase 4: execute a bounded answer request

Use the **Answer** tab with the provider configured above, or call `POST /v1/answer`. The Python helper `learned_retrieval_policy.client.request_answer(client, question, **options)` takes an `httpx.Client` with the server's base URL.

```sh
curl -s http://127.0.0.1:8000/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which operator computes cosine distance in pgvector and which index supports it?",
       "policy_id":"transformer","search_mode":"hybrid","reranker":"cross_encoder",
       "budget":{"policy_calls":3,"lm_calls":5,"completion_tokens":4096,
                 "timeout_seconds":45,"rerank_seconds":3}}'
```

`fact_a` and `fact_b` are optional overrides. The example shows the default budget. Each policy call sees the top three of up to ten unique chunks, using Platt mapping when fitted. `retrieve` reformulates around the weaker first-passage facet, promotes the highest new hit, and fills the remaining slots by reciprocal-rank fusion. `rerank` reorders the retained pool. Both actions require another policy call. The loop abstains on repeated queries or top threes, no new evidence, insufficient passages or exhausted budgets.

Only `stop` permits generation. Since Phase 7b, the default `context="top_k"` passes the final top three passages to the generator; set `"context": "rank_one"` for the stricter Phase 4 single-passage ablation where both claims must be supported by rank one. Without a provider, manual facets still allow policy inspection, but requests needing generation or reformulation abstain. Check `termination_reason`, `steps`, `citations` and `usage` in the response.

`controller.py`, `actions.py` and `deadline.py` bound the work. Provider calls share a completion-token cap; input tokens are reported separately. The deadline limits waiting for retrieval, inference and generation. Already running native or remote calls can finish after timeout. `store.py` writes the request and ordered steps together after the loop, without the question, passage text, quotes or answer. PostgreSQL applies `sql/answer_traces.sql` from the package on startup.

### Phase 5: compare retrieval strategies

`search/` implements exact BM25 over the demo corpus and reciprocal-rank fusion (constant 60). Hybrid search scans all chunks and retains ten after fusion. `reranking/` implements joint coverage and a lazy, revision-pinned ONNX MiniLM cross-encoder. Install the `rerank` extra alongside the other extras for the latter. An unavailable or slow encoder falls back to joint coverage and records the reason. The benchmark instead requires a working encoder when `--cross` is requested.

```sh
uv sync --locked --extra train --extra app --extra retrieval --extra rerank --extra dspy
.venv/bin/python -m learned_retrieval_policy.search.benchmark --embedder fastembed --cross
```

Local CPU run on the same 24 questions and 36 passages with BGE-small-en-v1.5, ten retained candidates and loaded models. The reranking rows rerank every hybrid pool independently of policy decisions. Relevance means **any annotated facet support**, not sufficiency for an answer.

| Strategy | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 75.0% | 95.8% | 95.8% | .854 | 4.8 | 6.0 |
| Hybrid | 79.2% | 91.7% | 95.8% | .861 | 5.3 | 6.2 |
| Hybrid + joint coverage | 70.8% | 91.7% | 95.8% | .809 | 15.6 | 16.9 |
| Hybrid + MiniLM | 87.5% | 95.8% | 95.8% | .917 | 91.3 | 109.9 |

Each hybrid run scored 864 chunks lexically. Joint coverage embedded 48 additional facets; MiniLM scored 240 query-passage pairs. The small sample and higher latency favor keeping dense retrieval and joint coverage as defaults. The benchmark prints its corpus/query digest, encoder revision and operation counts.

Phase 4–5 verification: `LRP_TEST_DATABASE_URL=... .venv/bin/python -m unittest discover -s tests -q` passed 34 tests including the disposable PostgreSQL integration test. The tests cover action transitions, citation scope, budget exhaustion, fallback, rank ties and trace persistence.

### Phase 6: Laya compatibility and archived shadow replay

`GET /v1/policies` reports Laya as unavailable for selection and `live_compatibility.status` as `incompatible`. The application has a query, ranked chunks and facet scores. It cannot reconstruct the original graph distances, episode mentions, evidence references, intent route, regime or retain-boundary state. Live requests record this gap without contacting a sidecar. Historical v6 remains rejected for deployment.

The optional `policies/laya.py` probe requires a separately operated loopback sidecar. It sends already-rendered, unredacted historical states from a local archive. `policies/laya_state.py` checks the digest of the original instructions and ordered five criteria. Neither the checkpoint nor the private archive is distributed here.

```sh
.venv/bin/python -m learned_retrieval_policy.policies.laya \
  --url http://127.0.0.1:8001 --archive "$ARCHIVE" --checkpoint "$WEIGHTS"
```

The archive is JSON with `instructions`, `criteria`, `temperature` (fitted scalar), `archive_temperature` (historical evaluator) and `rows` containing `state_rich` and legal `probs`. Standard output contains one state-free JSON record per row. The probe checks health, backend and checkpoint identity, then posts `questions.next_action` to `/v1/systemone`. It masks `traverse` and `escalate` **after** scoring, normalizes by action name and rejects zero legal mass. The backend applies its fitted scalar once. Only the archived reference is rescaled for comparison: normalize `p_archive ** (T_archive / T_fitted)`. The wire rounds to four decimal places; require matching argmax and maximum absolute error ≤ 0.00025.

Local Torch CPU smoke check, first eight archived rows per checkpoint. v3.1 uses its masked held-out archive; v6 uses the same eight historical cases across all seeds. The evaluator's five-choice temperature was 1.76015186. These are parity checks, not a fresh accuracy study.

| Checkpoint | Fitted T | Matched actions | Max aligned error | Median round trip |
|---|---:|---:|---:|---:|
| v3.1 | 1.7674 | 8/8 | .0000671 | 1.97 s |
| v6 / 20260925 | 1.6253 | 8/8 | .0001096 | 1.83 s |
| v6 / 20260926 | 1.2056 | 8/8 | .0000716 | 1.73 s |
| v6 / 20260927 | 1.2438 | 8/8 | .0000850 | 1.71 s |

The v3.1 GGUF backend has a digest-checking adapter but was not tested. No v6 GGUF parity is claimed.

### Phase 7: paired answer evaluation

Run the complete controller offline, including a temporary synthetic policy trained with seed 42, without any API keys or existing checkpoint:

```sh
uv run --locked --extra train --extra serve learned-retrieval-policy replay --output runs/fixture
```

Use a new directory for each run. `manifest.json` freezes the dataset, split, corpus and model identities, code and prompt hashes, budget, calibration and scoring protocol. `traces.jsonl` records each case and policy without raw text. `report.json` and `report.md` compare always-stop, fixed-depth (retrieve once then stop), joint coverage and Transformer. The eight-question museum fixture uses a deterministic simulated extractor; it checks control flow, not model quality.

For real data, prepare a local derivative of [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) from the [pinned distractor validation split](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab). The preparation command joins sentences, retains answers and supporting titles, and selects eight bridge and eight comparison questions with disjoint title sets. The first four of each family form local development, the rest local test. Both search the same 160-passage corpus. This is not the official test set.

```sh
uv run --locked --extra hotpot learned-retrieval-policy prepare-hotpot --version v1
# Export DSPY_MODEL and the relevant provider settings first.
uv run --locked --extra train --extra serve --extra retrieval --extra dspy \
  learned-retrieval-policy replay --protocol v1 --hotpot runs/hotpot-v1.json --split dev \
  --embedder fastembed --output runs/hotpot-dev
```

Protocol v1 and `hotpot-v1` are kept for reproducing this first study; Phase 7b below supersedes them. `--checkpoint` selects existing weights. `--cached` primes a generator cache before timing, then disallows misses; priming makes real calls. Cached token counts represent uncached equivalents. `--usd-per-million-tokens` sets a blended estimated rate (default zero for local inference, excluding hardware and power). Unreported usage is flagged. Never compare cached latencies to uncached ones.

The [frozen protocol](src/learned_retrieval_policy/experiments/protocol.json) requires mean answer F1 within 0.02 of always-stop and at least 10% fewer searches than fixed-depth. Abstentions and failures score zero. EM/F1 compare the full answer without citation markers to the short reference; verbosity can reduce both. Citation support measures the fraction of citations pointing to annotated titles, separately from the generator's quote and entailment checks. Each selected HotpotQA question has two supporting titles: the current rank-one generation contract caps final support recall at 50%. The report also measures retained-pool recall, action counts, termination reasons, token usage, latency and paired differences by family. Development and simulated runs cannot qualify a policy for promotion.

First local development run (8 questions, BGE-small, primed cache, `qwen3-4b-synth` via Ollama): every policy scored 0% EM and ≤1.9% F1. The bottleneck is generation, not the policy. The 4B model often returned one claim instead of the required two, which the parser rejects (`invalid_output`). Two-hop bridge answers also rarely fit within one passage. Retained-pool recall was 87.5%. Fixed-depth also hit `no_new_evidence` twice. The v1 test split was never run; Phase 7b replaced the study.

### Phase 7b: fair generation contract and held-out comparison

Phase 7 could not separate decision quality from generation failures. Phase 7b fixed the answer contract, used a stronger generator and evaluated 300 held-out questions once under a protocol committed before the test run (`348cf16`).

| Setting | Value |
|---|---|
| Data | `hotpot-v2`: 400 HotpotQA distractor questions (dev 50 + 50, test 150 + 150 bridge/comparison), disjoint context titles, 4,000 passages |
| Generator | `openrouter/google/gemma-4-31b-it`, temperature 0, seed 0, JSON mode, routed only to providers honouring all parameters |
| Context | Final top three passages; two quote-checked claims plus a short answer; a separate verifier call |
| Retrieval | BGE-small dense, pool of ten, Platt mapping fitted only on the bundled two-fact benchmark |
| Statistics | 10,000-sample paired bootstrap on F1, exact McNemar on EM |

```sh
uv run --locked --extra hotpot learned-retrieval-policy prepare-hotpot     # writes runs/hotpot-v2.json
export DSPY_MODEL=openrouter/google/gemma-4-31b-it OPENROUTER_API_KEY=...
uv run --locked --extra train --extra serve --extra retrieval --extra dspy \
  learned-retrieval-policy replay --hotpot runs/hotpot-v2.json --split test \
  --embedder fastembed --checkpoint runs/example/policy.pt \
  --calibrator runs/calibration-bge/calibrator.json \
  --cached --cache-dir runs/cache-v2 --workers 6 --output runs/v2-test-top_k
```

`--cache-dir` persists successful responses (keyed by model, prompt-file hash and exact inputs) and corpus vectors. Cache misses and retries can incur charges. Latency and cost are reported as uncached equivalents from the original calls. Phase 7b's `--max-usd` checks reported successful-call spend before dispatch (default $5); concurrent calls can overshoot. Calibrate with `validate-scores --embedder fastembed --output runs/calibration-bge`.

**Held-out test results (300 questions per policy)**, from [`results/phase7b/test-top_k`](results/phase7b/test-top_k/report.md):

| Policy | EM | F1 | ΔF1 vs always-stop [95% CI] | EM McNemar p | Answered | Searches | USD / 1k questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 40.3% | **45.3%** | — | — | 54.3% | 0.90 | 0.26 |
| fixed-depth | 34.0% | 39.9% | −0.054 [−0.097, −0.013] | 0.003 | 49.0% | 1.80 | 0.29 |
| joint coverage | 35.0% | 40.7% | −0.047 [−0.086, −0.008] | 0.007 | 48.7% | 2.33 | 0.31 |
| Transformer | 35.0% | 40.7% | −0.047 [−0.088, −0.006] | 0.011 | 48.7% | 2.46 | 0.31 |

No adaptive policy met the protocol targets: each lost about five F1 points with confidence intervals excluding zero, and used more searches. The Transformer recommended retrieve 702 times, stop 29 times and rerank 5 times; 228 of 300 requests exhausted the policy budget. A successful merge replaces the third passage. Context support recall fell from 78% to about 74%, while pool recall stayed near 85.5% (85.3% for the heuristic). Similar aggregate recall can hide gains and losses on individual questions.

**Ablation: generator sees only rank one** ([`results/phase7b/test-rank_one`](results/phase7b/test-rank_one/report.md)). Always-stop F1 falls from 45.3% to 3.5%, and 203 of 300 requests abstain with `missing_support`. This implicates single-passage generation as a major bottleneck under Gemma; Phase 7 also used a different model and sample.

**Remaining losses are generation and verification.** Always-stop abstains on 46%: missing support (34), the planner rejecting the question as not two-fact (29), quote mismatches (23), verifier rejections (24), empty answers (14), unparseable output (9) and provider errors (4). When it answers, EM is 74% and 97% of citations point to annotated supporting titles. Phase 10 targets these steps with DSPy optimisation.

Three dev runs (`results/phase7b/dev/`) found and fixed mechanical problems before the test split was touched: a provider ignoring JSON mode, abstention on non-executable actions, a merge that displaced supporting passages, temperature-0 reformulations repeating themselves and a cache key that omitted the prompt text. All are listed as dated amendments in [protocol v2](src/learned_retrieval_policy/experiments/protocol-v2.json). The five replay manifests record **$0.41** for successful uncached calls. They aggregate provider counts, including calls with unknown provider.

### Phase 8: when would another action help?

On 79 development questions with all three outcomes, stopping immediately scored **51.1% F1**. Choosing the best action in hindsight scored **59.1%**. Only eight decisions accounted for that gain: five extra searches and three reranks. On training data, only 18 of 501 decisions improved on stopping.

| First action or rule (dev) | F1 | Searches | Utility | Gap to oracle [paired 95% CI] |
|---|---:|---:|---:|---:|
| Always stop | 51.1% | 1.00 | .511 | .074 [.026, .131] |
| Fixed depth | 44.6% | 2.00 | .346 | .239 [.171, .316] |
| Joint coverage | 45.8% | 1.78 | .380 | .205 [.139, .280] |
| Always rerank | 20.0% | 1.00 | .200 | .386 [.284, .489] |
| Hindsight oracle | 59.1% | 1.06 | .585 | — |

Utility subtracts 0.10 per extra search. Every branch stops after at most one extra action. These are complete-case development estimates, not Phase 7b test scores. The oracle can see which answers succeeded; a learned policy has to predict those rare wins from pre-decision evidence. The [dataset card, labels and report](results/phase8/README.md) include exclusions, ties, examples and sensitivity to the search penalty.

### Phase 9: local CPU training on measured outcomes

The best learned model **tied always-stop** on development utility. Across 20 fits, none identified a case where changing the first action improved utility. The 400 fitting examples included only 14 such cases. This result is a reason to keep the simple baseline for this comparison, not evidence that adaptive retrieval cannot work.

| Model | Mean dev regret ↓ | Utility gain vs stop | Mean CPU fit |
|---|---:|---:|---:|
| Always-stop | .07413 | — | — |
| Logistic regression | .07666 | −.00253 | 5 ms |
| Gradient-boosted trees | .07413 | .00000 | 282 ms |
| Transformer | .07767 | −.00354 | 466 ms |
| Transformer + LoRA | .07894 | −.00481 | 747 ms |

```sh
uv run --locked --extra train --extra outcomes python -m learned_retrieval_policy.experiments.outcomes
```

The run takes the [Phase 8 labels](results/phase8/README.md) directly and writes per-seed models and metrics to a new `runs/phase9` directory (override with `--output`). No model download, API key or GPU is required. See the [model card](results/phase9/README.md) and [per-seed results](results/phase9/report.json). This is an offline development comparison; no Phase 9 candidate has been evaluated on test.

### Phase 10: DSPy GEPA prompt optimization

GEPA rewrote the planning and grounded-answer instructions on a Modal CPU container ($0.40 of API calls, 23 minutes). Retrieval, the verifier and the quote checks stayed frozen. On 300 preregistered test questions, averaged over three independent draws per arm, **F1 rose from 44.4% to 49.0% (+4.6 points, 95% CI +1.6 to +7.6)**, and answers given rose from 54% to 61%. Cited support stayed within the 2-point limit. The gain varied between draws (+0.8, +3.3, +9.6 points), so its size is uncertain. A first protocol selected the baseline from one noisy dev run each; both protocols and the reason for the change are on record in the [Phase 10 results](results/phase10/README.md).

```sh
modal run --detach modal_optimize.py --cap 6          # GEPA on Modal (OPENROUTER_API_KEY exported)
learned-retrieval-policy replay --protocol v4 --split test --draw 0 \
  --instructions results/phase10/instructions.json ...  # repeat per draw and for the baseline
learned-retrieval-policy compare-instructions --baseline runs/b-{0,1,2} --candidate runs/c-{0,1,2}
```

### Phase 12a: finance retrieval benchmark (TAT-QA)

All 2,756 TAT-QA contexts (CC BY 4.0) are pooled into one 15,910-chunk corpus, so each question must find its evidence among every company's tables and paragraphs. On 1,668 dev questions, dense BGE-small reaches **29.1% recall@3**, below BM25 (34.6%); a hybrid reaches 37.0%. Searching only the question's own context gives 92%. Only 7.6% of questions name something particular to one report, so part of the gap is ambiguity no retriever can fix; on those identifying questions dense recall@3 is 63.5%. The Phase 10 prompts did not transfer (−3.6 F1): the two-fact planner rejects about half of TAT-QA questions. Details: [Phase 12a results](results/phase12a/README.md).

```sh
learned-retrieval-policy tatqa baseline       # downloads the pinned data, no API key needed
learned-retrieval-policy tatqa specificity    # Gemma labels (OPENROUTER_API_KEY)
learned-retrieval-policy tatqa transfer
```

### Independent finance retraining

Inference requires neither Modal nor retraining. To repeat the selected
training configuration with your own Modal account, use a fresh clone with
Python 3.11 and configured Modal credentials. These commands download the
source data and base model, mine training triplets locally, then launch **one
paid L4 fit** and a development evaluation. The Modal job receives the triplets
and dataset splits. The `cloud` extra is only needed for Modal.

```sh
uv sync --locked --python 3.11 --extra finetune --extra retrieval --extra cloud --extra app --extra train --extra finance --extra dspy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
.venv/bin/python -c "from pathlib import Path; from learned_retrieval_policy.finance import finetune; print(finetune.mine(Path('runs/tatqa'), Path('runs/phase12b/triplets.jsonl')))"
# Compare the triplet hash to the protocol before starting the paid job.
.venv/bin/modal run modal_finetune.py --stage reproduce
```

Compare the triplet hash to the [frozen protocol](src/learned_retrieval_policy/experiments/protocol-12b.json).
The command downloads the encoder, `weights.sha256`, development scores
and training metadata to a new `runs/phase12b/reproduce-…` directory.
Set `RUN` to the printed path. Only use trusted Sentence Transformers exports.

```sh
RUN=runs/phase12b/reproduce-REPLACE_WITH_RUN_ID
export FINANCE_MODEL_SHA256="$(cat "$RUN/weights.sha256")"
export FINANCE_SEARCH_DIR="$RUN/serve"
.venv/bin/python -m learned_retrieval_policy.finance.search \
  --model-dir "$RUN/model" --model-sha256 "$FINANCE_MODEL_SHA256" --output "$FINANCE_SEARCH_DIR"
FINANCE_LIVE=0 .venv/bin/python -m learned_retrieval_policy.finance.launch
```

This rebuilds all passage vectors. The snapshot records the independent
checkpoint hashes and training metadata in `provenance.json`. Keep the digest
exported when serving it. Unset both variables to return to the published
checkpoint. The original comparison scripts retain their frozen digest checks;
new models do not inherit published scores. For another compatible export,
compute the expected digest independently from its trusted `model.safetensors`.

### Phase 12b: fine-tuning a finance embedder

A contrastive Matryoshka fine-tune of `bge-small-en-v1.5` on 17,643 TAT-QA training pairs with mined hard negatives, on Modal L4 GPUs for about $1. On 1,663 preregistered test questions over the pooled corpus, **recall@5 rose from 33.2% to 51.1%** (+17.9 points, 95% CI +15.8 to +19.9), with all three seeds passing the gate. The gain holds when questions overlapping the training data are excluded. The fine-tuned model at 64 dimensions (45.4%) beats the base model at 384 (33.2%), and BM25 fusion no longer adds anything. Details: [model card and results](results/phase12b/README.md).

```sh
uv run --extra finetune python -c "from pathlib import Path; from learned_retrieval_policy.finance import finetune; finetune.mine(Path('runs/tatqa'), Path('runs/phase12b/triplets.jsonl'))"
modal run modal_finetune.py --stage dev     # 12 fits + base on L4 GPUs
modal run modal_finetune.py --stage test --run-id <id>   # after committing results/phase12b/selection.json
```

### Finance answer path: does better retrieval give better answers?

A new answer program for financial reports plans 1–3 requirements, cites table cells or verbatim quotes, and computes arithmetic in code from an expression over the cited cells, so every number traces back to the report. On 300 preregistered TAT-QA test questions over the pooled corpus, with three draws per arm, **the Phase 12b fine-tuned embedder raised answer F1 from 27.1% to 40.3% (+13.1 points, 95% CI +8.9 to +17.5)**. With the question's own context the program reaches 74.1%. The same comparison on dev showed only about +3 points, so the size is uncertain. The main remaining failure: 41% of answers cite another company's report, because most TAT-QA questions do not name their company. Details: [finance results](results/finance/README.md).

```sh
learned-retrieval-policy finance run --arms tuned base own --split dev --size 100 --draws 3 --output runs/finance/dev
```

## Serve the policy

After training, start the FastAPI server from the repository root:

```sh
uv run --extra train --extra serve uvicorn learned_retrieval_policy.api:create_app --factory
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or use the Python client from another terminal:

```sh
uv run --extra train --extra serve python -m learned_retrieval_policy.client .1 .1 .9 .95 .2 .3
```

`GET /health` identifies the loaded checkpoint. `POST /v1/decide` accepts `{"documents":[[0.1,0.1],[0.9,0.95],[0.2,0.3]]}` and returns its action, probabilities and model ID. The server loads weights once per worker. Set `POLICY_CHECKPOINT` before startup to serve another synthetic checkpoint. The client itself needs only the `serve` extra; the commands keep both extras installed in a shared environment.

## Run training on Modal

The optional [Modal runner](modal_train.py) starts one CPU job per seed, persists outputs to the `learned-retrieval-policy-runs` volume and downloads them to `runs/modal/<run-id>/<seed>/`. Each job generates its own synthetic inputs. This small model uses one CPU thread; the original GPU study is a separate experiment.

```sh
uv run --extra cloud modal setup
uv run --extra cloud modal run modal_train.py --seeds 42,43,44 --epochs 12
```

The second command uses your Modal account and may incur charges. Use the downloaded `policy.pt` with `predict --checkpoint` or the server. Each seed changes both the data and the training randomness, so the resulting spread measures whole-experiment variability.

## Native scoring experiment

[Phase N7: retrieval gate](results/phaseN/README.md#n7--retrieval-gate) passed. An INT8 scan over 128 dimensions followed by full FP32 rescoring of 25 candidates sped up median search **8.24–8.90×** versus optimized NumPy at 100k synthetic vectors. On 1,663 previously used TAT-QA test questions, Recall@5 changed from 51.06% to 50.79% (−0.27 percentage points, paired 95% CI −0.66 to +0.12), within the one-point tolerance. These are retrieval results; answer generation was excluded.

[Phase N1: corpus search](results/phaseN/README.md) compares full sorting with deterministic NumPy partial top-k. Median search time fell from 1.33 to 0.71 ms on 15,910 TAT-QA vectors and from 106.77 to 36.84 ms on a synthetic million-vector workload. These timings exclude query encoding.

[Phase N2: scalar C++17 search via Cython](results/phaseN/README.md#n2--scalar-c17-reference) matched all 1,152 ordered top-five comparisons. Optimized NumPy was faster at every size and remains the default.

[Benchmark C++17 via Cython against NumPy](docs/related-work.md#native-scoring-benchmark) for the six scores upstream of the model. The compiled kernel won on single queries but lost on larger batches on the development machine. It stays optional.

## Conclusion of the decision-model track

The follow-up studies (phases 7b–9) measured answer quality alongside search cost on preregistered held-out questions, built outcome-derived labels and measured the ceiling for any first decision. Always stopping remained the best policy: adaptive policies lost about five F1 points on test, and models trained on real outcomes captured none of the rare opportunities. The track is closed; see the [case study](docs/decision-policy-case-study.md). Later phases target generation quality (DSPy GEPA), finance embeddings and native retrieval.

[Training and historical audit](docs/study.md) · [Related ML and retrieval projects](docs/related-work.md)
