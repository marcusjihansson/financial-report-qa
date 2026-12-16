# Hotpot-first-v1 · dataset card

This study asks how much a perfect **first decision** could improve on stopping
after dense retrieval. It does not bound multi-step policies, other rerankers or
other generators. Hindsight has access to the realized generation outcomes,
including lucky answers, so its gains need not be predictable from the features.

## Published artifacts

[Training labels](labels-train.jsonl.gz) and [development labels](labels-dev.jsonl.gz)
are gzip-compressed JSON Lines. The [report](report.json) includes SHA-256
hashes of the decompressed bytes, branch examples, missingness, penalty sweep
and paired intervals. The labels can be used without API access.

| Split | Sampled | No plan | Incomplete | Complete | Stop only | Stop/rerank tie | Retrieve only | Rerank only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 600 | 48 | 51 | 501 | 233 | 250 | 11 | 7 |
| Dev | 100 | 7 | 14 | 79 | 29 | 42 | 5 | 3 |

At λ = .10, the hindsight utility advantage over stopping was .025
[.013, .038] on train and .074 [.026, .131] on dev. All five penalties gave
the same tie-broken choices. Always predicting stop matches 483/501 training
targets (96.4%) while capturing none of the available improvement. Evaluate
utility regret as well as action counts. Complete cases include 228 bridge and
273 comparison questions on train, 36 and 43 on dev.

The ledger recorded $0.4261 in reported charges across 4,060 priced attempts.
174 provider errors and nine parse failures had no price. Including their
full reservations gives $10.31 against the $12 cap, not a billed total.

## Sampling and isolation

Source: [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018),
[pinned distractor data](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor).
The derived data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Sentences are joined, questions filtered and numerical state features and
counterfactual outcomes added. The repository excludes source passages, prompts,
generated text, credentials and response caches.

- Train: first 300 eligible questions of each type in file order from shard 0,
  exactly ten distinct context titles and two supporting titles per question.
  Search the resulting 6,000 passages. Exclude overlapping IDs, questions and
  titles against all of `hotpot-v2` and earlier selections (case and whitespace
  normalized for text). This is a balanced convenience sample, not the natural mix.
- Development: the 100 Phase 7b development questions, searching the same 4,000
  passages as Phase 7b. The shared validation index includes distractors and
  passages for other questions. No test question is forked or scored.
- Each question contributes at most one state. Replay the real controller with
  the same cached decomposition, dense BGE search and Platt mapping, checking
  that requirements, ranked IDs and numerical features agree before branching.
  Stop immediately, rerank the ten candidates by joint coverage, or perform one
  reformulation and merge. Always stop next. The heuristic picks only the first
  action here; it cannot search twice as in Phase 7b.

## Labels and statistics

`features` is the only model input: raw and mapped 3×2 facet scores, ranked
query similarities, three pairwise passage cosines, round and remaining policy
budget. Round and budget are constant in this first-decision study. ID and split
are for grouping. References, post-action ranks, citations, costs and outcomes
are unavailable to the policy. Tests vary the answer and support key while
holding inputs constant. An audit rejects duplicate IDs and extra feature fields.

Each local branch records F1, support recall, searches, token usage, provider
cost and latency (cache hits use original call durations). A failed plan yields
no state. Non-executed actions and infrastructure failures are missing, not
losses. Executed branches that abstain, including malformed generation, score
zero. Unknown token or cost totals remain unknown. Only complete triples enter
training and paired estimates; this can bias results toward easier requests.

Utility is short-answer F1 minus λ times extra searches (0 or 1). This uses
the search budget as a cost proxy, not dollars; local reranking has no extra
search charge. Choose the largest λ in {0, .01, .02, .05, .10} retaining
development oracle F1 within .002 of its unconstrained maximum. Apply that
same λ to training. Keep every maximizing action in `winners`; break ties in
order stop, rerank, retrieve. `action` is the tie-broken target. `regret` is
the utility shortfall per action, so tied alternatives have zero regret.
Intervals resample paired question-level gaps 10,000 times (seed 0, percentile
95%); they condition on λ and one response cache, excluding model and routing
variability. Development is used for selection, not promotion.

## Reproduce

From the project root, prepare `runs/hotpot-v2.json` and the BGE calibrator
as in Phase 7b. Export `OPENROUTER_API_KEY` before collection.

```sh
curl -fL https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet -o runs/train-0.parquet
export DSPY_MODEL=openrouter/google/gemma-4-31b-it DSPY_TIMEOUT_SECONDS=60
uv run --locked --extra train --extra serve --extra retrieval --extra hotpot --extra dspy \
  python -m learned_retrieval_policy.experiments.counterfactuals --workers 7
uv run --locked --extra train --extra serve python -m learned_retrieval_policy.experiments.labels
```

The collector validates both input hashes. `runs/phase8.sqlite` reserves $0.054
per uncached attempt against $12, including retries, based on the model context
limit and routing price ceilings. Reported costs replace reservations; unpriced
attempts retain them. Keep this ledger across restarts. The response cache lives
in `runs/hotpot-first-v1/`; failures are not persisted in that cache. Rebuilding
labels from the saved branch files is offline. Fresh inference can change results.
