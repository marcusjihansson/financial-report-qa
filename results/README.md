# Cross-study analysis and evaluation limits

This directory collects the frozen aggregate reports across every phase of the project. Every table below is computed directly from the checked-in JSON files by [`scripts/analyze_results.py`](../scripts/analyze_results.py) with no downloads, private traces or API calls:

```sh
python3 scripts/analyze_results.py
python3 scripts/analyze_results.py --json
```

## Study index

| Study | Scope | Report |
|---|---|---|
| Phase 7b | Paired HotpotQA policy replay (always-stop vs. adaptive policies) | [phase7b/test-top_k/report.md](phase7b/test-top_k/report.md) |
| Phase 8 | Counterfactual first-decision outcome labels and hindsight oracle ceiling | [phase8/README.md](phase8/README.md) |
| Phase 9 | Local CPU first-decision models trained on Phase 8 regret vectors | [phase9/README.md](phase9/README.md) |
| Phase 10 | DSPy GEPA instruction optimization on HotpotQA (three draws per arm) | [phase10/README.md](phase10/README.md) |
| Phase 12a | Open-corpus TAT-QA retrieval baseline, question specificity and prompt transfer | [phase12a/README.md](phase12a/README.md) |
| Phase 12b | Contrastive Matryoshka fine-tune of `bge-small-en-v1.5` on TAT-QA | [phase12b/README.md](phase12b/README.md) |
| Finance E2E | End-to-end financial QA with cell citations and verified arithmetic | [finance/README.md](finance/README.md) · [demo checks](finance/demo.md) |
| Phase N | Native C++17 SIMD/INT8 CPU retrieval cascade vs. NumPy, FAISS, pgvector and `bm25s` | [phaseN/README.md](phaseN/README.md) |

---

## 1. Why the finance F1 gain looked small on dev (+2.5–3.2pp) and larger on test (+13.1pp)

Because abstained runs score zero, overall F1 satisfies the exact identity $\text{F1} = p \cdot q$, where $p$ is the answered rate and $q$ is F1 conditioned on answering. Applying a Kitagawa decomposition splits $\Delta \text{F1}$ cleanly into a **coverage effect** $\Delta p \cdot \bar{q}$ and a **conditional quality effect** $\bar{p} \cdot \Delta q$:

| Split | n × draws | Gold@5 Δ | Wrong ctx Δ | Answered Δ | F1 (ans) Δ | Coverage | Quality | Total ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev-hand` | 100 × 3 | +22.0pp | −13.8pp | −1.7pp | +7.1pp | −0.9pp | +4.0pp | +3.2pp |
| `dev-gepa` | 100 × 3 | +22.0pp | −11.7pp | −3.0pp | +7.0pp | −1.6pp | +4.1pp | +2.5pp |
| `test-gepa` | 300 × 3 | +21.3pp | −14.7pp | +11.1pp | +11.3pp | +5.5pp | +7.6pp | +13.1pp |

Retrieval lift (+21–22pp), wrong-context reduction (−12 to −15pp) and conditional answer quality (+7 to +11pp) moved consistently on both splits. The gap came from **coverage**:

| Split | `missing_support` (base → tuned) | `cell_mismatch` (base → tuned) | `unsupported_claim` (base → tuned) |
|---|---:|---:|---:|
| `dev-hand` | 26.7% → 26.7% | 1.0% → 5.0% | 5.3% → 4.0% |
| `dev-gepa` | 26.0% → 28.0% | 0.7% → 3.7% | 4.7% → 5.3% |
| `test-gepa` | 24.9% → 17.0% | 0.8% → 1.8% | 5.4% → 3.3% |

On the 100-question dev subset, surfacing more financial tables increased `cell_mismatch` abstentions fivefold while `missing_support` stayed flat, dragging coverage negative and offsetting part of the +4.1pp quality lift. On the 300-question test subset, `missing_support` fell by 7.9pp so coverage added +5.5pp on top of the +7.6pp quality gain. Treat the test estimate as "fine-tuned retrieval clearly helps, with uncertain magnitude" rather than a precise +13pp lift.

---

## 2. Search-only speedup vs. end-to-end latency (Amdahl budget)

Phase N's **8.24–8.90×** headline speedup measures vector search alone on 100k pre-encoded vectors. Composing the separate CPU query-encoding median (`12.531 ms`, [`phaseN/baseline.json`](phaseN/baseline.json)) with the paired search medians ([`phaseN/faiss-200.json`](phaseN/faiss-200.json), [`phaseN/cascade-scale.json`](phaseN/cascade-scale.json)) shows where the kernel actually matters:

| Corpus rows | NumPy p50 | VNNI p50 | Search speedup | Encode + NumPy | Encode + VNNI | Implied speedup |
|---|---:|---:|---:|---:|---:|---:|
| 15,910 (real) | 0.958 ms | 0.209 ms | 4.58× | 13.489 ms | 12.740 ms | **1.06×** |
| 100,000 (synthetic) | 6.831 ms | 0.829 ms | 8.24× | 19.363 ms | 13.361 ms | **1.45×** |
| 1,000,000 (synthetic) | 57.493 ms | 8.811 ms | 6.53× | 70.025 ms | 21.343 ms | **3.28×** |

These `Encode + Search` sums are an Amdahl model built from separate medians, not directly measured end-to-end request medians, and live LLM generation adds seconds on top. At 15,910 passages, single-request latency is dominated by query encoding (12.5 ms) and generation; the INT8 cascade pays off mainly at larger corpora (≥100k–1M rows), in high-concurrency pre-encoded search (`3,335 → 15,352` four-worker qps at 15,910 rows), or when CPU memory bandwidth is constrained (scanning 132 MB of INT8 prefixes instead of 1,536 MB of FP32 per 1M rows, while holding 1,668 MB resident for FP32 rescoring). The next real single-request latency lever is query encoding (quantized ONNX/INT8 encoder or query caching), not further search optimization.

---

## 3. Error budget to the ceiling and unmeasured fintech risks

On the 300 test questions (900 runs per arm), `tuned` still trails the `own`-context ceiling by **33.8pp** (`[+28.6, +39.2]`):

| Arm | F1 | Answered | F1 when answered | Wrong-context answers | Gold in top 5 |
|---|---:|---:|---:|---:|---:|
| `base` | 27.1% | 62.1% (559/900) | 43.7% | 313/559 (56.0%) | 38.3% |
| `tuned` | 40.3% | 73.2% (659/900) | 55.0% | 272/659 (41.3%) | 59.7% |
| `own` (ceiling) | 74.1% | 87.1% (784/900) | 85.1% | 0/784 (0.0%) | 99.3% |

Decomposing `tuned → own` gives **+9.7pp** from higher coverage and **+24.1pp** from higher conditional quality. Because only **7.6%** of dev questions (`126 / 1,668`) and **7.3%** of test questions (`22 / 300`) identify their report, most of that 33.8pp gap is structural ambiguity across pooled filings rather than retriever quality.

**Unmeasured in committed artifacts (must be closed before any real-world deployment):**

1. **Units and scale:** [`tatqa_score`](../src/learned_retrieval_policy/finance/transfer.py) strips scale words (`thousand`, `million`, `billion`, `percent`) and omits TAT-QA's official `scale` label. Confusing thousands with millions would score as correct here while failing badly in a financial product.
2. **Arithmetic operand order:** [`VerifyFinance`](../src/learned_retrieval_policy/finance/answer.py) inspects the question, requirements and cited evidence, but not the arithmetic expression itself. A swapped subtraction (`e2 - e1` instead of `e1 - e2`) can pass every automated check with two valid citations.

---

## 4. Split reuse and what an independent pilot requires

Every phase froze its selection rule and test protocol before scoring test, but two test splits were reused across sequential phases:

| Phase | Dataset | Split | n | Reused test? | Protocol | Outcome |
|---|---|---|---:|---|---|---|
| Phase 7b | `hotpot-v2` | test | 300 | no | `answer-v2` | always-stop 45.3% F1; Transformer 40.7% |
| Phase 8 | `hotpot-first-v1` | train + dev | 580 | no | `hotpot-first-v1` | 501 train, 79 dev complete cases |
| Phase 9 | `hotpot-first-v1` | dev | 79 | no | `hotpot-first-v1` | best = boosted trees; `beats_stop = False` |
| Phase 10 | `hotpot-v2` | test | 300 | **yes** | `answer-v4` | F1 44.4% → 49.0% (gate passed) |
| Phase 12a | TAT-QA (`870accc4`) | dev | 1,668 | no | `finance-12a` | 15,910 pooled chunks |
| Phase 12b | TAT-QA (`870accc4`) | test | 1,663 | no | `finance-12b` | Recall@5 33.2% → 51.1% (seed 0) |
| Finance E2E | TAT-QA (`870accc4`) | test | 300 | **yes** | `finance-answer-v1` | F1 27.1% → 40.3% (Δ +13.1pp) |
| Phase N7 | TAT-QA (`870accc4`) | test | 1,663 | **yes** | `native-retrieval-v1` | Recall@5 51.06% → 50.79% (Δ −0.27pp) |

Because TAT-QA test was evaluated in Phase 12b, Finance E2E and Phase N7, these numbers do not constitute independent out-of-distribution replication. Validating a real pilot requires:

- **Fresh filings outside TAT-QA** (e.g., newer annual reports with real PDF/table-extraction noise rather than clean benchmark JSON tables).
- **Document-scoped retrieval and disambiguation UX:** bind queries to the user's open filing or metadata filter, and ask the user to choose when multiple issuers match.
- **Scale- and expression-aware verification:** extract table units explicitly, enforce scale consistency before arithmetic, and pass the expression and unit to the verifier.
- **Joint operational metrics:** evaluate supported-answer accuracy alongside wrong-report rate, abstention rate, end-to-end p95 latency (including encoding and LLM calls), cost per answered query and analyst verification time.
