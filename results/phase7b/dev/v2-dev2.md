# hotpot-v2 / dev · context top_k · primed · openrouter/google/gemma-4-31b-it

100 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 38.0% | 41.9% | +0.000 [+0.000, +0.000] | 1.000 | 50.0% | 78.5% | 0.92 |
| fixed-depth | 36.0% | 38.8% | -0.031 [-0.101, +0.038] | 0.791 | 46.0% | 73.0% | 1.82 |
| heuristic | 37.0% | 39.6% | -0.023 [-0.085, +0.040] | 1.000 | 47.0% | 73.5% | 1.61 |
| transformer | 36.0% | 39.2% | -0.027 [-0.090, +0.036] | 0.774 | 47.0% | 73.5% | 1.71 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 87.5% | 94.0% | 2503 | 5641 | 174917 | 0.0275 | met |
| fixed-depth | 88.0% | 94.6% | 3014 | 6627 | 190406 | 0.0302 | not met |
| heuristic | 88.0% | 94.7% | 3255 | 6198 | 199419 | 0.0315 | not met |
| transformer | 88.0% | 94.7% | 3350 | 6552 | 204105 | 0.0318 | not met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: stop 50, not_two_facets 8, quote_mismatch 12, missing_support 14, unsupported_claim 7, invalid_output 2, missing_answer 5, unsupported_answer 2 (forced stops: none)
- fixed-depth: stop 46, not_two_facets 8, unsupported_claim 10, missing_support 16, quote_mismatch 7, missing_answer 6, invalid_output 4, unsupported_answer 3 (forced stops: no_new_evidence 4, invalid_output 2)
- heuristic: stop 47, not_two_facets 8, missing_support 19, unsupported_claim 9, quote_mismatch 6, missing_answer 4, invalid_output 4, unsupported_answer 3 (forced stops: repeated_query 67, no_new_evidence 2, invalid_output 2)
- transformer: stop 47, not_two_facets 8, missing_support 18, unsupported_claim 9, quote_mismatch 6, missing_answer 5, invalid_output 4, unsupported_answer 3 (forced stops: repeated_query 75, policy_budget 1, no_new_evidence 2, invalid_output 2)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000, fixed-depth -0.050, heuristic -0.033, transformer -0.042
- comparison: always-stop +0.000, fixed-depth -0.012, heuristic -0.012, transformer -0.012
