# hotpot-v2 / dev · context top_k · primed · openrouter/google/gemma-4-31b-it

100 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 28.0% | 32.4% | +0.000 [+0.000, +0.000] | 1.000 | 39.0% | 68.5% | 0.80 |
| fixed-depth | 8.0% | 9.6% | -0.228 [-0.327, -0.135] | 0.000 | 12.0% | 51.5% | 1.55 |
| heuristic | 3.0% | 3.6% | -0.288 [-0.381, -0.198] | 0.000 | 5.0% | 46.5% | 1.92 |
| transformer | 2.0% | 2.0% | -0.304 [-0.398, -0.214] | 0.000 | 3.0% | 46.0% | 1.98 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 76.0% | 89.7% | 2110 | 6403 | 130557 | 0.0211 | met |
| fixed-depth | 76.0% | 75.0% | 1913 | 6995 | 109466 | 0.0169 | not met |
| heuristic | 76.0% | 60.0% | 1802 | 5639 | 75042 | 0.0106 | not met |
| transformer | 76.0% | 50.0% | 1814 | 5208 | 68149 | 0.0099 | not met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: invalid_output 24, stop 39, not_two_facets 7, missing_support 12, quote_mismatch 7, missing_answer 5, unsupported_claim 5, unsupported_answer 1
- fixed-depth: invalid_output 30, quote_mismatch 4, provider_error 2, not_two_facets 7, missing_support 33, unsupported_claim 3, stop 12, missing_answer 5, no_new_evidence 3, unsupported_answer 1
- heuristic: invalid_output 22, policy_budget 47, not_two_facets 7, missing_support 6, stop 5, repeated_query 10, missing_answer 1, no_new_evidence 2
- transformer: invalid_output 24, policy_budget 51, not_two_facets 7, missing_support 2, stop 3, repeated_query 10, missing_answer 1, no_new_evidence 2

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000, fixed-depth -0.103, heuristic -0.123, transformer -0.134
- comparison: always-stop +0.000, fixed-depth -0.353, heuristic -0.453, transformer -0.473
