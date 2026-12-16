# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 40.3% | 45.3% | +0.000 [+0.000, +0.000] | 1.000 | 54.3% | 78.3% | 0.90 |
| fixed-depth | 34.0% | 39.9% | -0.054 [-0.097, -0.013] | 0.003 | 49.0% | 73.8% | 1.80 |
| heuristic | 35.0% | 40.7% | -0.047 [-0.086, -0.008] | 0.007 | 48.7% | 74.5% | 2.33 |
| transformer | 35.0% | 40.7% | -0.047 [-0.088, -0.006] | 0.011 | 48.7% | 74.3% | 2.46 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 85.5% | 96.9% | 2596 | 7032 | 511275 | 0.0776 | met |
| fixed-depth | 85.5% | 97.6% | 3346 | 7594 | 582272 | 0.0863 | not met |
| heuristic | 85.3% | 97.3% | 3835 | 8339 | 614433 | 0.0935 | not met |
| transformer | 85.5% | 97.6% | 3956 | 8570 | 623400 | 0.0944 | not met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 34, stop 163, quote_mismatch 23, not_two_facets 29, missing_answer 14, unsupported_claim 17, invalid_output 9, unsupported_answer 7, provider_error 4 (forced stops: none)
- fixed-depth: missing_support 48, stop 147, not_two_facets 29, unsupported_claim 22, missing_answer 18, invalid_output 9, unknown_citation 2, unsupported_answer 4, quote_mismatch 19, provider_error 2 (forced stops: no_new_evidence 3, invalid_output 3)
- heuristic: missing_support 48, stop 146, quote_mismatch 22, not_two_facets 29, unsupported_claim 22, missing_answer 13, invalid_output 9, unsupported_answer 5, unknown_citation 1, provider_error 5 (forced stops: no_new_evidence 4, policy_budget 209, invalid_output 9)
- transformer: missing_support 48, stop 146, quote_mismatch 22, not_two_facets 29, unsupported_claim 21, missing_answer 13, invalid_output 9, unsupported_answer 5, provider_error 6, unknown_citation 1 (forced stops: no_new_evidence 4, policy_budget 228, invalid_output 9, repeated_state 1)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000, fixed-depth -0.046, heuristic -0.050, transformer -0.050
- comparison: always-stop +0.000, fixed-depth -0.063, heuristic -0.043, transformer -0.043
