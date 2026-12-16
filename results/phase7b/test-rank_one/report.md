# hotpot-v2 / test · context rank_one · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 2.3% | 3.5% | +0.000 [+0.000, +0.000] | 1.000 | 7.0% | 42.0% | 0.90 |
| fixed-depth | 0.0% | 0.2% | -0.033 [-0.054, -0.016] | 0.016 | 0.3% | 0.8% | 1.81 |
| heuristic | 1.7% | 1.9% | -0.016 [-0.032, -0.002] | 0.625 | 3.0% | 7.5% | 2.35 |
| transformer | 0.3% | 0.6% | -0.029 [-0.048, -0.014] | 0.031 | 1.7% | 5.7% | 2.46 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 85.5% | 95.2% | 1300 | 4244 | 323590 | 0.0459 | met |
| fixed-depth | 85.2% | 100.0% | 1939 | 4956 | 405289 | 0.0546 | not met |
| heuristic | 84.8% | 88.9% | 2445 | 5445 | 453398 | 0.0630 | not met |
| transformer | 84.8% | 80.0% | 2485 | 5670 | 463926 | 0.0637 | not met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 203, provider_error 18, not_two_facets 29, unknown_citation 1, invalid_output 5, unsupported_answer 2, unsupported_claim 14, stop 21, quote_mismatch 1, missing_answer 6 (forced stops: none)
- fixed-depth: missing_support 259, not_two_facets 29, invalid_output 5, unsupported_claim 2, stop 1, provider_error 3, unsupported_answer 1 (forced stops: no_new_evidence 3)
- heuristic: missing_support 240, not_two_facets 29, invalid_output 4, provider_error 8, unsupported_claim 6, stop 9, missing_answer 3, quote_mismatch 1 (forced stops: no_new_evidence 4, policy_budget 212, invalid_output 5)
- transformer: missing_support 248, not_two_facets 29, invalid_output 4, provider_error 5, unsupported_claim 5, missing_answer 3, stop 5, quote_mismatch 1 (forced stops: no_new_evidence 4, policy_budget 232, invalid_output 5, repeated_state 1)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000, fixed-depth -0.065, heuristic -0.030, transformer -0.057
- comparison: always-stop +0.000, fixed-depth -0.002, heuristic -0.002, transformer -0.002
