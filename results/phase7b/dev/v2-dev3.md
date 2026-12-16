# hotpot-v2 / dev · context top_k · primed · openrouter/google/gemma-4-31b-it

100 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 37.0% | 41.8% | +0.000 [+0.000, +0.000] | 1.000 | 51.0% | 77.0% | 0.91 |
| fixed-depth | 31.0% | 36.2% | -0.056 [-0.142, +0.026] | 0.238 | 42.0% | 71.5% | 1.82 |
| heuristic | 33.0% | 35.8% | -0.060 [-0.130, +0.005] | 0.388 | 43.0% | 71.5% | 2.25 |
| transformer | 33.0% | 36.5% | -0.053 [-0.122, +0.012] | 0.388 | 44.0% | 71.5% | 2.42 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 86.5% | 94.1% | 2396 | 6510 | 180160 | 0.0274 | met |
| fixed-depth | 87.0% | 95.2% | 3064 | 7448 | 195518 | 0.0284 | not met |
| heuristic | 87.0% | 95.3% | 3526 | 6984 | 208659 | 0.0300 | not met |
| transformer | 87.0% | 94.3% | 3684 | 7153 | 214641 | 0.0308 | not met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: stop 51, not_two_facets 7, quote_mismatch 6, unsupported_claim 12, missing_support 15, missing_answer 5, invalid_output 2, unsupported_answer 2 (forced stops: none)
- fixed-depth: stop 42, invalid_output 5, not_two_facets 7, unsupported_claim 9, quote_mismatch 12, missing_support 18, missing_answer 6, unsupported_answer 1 (forced stops: no_new_evidence 6)
- heuristic: stop 43, invalid_output 3, not_two_facets 7, missing_answer 5, missing_support 20, unsupported_claim 11, quote_mismatch 5, provider_error 3, unsupported_answer 3 (forced stops: policy_budget 65, invalid_output 1, no_new_evidence 3)
- transformer: stop 44, invalid_output 3, not_two_facets 7, missing_support 22, unsupported_claim 10, quote_mismatch 4, missing_answer 3, provider_error 3, unsupported_answer 4 (forced stops: policy_budget 73, invalid_output 1, no_new_evidence 4)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000, fixed-depth -0.032, heuristic -0.037, transformer -0.023
- comparison: always-stop +0.000, fixed-depth -0.080, heuristic -0.083, transformer -0.083
