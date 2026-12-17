# hotpot-v2 / dev · context top_k · primed · openrouter/google/gemma-4-31b-it

100 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 38.0% | 42.3% | +0.000 [+0.000, +0.000] | 1.000 | 50.0% | 77.0% | 0.91 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 86.0% | 94.0% | 2429 | 4594 | 176354 | 0.0262 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: stop 50, invalid_output 8, not_two_facets 6, missing_support 14, unsupported_claim 11, missing_answer 8, unsupported_answer 2, quote_mismatch 1 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
