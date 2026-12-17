# hotpot-v2 / dev · context top_k · primed · openrouter/google/gemma-4-31b-it

100 questions per policy. Diagnostic run; cannot qualify a policy.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 41.0% | 46.0% | +0.000 [+0.000, +0.000] | 1.000 | 52.0% | 78.5% | 0.92 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 88.0% | 96.2% | 2659 | 7437 | 169410 | 0.0267 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: stop 52, not_two_facets 7, quote_mismatch 6, unsupported_claim 11, missing_support 11, missing_answer 3, invalid_output 9, unsupported_answer 1 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
