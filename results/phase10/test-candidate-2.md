# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 45.3% | 52.6% | +0.000 [+0.000, +0.000] | 1.000 | 64.3% | 81.5% | 0.95 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 89.5% | 96.1% | 2354 | 4292 | 681544 | 0.0988 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 36, stop 193, quote_mismatch 6, unsupported_claim 20, not_two_facets 14, unsupported_answer 5, missing_answer 14, invalid_output 12 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
