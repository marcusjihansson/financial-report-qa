# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 37.7% | 43.0% | +0.000 [+0.000, +0.000] | 1.000 | 52.7% | 78.0% | 0.90 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 85.3% | 96.8% | 2275 | 4431 | 498424 | 0.0777 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 37, stop 158, unsupported_claim 22, missing_answer 12, not_two_facets 25, quote_mismatch 16, unsupported_answer 7, invalid_output 23 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
