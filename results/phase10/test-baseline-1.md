# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 39.0% | 44.6% | +0.000 [+0.000, +0.000] | 1.000 | 54.0% | 78.2% | 0.90 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 85.3% | 97.5% | 2300 | 4237 | 502677 | 0.0774 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_answer 17, stop 162, missing_support 33, invalid_output 21, not_two_facets 24, unsupported_claim 20, unsupported_answer 5, quote_mismatch 18 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
