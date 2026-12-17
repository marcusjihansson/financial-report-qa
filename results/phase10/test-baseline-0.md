# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 40.0% | 45.6% | +0.000 [+0.000, +0.000] | 1.000 | 56.3% | 78.7% | 0.91 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 85.8% | 97.9% | 2150 | 4277 | 494178 | 0.0764 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 31, stop 169, unsupported_claim 16, missing_answer 13, not_two_facets 24, invalid_output 26, quote_mismatch 19, unsupported_answer 2 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
