# hotpot-v2 / test · context top_k · primed · openrouter/google/gemma-4-31b-it

300 questions per policy. Held-out run under the frozen protocol.
F1 and EM score the short answer, with zero for abstentions. Support recall counts supporting titles inside the generator context.

| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |
|---|---:|---:|---:|---:|---:|---:|---:|
| always-stop | 42.0% | 48.0% | +0.000 [+0.000, +0.000] | 1.000 | 60.3% | 82.2% | 0.96 |

| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |
|---|---:|---:|---:|---:|---:|---:|---|
| always-stop | 90.2% | 96.4% | 2494 | 4854 | 671560 | 0.0966 | met |

Cost: reported provider cost where available, else tokens x rate; uncached equivalent. Latency: primed pass, with cached provider time replaced by the original call time.

## Termination reasons
- always-stop: missing_support 37, stop 181, not_two_facets 12, unsupported_claim 27, missing_answer 16, invalid_output 16, unsupported_answer 4, quote_mismatch 7 (forced stops: none)

Laya: incompatible (0% coverage).

## Paired F1 differences by family
- bridge: always-stop +0.000
- comparison: always-stop +0.000
