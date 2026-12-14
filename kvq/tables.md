## answer

- **How much it buys:** on the 4 GB GTX 1650, Phi-3.5-mini (Q4_K_M, 32 KV heads, 393,216 B of KV per token at f16) starts and answers at up to 2k tokens with an f16 KV cache, 4k with q8_0 (2.0x), 8k with q4_0 (4.0x), 6k with K q8_0 / V q4_0 (3.0x) (largest grid point that loaded and generated; grid steps are 2k-8k apart). The memory model, written down before the runs, predicted 4,608 / 8,704 / 16,640 / 11,520 tokens; the real limits lie below the first failing grid points (4k / 6k / 12k / 8k), so it overestimated by at least 1.1-1.4x. At most of those failing points the KV cache itself was allocated and the context-sized compute buffer after it was not.
- **What it costs:** WikiText-2 perplexity vs f16 (5.932): q8_0 -0.01%, q4_0 +2.08%, K q8_0 / V q4_0 +0.26%. Needle exact match (9 probes each): f16 9/9 at 2k; q8_0 9/9 at 2k, 9/9 at 4k; q4_0 9/9 at 2k, 9/9 at 8k; K q8_0 / V q4_0 9/9 at 2k, 9/9 at 6k. Decode speed at 2k vs f16 (29.3 tok/s): q8_0 -17.0%, q4_0 -23.8%, K q8_0 / V q4_0 -20.6%.
- **When it matters:** only when the KV cache, not the weights, fills the GPU. Qwen2.5-3B uses grouped-query attention (2 KV heads, 36,864 B/token at f16, 10.7x less than Phi-3.5-mini); with a plain f16 cache it already reached 32k (the top of the grid and its 32k position limit), so quantizing its cache buys it no usable context on this GPU. For a full-MHA model like Phi-3.5-mini it moves the context window from 2k to 8k tokens. Quantized caches also decoded 17-24% slower at 2k on this GPU, so use them only when the context you need does not fit at f16.

## fit

| model | KV type | KV bytes/token | predicted max ctx | measured max ctx (grid) | VRAM at that ctx (MiB) | predicted vs measured VRAM | allocation that failed at the next point |
|---|---|---|---|---|---|---|---|
| Phi-3.5-mini | f16 | 393,216 | 4,608 | 2k (OOM at 4k) | 3,294 | -5.9% | 1,536 MiB (KV cache) |
| Phi-3.5-mini | q8_0 | 208,896 | 8,704 | 4k (OOM at 6k) | 3,354 | -6.2% | 108 MiB (compute buffer, after KV fit) |
| Phi-3.5-mini | q4_0 | 110,592 | 16,640 | 8k (OOM at 12k) | 3,454 | -7.5% | 186 MiB (compute buffer, after KV fit) |
| Phi-3.5-mini | K q8_0 / V q4_0 | 159,744 | 11,520 | 6k (OOM at 8k) | 3,500 | -6.7% | 134 MiB (compute buffer, after KV fit) |
| Qwen2.5-3B | f16 | 36,864 | 32k | 32k (whole grid) | 3,326 | -3.5% |  |
| Qwen2.5-3B | q8_0 | 19,584 | 32k | 32k (whole grid) | 2,796 | -4.6% |  |
| Qwen2.5-3B | q4_0 | 10,368 | 32k | 32k (whole grid) | 2,508 | -5.1% |  |
| Qwen2.5-3B | K q8_0 / V q4_0 | 14,976 | 32k | 32k (whole grid) | 2,652 | -4.8% |  |

## quality

| KV type | perplexity | vs f16 | needle @ 2k | needle @ max fit | decode tok/s | vs f16 |
|---|---|---|---|---|---|---|
| f16 | 5.932 ± 0.069 | +0.00% | 9/9 @ 2k |  | 29.3 | +0.0% |
| q8_0 | 5.931 ± 0.069 | -0.01% | 9/9 @ 2k | 9/9 @ 4k | 24.3 | -17.0% |
| q4_0 | 6.055 ± 0.070 | +2.08% | 9/9 @ 2k | 9/9 @ 8k | 22.3 | -23.8% |
| K q8_0 / V q4_0 | 5.947 ± 0.069 | +0.26% | 9/9 @ 2k | 9/9 @ 6k | 23.3 | -20.6% |
