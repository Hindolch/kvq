## answer

- **Buys:** Phi-3.5-mini's usable context on a 4 GB GPU goes 2k (f16) → 4k (q8_0) → 8k (q4_0), 4x.
- **Costs:** perplexity -0.01% with q8_0, +2.08% with q4_0 (+0.26% if K stays q8_0); needle test 63/63 correct at every KV type and length; decode 17-24% slower.
- **Matters:** only when the KV cache fills the GPU. Qwen2.5-3B (grouped-query attention, 11x smaller KV) already fits 32k at f16, so quantizing buys it nothing.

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

The memory model (written before the runs) was too optimistic for every Phi-3.5-mini KV type: it predicted 4,608 / 8,704 / 16,640 / 11,520 tokens, but 4k / 6k / 12k / 8k already failed, an overestimate of at least 1.1-1.4x. At most failing points the KV cache itself was allocated; the compute buffer that llama.cpp reserves after it, which also grows with context, was what ran out. The model's constant overhead does not capture that buffer.

## quality

| KV type | perplexity | vs f16 | needle @ 2k | needle @ max fit | decode tok/s | vs f16 |
|---|---|---|---|---|---|---|
| f16 | 5.932 ± 0.069 | +0.00% | 9/9 @ 2k |  | 29.3 | +0.0% |
| q8_0 | 5.931 ± 0.069 | -0.01% | 9/9 @ 2k | 9/9 @ 4k | 24.3 | -17.0% |
| q4_0 | 6.055 ± 0.070 | +2.08% | 9/9 @ 2k | 9/9 @ 8k | 22.3 | -23.8% |
| K q8_0 / V q4_0 | 5.947 ± 0.069 | +0.26% | 9/9 @ 2k | 9/9 @ 6k | 23.3 | -20.6% |
