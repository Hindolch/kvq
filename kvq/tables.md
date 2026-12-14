## answer

- **Buys:** Phi-3.5-mini's usable context on a 4 GB GPU goes 2k (16-bit) → 4k (8-bit) → 8k (4-bit), 4x.
- **Costs:** perplexity -0.01% at 8-bit, +2.08% at 4-bit (+0.26% if keys stay 8-bit); needle test 63/63 at every setting and length; generation 17-24% slower.
- **Matters:** only when the KV cache fills the GPU. Qwen2.5-3B (grouped-query attention, 11x smaller cache) already fits 32k uncompressed, so quantizing buys it nothing.

## fit

| model | KV cache | cache per token | predicted limit | measured limit | GPU memory at the limit | what ran out next |
|---|---|---|---|---|---|---|
| Phi-3.5-mini | 16-bit | 384 KiB | 4,608 | 2k | 3,294 MiB | at 4k: the cache itself (1,536 MiB) |
| Phi-3.5-mini | 8-bit | 204 KiB | 8,704 | 4k | 3,354 MiB | at 6k: working buffer (108 MiB) after the cache fit |
| Phi-3.5-mini | 4-bit | 108 KiB | 16,640 | 8k | 3,454 MiB | at 12k: working buffer (186 MiB) after the cache fit |
| Phi-3.5-mini | 8-bit K / 4-bit V | 156 KiB | 11,520 | 6k | 3,500 MiB | at 8k: working buffer (134 MiB) after the cache fit |
| Qwen2.5-3B | 16-bit | 36.0 KiB | 32k | 32k (whole range) | 3,326 MiB |  |
| Qwen2.5-3B | 8-bit | 19.1 KiB | 32k | 32k (whole range) | 2,796 MiB |  |
| Qwen2.5-3B | 4-bit | 10.1 KiB | 32k | 32k (whole range) | 2,508 MiB |  |
| Qwen2.5-3B | 8-bit K / 4-bit V | 14.6 KiB | 32k | 32k (whole range) | 2,652 MiB |  |

With an uncompressed cache, Phi-3.5-mini fits only 2k tokens: its weights take 2,282 MiB, and every 1,000 tokens of context add another 375 MiB of cache. Each halving of the cache roughly doubles the context that fits: 4k with 8-bit, 6k with 8-bit K / 4-bit V, 8k with 4-bit.

The memory model, written down before any run, was too optimistic every time: it predicted 4,608 / 8,704 / 16,640 / 11,520 tokens, yet 4k / 6k / 12k / 8k already failed (at least 1.1-1.4x too high). At 3 of 4 of those failing points the cache itself fit, and what failed was the working buffer llama.cpp reserves after it, which also grows with context. The model treats that buffer as a constant.

## quality

An 8-bit cache is free: perplexity moved -0.01%. A 4-bit cache costs +2.08%, and most of that comes from the keys: keeping keys at 8 bits and compressing only the values to 4 bits costs +0.26%, so about 87% of the 4-bit loss is due to the keys. The needle test found every needle at every cache type and length, so none of these settings breaks retrieval at the contexts that fit.

| KV cache | perplexity | change vs 16-bit | needles found at 2k | needles found at longest fit |
|---|---|---|---|---|
| 16-bit | 5.932 | +0.00% | 9/9 |  |
| 8-bit | 5.931 | -0.01% | 9/9 | 9/9 at 4k |
| 4-bit | 6.055 | +2.08% | 9/9 | 9/9 at 8k |
| 8-bit K / 4-bit V | 5.947 | +0.26% | 9/9 | 9/9 at 6k |

## speed

Generating a token reads all the weights plus the whole cache. At this context (about 1,670 cached tokens) the 16-bit cache is 22% of those bytes, so if speed followed memory traffic a 4-bit cache would decode about 18% faster. It decoded 24% slower. The likely reason is that on this GPU, which has no tensor cores, unpacking the compressed cache inside the attention kernel costs more time than the memory traffic saves; that was not measured directly.

| KV cache | bytes read per generated token (est.) | tokens/s | change vs 16-bit |
|---|---|---|---|
| 16-bit | 2.84 GiB | 29.3 | +0.0% |
| 8-bit | 2.55 GiB | 24.3 | -17.0% |
| 4-bit | 2.40 GiB | 22.3 | -23.8% |
| 8-bit K / 4-bit V | 2.48 GiB | 23.3 | -20.6% |

## arch

Phi-3.5-mini stores keys and values for all 32 of its attention heads; Qwen2.5-3B stores them for only 2 heads that the others share (grouped-query attention). That design choice shrinks the cache 10.7x, while 4-bit quantization shrinks it 3.6x. Qwen2.5-3B's uncompressed cache is still 3.0x smaller per token than Phi-3.5-mini's 4-bit one, so it reaches 32k uncompressed while Phi-3.5-mini stops at 8k even with its best setting. Quantizing Qwen2.5-3B's cache saves memory it does not need.
