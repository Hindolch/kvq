# kvq: what KV-cache quantization buys on a 4 GB GPU

While a language model reads and writes text, it keeps a key and a value vector for every token, in every layer.
This is the KV cache. It grows linearly with context length, and on a small GPU it runs out of room long before the
model's own context limit does. llama.cpp can store the cache at lower precision. This project measures what that
is worth on a 4 GB laptop GPU:

> **How much context does KV-cache quantization buy on a 4 GB GPU, what does it cost in quality and speed, and when
> does it matter?**

## The answer

*Phi-3.5-mini on a 4 GB GTX 1650. Every number below is generated from the result files by `kvq/report.py`.*

<!-- BEGIN generated:answer -->
- **Buys:** Phi-3.5-mini's usable context on a 4 GB GPU goes 2k (16-bit) → 4k (8-bit) → 8k (4-bit), 4x.
- **Costs:** perplexity -0.01% at 8-bit, +2.08% at 4-bit (+0.26% if keys stay 8-bit); needle test 63/63 at every setting and length; generation 17-24% slower.
- **Matters:** only when the KV cache fills the GPU. Qwen2.5-3B (grouped-query attention, 11x smaller cache) already fits 32k uncompressed, so quantizing buys it nothing.
<!-- END generated:answer -->

## Setup

Everything runs on one laptop GPU, a GTX 1650 with 4 GB, using llama.cpp (build b13171). Every model layer is on
the GPU, one user is served at a time, and flash attention is on in every run, so the cache setting is the only thing
that changes. llama.cpp requires flash attention for a compressed value cache.

Two models were picked because their caches differ by an order of magnitude:

- **Phi-3.5-mini** (3.8B parameters, the main subject) stores keys and values for all 32 of its attention heads,
  as in the original Transformer.
- **Qwen2.5-3B** (the control) uses grouped-query attention: its heads share just 2 sets of keys and values.

Both use the same 4-bit weight format (Q4_K_M), so their weights are a similar size and the difference lies in the
cache. Four cache settings were tested:

| setting | llama.cpp type | bytes per stored number |
|---|---|---|
| 16-bit (default) | `f16` | 2 |
| 8-bit | `q8_0` | 1.0625 (blocks of 32 values share one scale) |
| 4-bit | `q4_0` | 0.5625 |
| 8-bit K / 4-bit V | `q8_0` keys, `q4_0` values | 1.0625 for keys, 0.5625 for values |

The cache needs `layers x KV heads x head size x 2 (keys and values) x bytes per number` per token of context. The
architecture numbers come from each model's `config.json`.

## Experiments

**Prediction first.** Before the GPU was touched, a simple memory model predicted the longest context each setting
would fit. It uses the weights' file size, the cache formula above, and the memory in use and fixed overhead measured
earlier on this laptop. The predictions were written to [`kvq/predictions.csv`](kvq/predictions.csv) and left
unchanged afterwards, so they can be checked against the measurements.

1. **What fits.** For each model and cache setting, the server was started at 2k, 4k, 6k, 8k, 12k, 16k, 24k and 32k
   tokens of context. A length counts as fitting only if the server started without running out of memory *and*
   then answered a short request. GPU memory was recorded after loading.
2. **Quality (Phi only).** Two tests. *Perplexity* measures how well the model predicts real text: lower is better, and
   it was computed on the WikiText-2 test set in 40 windows of 2,048 tokens. The *needle test* hides a short code
   ("The access code for the north warehouse is TUNDRA-3958") at 10%, 50% or 90% of the way into a long WikiText
   passage and asks for it back. It uses 3 codes x 3 positions, at 2k and at the longest context each setting fits.
   An answer counts only if it contains exactly the right code.
3. **Speed (Phi only).** Generation speed at 2k context for one user, with a 1,536-token prompt and 256 generated
   tokens, repeated 3 times per setting.

## Results

### 1. How much context it buys

![GPU memory vs context length](kvq/figures/fig1_vram_vs_ctx.png)

<!-- BEGIN generated:fit -->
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
<!-- END generated:fit -->

### 2. What it costs in quality

![Perplexity and needle test](kvq/figures/fig2_quality.png)

<!-- BEGIN generated:quality -->
An 8-bit cache is free: perplexity moved -0.01%. A 4-bit cache costs +2.08%, and most of that comes from the keys: keeping keys at 8 bits and compressing only the values to 4 bits costs +0.26%, so about 87% of the 4-bit loss is due to the keys. The needle test found every needle at every cache type and length, so none of these settings breaks retrieval at the contexts that fit.

| KV cache | perplexity | change vs 16-bit | needles found at 2k | needles found at longest fit |
|---|---|---|---|---|
| 16-bit | 5.932 | +0.00% | 9/9 |  |
| 8-bit | 5.931 | -0.01% | 9/9 | 9/9 at 4k |
| 4-bit | 6.055 | +2.08% | 9/9 | 9/9 at 8k |
| 8-bit K / 4-bit V | 5.947 | +0.26% | 9/9 | 9/9 at 6k |
<!-- END generated:quality -->

### 3. What it costs in speed

![Generation speed](kvq/figures/fig3_decode.png)

<!-- BEGIN generated:speed -->
Generating a token reads all the weights plus the whole cache. At this context (about 1,670 cached tokens) the 16-bit cache is 22% of those bytes, so if speed followed memory traffic a 4-bit cache would decode about 18% faster. It decoded 24% slower. The likely reason is that on this GPU, which has no tensor cores, unpacking the compressed cache inside the attention kernel costs more time than the memory traffic saves; that was not measured directly.

| KV cache | bytes read per generated token (est.) | tokens/s | change vs 16-bit |
|---|---|---|---|
| 16-bit | 2.84 GiB | 29.3 | +0.0% |
| 8-bit | 2.55 GiB | 24.3 | -17.0% |
| 4-bit | 2.40 GiB | 22.3 | -23.8% |
| 8-bit K / 4-bit V | 2.48 GiB | 23.3 | -20.6% |
<!-- END generated:speed -->

### 4. When it matters

<!-- BEGIN generated:arch -->
Phi-3.5-mini stores keys and values for all 32 of its attention heads; Qwen2.5-3B stores them for only 2 heads that the others share (grouped-query attention). That design choice shrinks the cache 10.7x, while 4-bit quantization shrinks it 3.6x. Qwen2.5-3B's uncompressed cache is still 3.0x smaller per token than Phi-3.5-mini's 4-bit one, so it reaches 32k uncompressed while Phi-3.5-mini stops at 8k even with its best setting. Quantizing Qwen2.5-3B's cache saves memory it does not need.
<!-- END generated:arch -->

## Limitations

- **One GPU, one engine build, one run per point.** A "measured limit" is the longest *tested* length that fit; the
  true limit lies somewhere before the next tested length.
- **Perplexity was measured at 2,048 tokens only.** It shows the cache's effect on short text. At long context the only
  quality check is the needle test, and with 9 questions per cell it can catch outright failures, not small losses.
- **The perplexity differences are small next to their error bars.** The bars are the uncertainty of each average on
  its own. All settings were scored on the same text, so their differences are tighter than the overlap suggests,
  but no paired comparison (such as a KL divergence against the 16-bit outputs) was run.
- **The needle test is synthetic.** Finding a planted code says little about reasoning over long documents.
- **Speed was measured at 2k context only.** Even there the cache is a sizeable share of the bytes read per
  generated token (see result 3). At longer context its share grows, so the speed ranking could change there, and that was not
  tested.
- **The memory model's fixed overhead came from another model** (Qwen2.5-1.5B) on this laptop. Its errors are reported
  as measured, not tuned away.

## Reproduce

Windows with an NVIDIA GPU and Python 3.12; everything installs into a local `.venv`.

```bash
uv venv --python 3.12 .venv && .venv\Scripts\pip install -r requirements.txt
# llama.cpp b13171: llama-b13171-bin-win-cuda-12.4-x64.zip + cudart-llama-bin-win-cuda-12.4-x64.zip -> bin\llama-b13171\
# NVIDIA Control Panel: CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback (otherwise out-of-memory is hidden)
.venv\Scripts\python -m pytest                 # GPU-free tests against a mock server
.venv\Scripts\python -m kvq.download           # models and WikiText-2
.venv\Scripts\python -m kvq.predict            # predictions, before any run
.venv\Scripts\python -m kvq.exp_maxctx         # what fits, then generation speed
.venv\Scripts\python -m kvq.exp_quality        # perplexity, then the needle test
.venv\Scripts\python -m kvq.report             # figures, tables and the numbers in this README
```

| where | what |
|---|---|
| [`kvq/results/`](kvq/results/) | raw measurements (CSV) and the log of every server run |
| [`kvq/predictions.csv`](kvq/predictions.csv) | the predictions, written before the runs |
| [`kvq/`](kvq/) | the experiments, the memory model and the report |
| [`kvq/harness/`](kvq/harness/) | starting llama-server, reading GPU memory, timing requests |
| [`tests/`](tests/) | tests that run without a GPU |

Models: Phi-3.5-mini-instruct (`microsoft/Phi-3.5-mini-instruct`; GGUF from `bartowski/Phi-3.5-mini-instruct-GGUF`)
and Qwen2.5-3B-Instruct (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-3B-Instruct-GGUF`). Text: WikiText-2 raw test set.
