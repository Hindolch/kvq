# kvq: what KV-cache quantization buys on a 4 GB GPU

**Question.** On a small GPU, the KV cache limits how much text an LLM can handle. How much context does
KV-cache quantization buy on a 4 GB GPU, what does it cost in quality and speed, and when does it matter?

## Answer

*Phi-3.5-mini Q4_K_M on a 4 GB GTX 1650. Generated from the CSVs by `python -m kvq.report`.*

<!-- BEGIN generated:answer -->
- **Buys:** Phi-3.5-mini's usable context on a 4 GB GPU goes 2k (f16) → 4k (q8_0) → 8k (q4_0), 4x.
- **Costs:** perplexity -0.01% with q8_0, +2.08% with q4_0 (+0.26% if K stays q8_0); needle test 63/63 correct at every KV type and length; decode 17-24% slower.
- **Matters:** only when the KV cache fills the GPU. Qwen2.5-3B (grouped-query attention, 11x smaller KV) already fits 32k at f16, so quantizing buys it nothing.
<!-- END generated:answer -->

## Setup

| | |
|---|---|
| GPU | GTX 1650 laptop, 4096 MiB ([`kvq/laptop_gpu.json`](kvq/laptop_gpu.json), with the source of each spec) |
| Engine | llama.cpp b13171 `llama-server` / `llama-perplexity`, `-ngl 99 -fit off -fa on`, 1 slot |
| Main model | Phi-3.5-mini-instruct Q4_K_M ([bartowski GGUF](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF)); full multi-head attention, 32 KV heads x 96 dims x 32 layers |
| Control | Qwen2.5-3B-Instruct Q4_K_M (official Qwen GGUF); grouped-query attention, 2 KV heads x 128 dims x 36 layers |
| KV types | `f16`, `q8_0`, `q4_0` for both K and V, plus K `q8_0` / V `q4_0` |
| Context grid | 2k, 4k, 6k, 8k, 12k, 16k, 24k, 32k |

Architecture comes from each model's `config.json` (`kvq.harness.memory.load_arch`); weights are the GGUF file size.

**Memory model** (bytes per element: f16 = 2, q8_0 = 34/32 = 1.0625, q4_0 = 18/32 = 0.5625):

    VRAM = idle + weights + overhead + L x H_kv x head_dim x (s_k + s_v) x ctx      (ctx padded to 256)

`idle` (158 MiB) and `overhead` (-109 MiB) come from [`kvq/laptop_gpu.json`](kvq/laptop_gpu.json): fitted on
earlier Qwen2.5-1.5B runs on this laptop with the same llama.cpp build. `python -m kvq.predict` wrote
[`kvq/predictions.csv`](kvq/predictions.csv) before any experiment ran; `exp_maxctx.py` refuses to start without it.

**Experiments**

1. `python -m kvq.exp_maxctx --part fit`: each model x KV type x ctx, launch the server, record ok / OOM, VRAM
   after load, and whether an 8-token request succeeds. A point counts as "fits" only if both hold.
2. `python -m kvq.exp_maxctx --part decode`: Phi-3.5 at ctx 2048, 1 user, 1536-token prompt, 256 output tokens,
   3 reps x 4 requests (`kvq.harness.bench.run_reps`).
3. `python -m kvq.exp_quality --part ppl`: `llama-perplexity` on WikiText-2 raw test, `-c 2048 --chunks 40`.
4. `python -m kvq.exp_quality --part needle`: 3 needles (a `WORD-1234` code in a sentence) x depths 10/50/90 %
   in WikiText-2 text, at ctx 2k and at the largest grid ctx that KV type fitted. Score = the first `WORD-1234`
   in the reply equals the needle's code.

Every result row records `cache_type_k`, `cache_type_v` and `flash_attn`.

## Results

### What fits

![VRAM vs context](kvq/figures/fig1_vram_vs_ctx.png)

<!-- BEGIN generated:fit -->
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
<!-- END generated:fit -->

### What it costs

![Perplexity and needle grid](kvq/figures/fig2_quality.png)

![Decode speed](kvq/figures/fig3_decode.png)

<!-- BEGIN generated:quality -->
| KV type | perplexity | vs f16 | needle @ 2k | needle @ max fit | decode tok/s | vs f16 |
|---|---|---|---|---|---|---|
| f16 | 5.932 ± 0.069 | +0.00% | 9/9 @ 2k |  | 29.3 | +0.0% |
| q8_0 | 5.931 ± 0.069 | -0.01% | 9/9 @ 2k | 9/9 @ 4k | 24.3 | -17.0% |
| q4_0 | 6.055 ± 0.070 | +2.08% | 9/9 @ 2k | 9/9 @ 8k | 22.3 | -23.8% |
| K q8_0 / V q4_0 | 5.947 ± 0.069 | +0.26% | 9/9 @ 2k | 9/9 @ 6k | 23.3 | -20.6% |
<!-- END generated:quality -->

## Limitations

- One GPU (a 4 GB Turing laptop part), one engine build, one sample per grid point. "Max ctx" is the largest
  **grid** point that fit, so the true limit lies between it and the next grid point.
- Perplexity uses 40 chunks of 2048 tokens (~82k tokens) at ctx 2048: it measures the cache's effect at short
  context only. The long-context quality signal is the needle test, which has 9 probes per cell: it catches
  breakage, not small degradations.
- The perplexity "±" is `llama-perplexity`'s uncertainty of each mean over tokens. Every KV type reads the same
  tokens, so the differences between them are paired and far tighter than the overlapping error bars suggest; a
  paired test (e.g. `llama-perplexity --kl-divergence` against f16 logits) was not run.
- The needle is a synthetic retrieval task in WikiText text; it says little about reasoning over long documents.
- Decode speed is measured at 2k context only, where KV reads are a small part of each step; the speed effect at
  long context is not measured.
- The memory model's `overhead` was fitted on another model (Qwen2.5-1.5B) without forced flash attention; its
  error here is reported, not tuned away.

## Repo map

| path | role |
|---|---|
| [`kvq/predict.py`](kvq/predict.py) | memory-model predictions -> `kvq/predictions.csv`, written once, before the runs |
| [`kvq/exp_maxctx.py`](kvq/exp_maxctx.py) | fit sweep (model x KV type x ctx) and the Phi decode bench |
| [`kvq/exp_quality.py`](kvq/exp_quality.py) | WikiText-2 perplexity and needle-in-a-haystack |
| [`kvq/report.py`](kvq/report.py) | figures, [`kvq/tables.md`](kvq/tables.md), and the generated blocks in this README |
| [`kvq/common.py`](kvq/common.py) | experiment matrix, bytes per element, memory model |
| [`kvq/harness/`](kvq/harness/) | llama-server launcher (OOM as a result), NVML memory reads, streaming bench, CSV I/O, config.json architecture |
| [`kvq/download.py`](kvq/download.py) | configs, tokenizers, GGUFs, WikiText-2 |
| [`kvq/results/`](kvq/results/) | raw CSVs and every server / perplexity log |
| [`tests/`](tests/) | GPU-free tests against a mock llama-server |

## Reproduce

Windows laptop with an NVIDIA GPU; Python 3.12 venv, nothing installed globally.

```bash
uv venv --python 3.12 .venv && .venv\Scripts\pip install -r requirements.txt
# llama.cpp b13171: llama-b13171-bin-win-cuda-12.4-x64.zip + cudart-llama-bin-win-cuda-12.4-x64.zip -> bin\llama-b13171\
# NVIDIA Control Panel: CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback (otherwise OOM is hidden)
.venv\Scripts\python -m pytest                      # GPU-free
.venv\Scripts\python -m kvq.download                # models/ and data/ (gitignored)
.venv\Scripts\python -m kvq.predict                 # predictions first (refuses to overwrite)
.venv\Scripts\python -m kvq.exp_maxctx              # fit sweep, then Phi decode bench
.venv\Scripts\python -m kvq.exp_quality             # perplexity, then needle (needs maxctx.csv)
.venv\Scripts\python -m kvq.report                  # figures, kvq/tables.md, the generated blocks above
```

Sources: Phi-3.5 config/tokenizer from `microsoft/Phi-3.5-mini-instruct`, GGUF from
`bartowski/Phi-3.5-mini-instruct-GGUF`; Qwen2.5-3B from `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-3B-Instruct-GGUF`;
WikiText-2 `wiki.test.raw` from `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`.
