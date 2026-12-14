# Notes: engine behaviour, method decisions, findings

## Repo history
- This repo started as **llm-sizer** (benchmark harness + GPU sizing calculator for Qwen2.5 1.5B/3B on a laptop
  GTX 1650 and a Kaggle T4). Its final state, with all measurements, is tag
  [`llm-sizer-final`](https://github.com/Hindolch/llm-sizer/tree/llm-sizer-final). kvq is now the project.
- Carried over into `kvq/harness/`: the llama-server launcher, NVML memory reads, the streaming bench, prompt
  builder, CSV helpers and the config.json architecture reader (`memory.py`, trimmed from llm-sizer's
  `calculator.py`). Additions for kvq: `"phi3"` in the parameter counter (Phi-3 fuses qkv and gate/up, but the
  totals equal the llama-style count: 3,821,079,552, checked in `tests/test_kvq.py`), and optional
  `cache_type_k`, `cache_type_v`, `flash_attn` on `LlamaServer` (unset adds no flags).
- `kvq/laptop_gpu.json` holds the GPU's size and llm-sizer's fitted idle (158 MiB) and overhead (-109 MiB),
  copied from `configs/hardware.json` and `results/derived/calibration.json` at the tag. Recomputing
  `predictions.csv` from it reproduces the committed file exactly.

## llama.cpp b13171
- `llama-server --version` -> `version: 1.1.1-dev (build 13171, commit 88405c1af)`. Prebuilt
  `llama-b13171-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip` in `bin/llama-b13171/`.
- `-fit off`: `--fit` is on by default and shrinks unset parameters to fit device memory, which would turn OOMs
  into silent "fits". `--cache-ram 0`: the default reserves up to 8 GiB of host RAM for a prompt cache.
- Each slot's context is padded up to a multiple of 256; the memory model uses the padded value.
- A quantized V cache needs flash attention, so kvq runs **`-fa on` for every KV type, f16 included**, making the
  KV type the only variable.
- First CUDA launch on the GTX 1650 spends ~45-55 s JIT-compiling kernels (one-time).
- **Sysmem fallback:** recent Windows drivers can spill CUDA allocations into shared system RAM instead of failing.
  Set NVIDIA Control Panel -> Manage 3D settings -> Program settings -> `llama-server.exe` -> CUDA - Sysmem Fallback
  Policy: **Prefer No Sysmem Fallback**. The OOMs in `kvq/results/maxctx.csv` are real `cudaMalloc` failures.
- A force-killed experiment can orphan llama-server on Windows; the launcher writes `kvq/results/.server.pid`
  (gitignored) and the next run kills that stale server first.

## Method decisions
- **Phi-3.5 GGUF:** `microsoft/Phi-3.5-mini-instruct-gguf` does not exist on the Hub; the Q4_K_M file is from
  `bartowski/Phi-3.5-mini-instruct-GGUF`. config.json and tokenizer come from `microsoft/Phi-3.5-mini-instruct`.
- **Predictions first:** `kvq/predictions.csv` was written by `python -m kvq.predict` before the first launch
  (its `predicted_at` precedes every result timestamp); it is never refitted on these runs.
- **"Fits"** = the server loaded (no OOM) and an 8-token request then succeeded. "Max ctx" is the largest grid
  point that fits; no bisection between grid points.
- **Needle:** haystack from the second half of `wiki.test.raw` (perplexity reads the first ~82k tokens). The prompt
  is sized with the Phi tokenizer to ctx - 32 tokens. "Exact match" = the first `WORD-1234` code in the reply equals
  the needle's code (the model may wrap the code in words).
- **Decode bench:** ctx 2048, 1 user, 1536-token prompt, 256 output tokens, 3 reps x 4 requests, 2 warm-ups (4
  requests per rep rather than 8, to fit the 2.5 h time box). The server counted 1542 prompt tokens, not 1536
  (`prompt_tok_server` in decode.csv notes): a 6-token chat-template difference between the HF tokenizer and
  llama-server for Phi-3.5.
- `models/`, `bin/` and `data/` are gitignored; `python -m kvq.download` fetches models and WikiText-2.

## Findings that changed the write-up
- The memory model overestimated the max ctx for every Phi KV type (by >= 1.1-1.4x against the first failing grid
  points). Near the limit the KV buffer itself was usually allocated and the compute buffer reserved after it
  (108-186 MiB, grows with ctx) was what failed; the constant overhead fitted on Qwen2.5-1.5B does not capture it.
  Reported as measured, not refitted.
- On this GPU (Turing, no tensor cores) quantized KV caches decode slower than f16 at 2k context; prefill of a
  1536-token prompt takes ~10 s whatever the KV type.
