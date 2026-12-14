# Implementation notes and deviations from the PRD

Each entry: what the PRD assumed, what the installed software actually does, and the minimal fix.

## llama.cpp version
- Pinned **b13171** (`llama-server --version` → `version: 1.1.1-dev (build 13171, commit 88405c1af)`), the
  latest build tag on 2026-12-11. Laptop: prebuilt `llama-b13171-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`
  unpacked to `bin/llama-b13171/`. Kaggle: built from source at the same tag (`notebooks/kaggle_t4.ipynb`).
- Releases now also carry semver tags (`v1.1.1`), but only the `bNNNNN` tags have binaries; `engine_version` is
  recorded as `b13171 (88405c1af)`.

## Launch flags added (sizer/server.py)
- `-fit off`. In b13171 `--fit` is **on by default** and adjusts unset parameters to fit device memory. That
  would quietly turn some out-of-memory configs into "fits", which defeats the fit/no-fit check.
- `--cache-ram 0`. The default reserves up to 8192 MiB of **host** RAM for a prompt cache. The laptop has 8 GB RAM,
  and the bench defeats prompt caching anyway with unique prefixes.
- Explicit `--parallel N` keeps `kv_unified = false` (unified KV is only the default when slots are auto), so each
  slot owns `ctx/N`, as the PRD assumes.

## Per-slot context is padded to a multiple of 256
- PRD: `ctx_total = slots × (prompt + output + 64)` = 704 per slot.
- b13171 logs `n_ctx_slot = 768` for that request. The KV cache is allocated for **768 × slots** tokens.
- Each row's `notes` records `n_ctx_slot=768 (requested 704; ...)`. **The calculator must use the logged value**
  (or the same round-up rule) for KV bytes, not 704.
- Log line parsed: `srv    load_model: initializing, n_slots = 4, n_ctx_slot = 768, kv_unified = 'false'`.

## API behaviour verified on the laptop (b13171)
- `ignore_eos: true` is honoured: every request returns exactly `max_tokens` (notes show `out_tok=128-128`).
- `stream_options.include_usage` is honoured: the last chunk carries `usage`; `tokens_estimated=False`.
- Server-side `prompt_tokens` = 512 exactly, which matches the client's templated count (`prompt_tok_server=512`).

## Results layout
- PRD: `results/bench.csv`. Implemented: **`results/<tier>/bench.csv`** (+ `results/<tier>/logs/`). Both tiers would
  otherwise write the same file, and unzipping the Kaggle output would overwrite the laptop's results.
  `results_t4.zip` contains `results/t4/...`; unzip it at the repo root.
- `python -m sizer bench` (ad-hoc, against an already-running server) writes `results/bench_adhoc.csv` by default,
  so ad-hoc runs never mix with grid rows.

## Resume semantics
- Rows with status `ok` or `oom` count as done and are skipped. **`error` rows are retried** on the next run
  (otherwise one transient error would be frozen in forever). The report uses the latest row per (run_id, rep).
- An OOM config writes one `oom` row per rep, so every (config, rep) pair has a row.
- A force-killed `run_grid.py` leaves llama-server orphaned on Windows. The launcher writes
  `results/<tier>/.server.pid`, and the next run kills that stale server first. Verified on the laptop.

## Metrics caveat for calibration (M5)
- Aggregate tok/s follows the PRD definition (all output tokens ÷ wall time of the window), so it **includes
  prefill**. On the laptop at c=1: TTFT ≈ 1.16 s for 512 prompt tokens, per-request decode ≈ 92 tok/s, aggregate ≈ 50 tok/s.
  The decode-only speed model should be calibrated against per-request decode (`req_tok_s_p50`, i.e. 1/TPOT), and
  its aggregate prediction compared with that caveat stated.

## Windows-specific
- The first CUDA launch on the GTX 1650 spent ~55 s JIT-compiling kernels (one-time; cached afterwards). The
  2 warm-up requests absorb any first-use kernels per launch.
- **Sysmem fallback:** on Windows, recent NVIDIA drivers may let CUDA spill into shared system RAM instead of
  failing with OOM. That would make non-fitting configs "fit" but run slowly. Before the laptop grid, set NVIDIA Control
  Panel → Manage 3D settings → Program settings → `llama-server.exe` → **CUDA – Sysmem Fallback Policy: Prefer
  No Sysmem Fallback**.

## Packages
- `pynvml` is imported from the `nvidia-ml-py` package (the maintained distribution of the same module).
- `huggingface_hub` (GGUF/config downloads) comes in with `transformers`; it is not a separate dependency.
- `requirements-dev.txt` adds `nbconvert`/`ipykernel`, only to execute the notebook locally in DRY_RUN mode.
- Local venv: Python 3.12 via `uv venv --python 3.12 .venv` (nothing installed globally).

## Extraction check (sizer/invoices.py, sizer/extract_eval.py, `python -m sizer extract`)
- b13171 accepts `response_format: json_schema` (it compiles the schema into a grammar), so `mode=json_schema` is
  expected. The json_object fallback is exercised against the mock (`MOCK_REJECT_JSON_SCHEMA=1`).
- The mode probe sends a dummy text, so no scored invoice starts with a warm prompt cache. The system prompt is
  shared across invoices and does get cached inside a slot, as it would in production.
- One launch per (model, quant) with 4 slots × 1536 ctx. Templated prompts are 403–549 tokens; output cap is 400.
- Raw model outputs go to `results/<tier>/extract_raw/<run_id>.jsonl`, so every score traces to the model's text.
- Scoring is the PRD's, strictly: names only forgive case and whitespace. In a laptop spot check (1.5B Q4_K_M,
  8 invoices) the model copied "(GSTIN …)" into `buyer_name` on every template-B invoice. That is a
  real model error, and it is scored as wrong.

## Kaggle build (first real run, 2026-12-14)
- Kaggle now ships the **CUDA 13.0.88** toolkit (driver 580.178.04, Python 3.13, GCC 13.3), with 2× T4 on the host.
- `cmake` failed: `Target "ggml-cuda" links to: CUDA::cuda_driver but the target was not found`, because the
  system CMake's FindCUDAToolkit misses CUDA 13's library layout. The build cell now installs a current CMake
  from pip and passes `-DCUDA_cuda_driver_LIBRARY=<libcuda.so>`. If configure still fails, it retries with
  `-DGGML_CUDA_NO_VMM=ON` (no driver-library link; the CUDA memory pool falls back to the legacy allocator).
  `env.json` records `build_variant`. Overhead measured under `no_vmm` may differ slightly from the laptop's VMM build.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` is now set with `CUDA_VISIBLE_DEVICES=0`, so llama.cpp's device 0 is the GPU NVML
  samples (index 0). nvidia-smi still lists both GPUs; `env.json` calls that `gpus_on_host`.

## Calculator (M3)
- `config.json` has no parameter-count field, so P is computed from it (`count_params`). It matches the published totals
  exactly: Qwen2.5-1.5B = 1,543,714,304, Qwen2.5-3B = 3,085,938,688 (tests show the arithmetic).
- Weights: GGUF file size (all shards) when known, else P × bits/weight. F16 = 16 and Q8_0 = 8.5 come from
  the block layout (32 int8 + one fp16 scale = 34 bytes per 32 weights). Q4_K_M has no single nominal value, so it is fitted from the real
  files.
- KV uses llama.cpp's padded per-slot context (`n_ctx_slot` from the log, or `ceil(ctx/256)*256`).
- Decode model: KV bytes read per sequence per step = KV/token × (prompt + output/2), the average context during
  decode. For `size`/`recommend` at a target context, the full context is used, which is conservative.
- Fit: eta = median over all 1.5B ok configs of measured `req_tok_s_p50` ÷ predicted at eta=1; overhead = median of
  (loaded − idle) − weights − allocated KV. 3B rows are never used for fitting.
- Fit/no-fit: predicted footprint + idle ≤ usable VRAM. Usable VRAM is `measured_total_mib` from nvidia-smi where we
  ran (T4 15360 MiB, laptop 4096 MiB), else the spec `vram_gb` × 1024 MiB.
- **Open issue for M5:** on the M1 laptop run (1.5B Q4_K_M, c=1) the fitted overhead is only ~3 MiB: footprint
  1090 MiB against a 1066 MiB file + 21 MiB KV. The likely cause is that llama.cpp keeps the input token-embedding table in host RAM,
  so the GPU holds less than the file, which cancels out the CUDA context and compute buffers. If so, the overhead will
  differ by quant and model, because the embedding share differs. The full grid will show it; the holdout VRAM error is
  reported either way.
- eta on that run: 0.55 (92.5 tok/s measured vs 169 tok/s at the 192 GB/s ceiling).

## hardware.json sources (checked 2026-12-14)
- T4, L4, A10, A100 80GB PCIe: NVIDIA product pages (values quoted in each row's `source`).
- RTX 4090: the product page has no bandwidth figure; 1008 GB/s comes from NVIDIA's Ada architecture whitepaper.
- **GTX 1650 laptop: no official NVIDIA page still lists it** (the old URLs redirect to the laptop index). Bandwidth
  is derived from NVML on this machine: 128-bit × 12 Gbps GDDR6 = 192 GB/s. `source_url` is empty, and this is flagged.

## Decision (Hindol, 2026-12-14): recommendation = smallest GPU, no prices
- The PRD's "cheapest GPU that fits" becomes **"smallest GPU that meets the target"**: the GPUs that fit and meet
  the per-user tok/s floor, ordered by VRAM, then bandwidth. No price data is used, so none needs sourcing or goes stale.

## T4 results (Kaggle run, 2026-12-14)
- Unzipped `results_t4.zip`, then moved `results_t4/t4` to `results/t4` (file contents unchanged).
- `engine_version` on the T4 reads **`b1 (88405c1)`**: the notebook's `git clone --depth 1` gives llama.cpp's build-number
  script (`git rev-list --count HEAD`) a single commit to count. The commit hash `88405c1` is the laptop's
  `b13171 (88405c1af)`, so both tiers run the same source. The raw CSV is left as written.
- Build variant `vmm+libcuda` (same VMM allocator as the laptop build), 39 min; idle VRAM on the Kaggle T4 = 448 MiB.

## Simplification (Hindol, 2026-12-14)
- Demo endpoint (`demo/`, PRD M6) removed on request; the repo tells two stories: hands-on measurement and the business answer.
  `fastapi`/`uvicorn` stay in requirements because `tests/mock_server.py` uses them.
- Tests kept: `test_bench.py`, `test_calculator.py`, `test_extract.py` (+ `mock_server.py`). The synthetic-results
  pipeline/report tests and their fixture were dropped.
- README result numbers live only inside `<!-- BEGIN/END generated:* -->` blocks that `analysis/report.py` rewrites from the CSVs.

## What the full results taught us (numbers: README / results/derived/tables.md)
- **Memory is predictable; decode speed with one eta per GPU is not.** The memory model meets its target on every holdout
  config, and every fits / does-not-fit call is right, including the laptop's 3B F16 OOMs. Fitted across 1, 4 and 8 users
  as the PRD specifies, eta absorbs multi-user slowdown (other users' prompt processing interleaves with decode steps; the
  GPU leaves the bandwidth-bound regime), so single-user speed is under-predicted and multi-user speed over-predicted.
  Fitting eta on the 1.5B single-user runs instead brings every 3B single-user holdout within 30%. That variant was examined
  *after* seeing the holdout, so it is not adopted and the calculator is unchanged.
- **The measured check in the recommendation table.** Because of that over-prediction at higher concurrency, `report.py`
  rejects a measured GPU when its own measurement at <= the workload's users is already below the per-user floor. The
  calculator's prediction is still shown next to it.
- **Overhead differs by quant**, as suspected in M3: the fitted overhead is negative on both GPUs, and the residuals go
  Q4_K_M under and F16 over. That matches llama.cpp keeping the input token-embedding table in host RAM, so the GPU holds
  less than the GGUF file. The error stays inside the 15% target, so the model is unchanged.
- **3B drops paise:** at Q8_0/F16 the 3B model often returns whole rupees (`122767` for `122767.05`), which the strict
  ±0.01 scoring counts as wrong. That is why 3B Q4_K_M scores *above* 3B F16 here. With 50 invoices the 95% intervals overlap,
  so "4-bit costs nothing measurable on this task" is the defensible reading, not "4-bit is better".
- The laptop and T4 extraction results for the same config are near-identical (temperature 0, same engine commit), a
  useful cross-check that the tiers ran the same software.
