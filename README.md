# llm-sizer

**Which GPU do I need to serve model X to N users at context C, and what does 4-bit cost me?**

Answered with measurements on two GPUs (a 4 GB laptop GTX 1650 and a 16 GB Kaggle T4, both running llama.cpp),
plus a sizing calculator validated against those measurements on a held-out model.

<!-- BEGIN generated:headline -->
On the 3B holdout (never used for fitting) the calculator predicted GPU memory within 5.1% on every config (target 15%) and made the right fits / does-not-fit call on 36/36 configs. Single-user decode speed was off by -61% to -6% (target 30%, met on 2/5): the one efficiency factor per GPU is fitted across 1, 4 and 8 users, and on the 1.5B runs alone it already spans 0.14–0.73, because above one user decode stops being purely memory-bandwidth-bound.
<!-- END generated:headline -->

Every number on this page is written by [`analysis/report.py`](analysis/report.py) from `results/*/bench.csv` and
`results/*/extract.csv`; none is typed by hand. Each row in those files records its GPU, engine version and status.

---

## 1. Hands-on

**Setup.** Qwen2.5-1.5B and 3B Instruct, each as GGUF `Q4_K_M`, `Q8_0` and `F16`, served by `llama-server` from
llama.cpp build b13171 on both GPUs: the prebuilt Windows CUDA binary on the laptop, and a source build for sm_75 on Kaggle.
The model architecture is read from each model's `config.json`; weight sizes are the real GGUF file sizes.

**Harness.** [`scripts/run_grid.py`](scripts/run_grid.py) launches one server per (model, quant, concurrency) with one
slot per user, waits for `/health`, and runs 2 warm-up requests, then 3 reps of `max(2 × users, 8)` streaming requests
through [`sizer/bench.py`](sizer/bench.py). Prompts are exactly 512 tokens after the chat template, each with a unique prefix
so the prompt cache can't help, and outputs are exactly 128 tokens (`ignore_eos`). Token counts come from the server's
`usage`, and GPU memory is sampled every 200 ms. A config that runs out of memory is recorded as `oom`, a result rather than a gap.
The grid is resumable after a crash.

**Grid.** Concurrency 1, 4 and 8 users, × 2 models × 3 quants, on each GPU.

<!-- BEGIN generated:grid -->
- **laptop**: NVIDIA GeForce GTX 1650, llama.cpp `b13171 (88405c1af)`: 18 configs, 54 (config, rep) rows: 45 ok, 9 oom, 0 error. Did not fit: 3B F16 c1, 3B F16 c4, 3B F16 c8.
- **t4**: Tesla T4, llama.cpp `b1 (88405c1)`: 18 configs, 54 (config, rep) rows: 54 ok, 0 oom, 0 error.

| GPU | model | quant | 1 user: tok/s | 8 users: tok/s per user | 8 users: aggregate tok/s | 8 users: GPU memory MiB |
|---|---|---|---|---|---|---|
| laptop | 1.5B | F16 | 39.0 | 10.4 | 25 | 3,278 |
| laptop | 1.5B | Q4_K_M | 96.6 | 21.1 | 76 | 1,250 |
| laptop | 1.5B | Q8_0 | 70.8 | 21.2 | 76 | 1,878 |
| laptop | 3B | F16 | did not fit (oom) |  |  |  |
| laptop | 3B | Q4_K_M | 56.0 | 11.9 | 38 | 2,218 |
| laptop | 3B | Q8_0 | 41.5 | 10.3 | 38 | 3,508 |
| t4 | 1.5B | F16 | 57.8 | 40.9 | 272 | 3,337 |
| t4 | 1.5B | Q4_K_M | 137.5 | 41.6 | 278 | 1,311 |
| t4 | 1.5B | Q8_0 | 96.9 | 45.8 | 292 | 1,939 |
| t4 | 3B | F16 | 36.8 | 25.1 | 162 | 6,345 |
| t4 | 3B | Q4_K_M | 75.6 | 23.4 | 152 | 2,277 |
| t4 | 3B | Q8_0 | 57.8 | 23.7 | 153 | 3,569 |
<!-- END generated:grid -->

![Fig 1](figures/fig1_throughput.png)
*Fig 1. Aggregate throughput vs concurrency; aggregate includes prompt processing (time to first token).*

**Calculator.** [`sizer/calculator.py`](sizer/calculator.py):

- GPU memory = weights + KV cache + overhead, with KV = 2 × layers × KV heads × head dim × context × users × 2 bytes.
  Context is llama.cpp's real per-slot size, which it pads up to a multiple of 256.
- Decode step time = (weight bytes + users × KV bytes read) ÷ (η × memory bandwidth), giving per-user tok/s = 1 ÷ step and
  aggregate = users ÷ step.
- One efficiency factor η and one memory overhead per GPU, both fitted on the **1.5B runs only**. The **3B runs are the
  holdout**.

<!-- BEGIN generated:calibration -->
- **laptop**: eta = 0.307 (range 0.138–0.727 over 9 1.5B configs), overhead = -109 MiB
- **T4**: eta = 0.472 (range 0.162–0.646 over 9 1.5B configs), overhead = -50 MiB

| GPU | split | configs | VRAM median abs err | VRAM max abs err | VRAM within 15% | per-user median abs err | per-user max abs err | per-user within 30% | aggregate median abs err | aggregate max abs err |
|---|---|---|---|---|---|---|---|---|---|---|
| laptop | calibration | 9 | 5.6% | 10.6% | 9/9 | 46.1% | 123.4% | 3/9 | 176.9% | 401.5% |
| laptop | holdout | 6 | 3.1% | 4.8% | 6/6 | 50.8% | 117.2% | 1/6 | 145.4% | 439.0% |
| T4 | calibration | 9 | 5.5% | 10.2% | 9/9 | 18.5% | 190.6% | 6/9 | 24.0% | 248.2% |
| T4 | holdout | 9 | 4.5% | 5.1% | 9/9 | 28.2% | 183.5% | 5/9 | 35.3% | 250.2% |

| GPU | model | quant | measured VRAM MiB | predicted | error | measured tok/s | predicted | error |
|---|---|---|---|---|---|---|---|---|
| laptop | 3B | Q4_K_M | 2,018 | 1,926 | -4.6% | 56.0 | 27.8 | -50.4% |
| laptop | 3B | Q8_0 | 3,310 | 3,367 | +1.7% | 41.5 | 16.2 | -60.9% |
| T4 | 3B | F16 | 6,147 | 6,463 | +5.1% | 36.8 | 22.1 | -39.8% |
| T4 | 3B | Q4_K_M | 2,079 | 1,985 | -4.5% | 75.6 | 71.0 | -6.1% |
| T4 | 3B | Q8_0 | 3,371 | 3,426 | +1.6% | 57.8 | 41.5 | -28.2% |

| GPU | configs | measured oom | fit call matches | mismatches |
|---|---|---|---|---|
| laptop | 18 | 3 | 18 | none |
| T4 | 18 | 0 | 18 | none |
<!-- END generated:calibration -->

![Fig 2](figures/fig2_pred_vs_measured.png)
*Fig 2. Predicted vs measured GPU memory and per-user decode speed; hollow diamonds are the 3B holdout.*

```
python -m sizer size --model Qwen/Qwen2.5-3B-Instruct --quant Q4_K_M --ctx 4096 --users 16 --gpu T4
python -m sizer recommend --model Qwen/Qwen2.5-3B-Instruct --quant Q4_K_M --ctx 4096 --users 16 --min-tok-s 15
```

---

## 2. Business answer

**What fits and how fast, per GPU.** The answer is the smallest GPU in [`configs/hardware.json`](configs/hardware.json)
(every spec has a source) that fits the workload and is predicted to give every user at least the minimum decode speed.
"Smallest" means least VRAM, then least bandwidth; no prices are used. A GPU we measured is **rejected** if its own
measurement with the same model, quant and at most as many users is already below the minimum. Per-user speed only
falls as users and context grow, so that measurement is an upper bound. GPUs we did not measure borrow the T4's η and are
labelled predicted. The workloads are scenarios in [`configs/workloads.yaml`](configs/workloads.yaml).

<!-- BEGIN generated:recommendation -->
| workload | model | quant | ctx/user | users | min tok/s/user | smallest GPU that meets it | predicted tok/s/user | predicted aggregate tok/s | measured check | rejected by measurement |
|---|---|---|---|---|---|---|---|---|---|---|
| Single-user assistant | 1.5B | Q4_K_M | 4096 | 1 | 15 | **laptop** | 47.8 | 48 | 96.6 tok/s/user measured at 1 users (measured GPU) | none |
| Team invoice extraction | 3B | Q4_K_M | 4096 | 8 | 15 | **T4** | 45.6 | 365 | 23.4 tok/s/user measured at 8 users (measured GPU) | laptop (predicted 17.8; 11.9 tok/s/user measured at 8 users) |
| Department assistant | 3B | Q8_0 | 4096 | 16 | 15 | **T4** | 25.0 | 400 | 23.7 tok/s/user measured at 8 users (measured GPU) | none |
| Many users, long context | 3B | F16 | 8192 | 32 | 10 | **A10** | 17.2 | 550 | not measured (predicted GPU (T4 eta)) | none |
| Larger model (extrapolated, not measured) | 7B | Q4_K_M | 8192 | 16 | 15 | **A10** | 22.0 | 352 | not measured (predicted GPU (T4 eta)) | none |
<!-- END generated:recommendation -->

**What 4-bit costs on invoice extraction.** 50 synthetic Indian GST invoices in two layouts. Each one is extracted with
JSON-schema-constrained output and scored strictly on 8 fields: dates normalised to ISO, amounts within ±0.01, names
compared ignoring case and spacing. "All fields" means all 8 are correct. With 50 invoices the 95% intervals are wide,
so small differences are not findings.

<!-- BEGIN generated:fourbit -->
- **1.5B** on the T4: 50% of invoices fully correct at Q4_K_M vs 54% at F16 (-4 pts; 95% CIs overlap). Mean field accuracy 92.2% vs 92.2%.
- **3B** on the T4: 62% of invoices fully correct at Q4_K_M vs 40% at F16 (+22 pts; 95% CIs overlap). Mean field accuracy 87.0% vs 79.5%.

| tier | model | Q4_K_M all fields [95% CI] | Q8_0 | F16 | Q4_K_M − F16 | field acc. Q4_K_M | Q8_0 | F16 |
|---|---|---|---|---|---|---|---|---|
| laptop | 1.5B | 48% [35–61] | 54% [40–67] | 54% [40–67] | -6 pts; 95% CIs overlap | 92.8% | 92.5% | 92.2% |
| laptop | 3B | 64% [50–76] | 38% [26–52] | did not fit |  | 87.5% | 78.5% |  |
| t4 | 1.5B | 50% [37–63] | 52% [39–65] | 54% [40–67] | -4 pts; 95% CIs overlap | 92.2% | 92.2% | 92.2% |
| t4 | 3B | 62% [48–74] | 42% [29–56] | 40% [28–54] | +22 pts; 95% CIs overlap | 87.0% | 80.2% | 79.5% |
<!-- END generated:fourbit -->

![Fig 3](figures/fig3_quality_vs_speed.png)
*Fig 3. Extraction quality against aggregate throughput at 4 users, per model and quant.*

The full per-field breakdown and per-config medians are in [`results/derived/tables.md`](results/derived/tables.md).

---

## Repo map

| Path | Role |
|---|---|
| [`configs/grid.yaml`](configs/grid.yaml) | Models, quants, concurrency, prompt/output length, reps; which model is calibration vs holdout |
| [`configs/hardware.json`](configs/hardware.json) | GPU VRAM and bandwidth, each with a source |
| [`configs/workloads.yaml`](configs/workloads.yaml) | Scenarios for the recommendation table |
| [`scripts/download_models.py`](scripts/download_models.py) | Fetch GGUFs, `config.json` and the tokenizer from the official Qwen repos |
| [`scripts/run_grid.py`](scripts/run_grid.py) | Grid runner: launch → warm up → bench reps → stop; resumable |
| [`sizer/server.py`](sizer/server.py) | Start/stop `llama-server`, health check, OOM detection, VRAM before/after load, logs |
| [`sizer/bench.py`](sizer/bench.py) | Async streaming load generator: TTFT, TPOT, tok/s, peak VRAM |
| [`sizer/prompts.py`](sizer/prompts.py) | Prompts of exact token length with unique prefixes |
| [`sizer/invoices.py`](sizer/invoices.py), [`sizer/extract_eval.py`](sizer/extract_eval.py) | Synthetic invoices + ground truth; structured extraction and field scoring |
| [`sizer/calculator.py`](sizer/calculator.py) | Memory and decode models, calibration, `size` / `recommend` |
| [`sizer/cli.py`](sizer/cli.py) | `python -m sizer bench \| extract \| calibrate \| size \| recommend` |
| [`analysis/report.py`](analysis/report.py) | Figures, tables, and the generated blocks of this README |
| [`notebooks/kaggle_t4.ipynb`](notebooks/kaggle_t4.ipynb) | Unattended T4 run: build llama.cpp, run the grid and extraction, zip results |
| [`tests/`](tests/) | GPU-free tests against a mock `llama-server` (`tests/mock_server.py`) |
| [`results/<tier>/`](results/) | Raw `bench.csv`, `extract.csv`, raw model outputs, server logs (committed) |
| [`results/derived/`](results/derived/), [`figures/`](figures/) | Generated by `analysis/report.py` |

## What I learned

The engineering notes are in [NOTES.md](NOTES.md): where llama.cpp b13171 differs from what the plan assumed (`--fit`
on by default, per-slot context padding, the host-RAM prompt cache), the Kaggle CUDA 13 build fix, Windows process
cleanup, why the fitted memory overhead differs by quant (the input embedding table stays in host RAM), and why one
η per GPU cannot cover both one user and many.

## Reproduce

Laptop (Windows, NVIDIA GPU). Python 3.12 venv; nothing is installed globally.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python -m pytest                                   # GPU-free, against the mock server

# llama.cpp b13171: llama-b13171-bin-win-cuda-12.4-x64.zip + cudart-llama-bin-win-cuda-12.4-x64.zip -> bin\llama-b13171\
# NVIDIA Control Panel: CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback (otherwise OOM is hidden)
.venv\Scripts\python scripts\download_models.py
.venv\Scripts\python scripts\run_grid.py --tier laptop --binary bin\llama-b13171\llama-server.exe
.venv\Scripts\python -m sizer extract --tier laptop --binary bin\llama-b13171\llama-server.exe
.venv\Scripts\python analysis\report.py                          # figures, tables, README blocks
```

One config is enough for a quick check:
`run_grid.py --tier laptop --binary ... --model Qwen/Qwen2.5-1.5B-Instruct --quants Q4_K_M --concurrency 1`.

T4 (Kaggle): upload [`notebooks/kaggle_t4.ipynb`](notebooks/kaggle_t4.ipynb), set `REPO_REF`, enable GPU T4 and
Internet, then *Save & Run All (Commit)*. Unzip the output `results_t4.zip` at the repo root so it lands in `results/t4/`,
then run `analysis/report.py`.
