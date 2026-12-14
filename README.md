# llm-sizer

**Which GPU do I need to serve model X to N users at context C?** Measured on two GPU tiers (4 GB laptop GPU,
16 GB Kaggle T4) with llama.cpp, plus a sizing calculator validated against the measurements.

> Work in progress. Findings, figures and the GPU recommendation table are generated from `results/*/*.csv`
> once the grids have run.

## Quick start (laptop, Windows)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python -m pytest                      # GPU-free tests against tests/mock_server.py

# llama.cpp b13171 prebuilt CUDA 12.4 binary + cudart, unpacked to bin\llama-b13171\
.venv\Scripts\python scripts\download_models.py --model Qwen/Qwen2.5-1.5B-Instruct --quants Q4_K_M
.venv\Scripts\python scripts\run_grid.py --tier laptop --binary bin\llama-b13171\llama-server.exe `
    --model Qwen/Qwen2.5-1.5B-Instruct --quants Q4_K_M --concurrency 1
```

Invoice extraction check (writes `results/laptop/extract.csv`):

```powershell
.venv\Scripts\python -m sizer extract --tier laptop --binary bin\llama-b13171\llama-server.exe
```

Benchmark rows land in `results/laptop/bench.csv`, server logs in `results/laptop/logs/`. Re-running skips finished
(config, rep) pairs.

## T4 tier (Kaggle)

Upload `notebooks/kaggle_t4.ipynb`, set `REPO_URL`/`REPO_REF`, enable GPU T4 and Internet, then
*Save & Run All (Commit)*. Unzip the output `results_t4.zip` at the repo root.

See [NOTES.md](NOTES.md) for deviations from the original spec (llama.cpp flags, context padding, results layout).
