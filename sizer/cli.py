"""python -m sizer bench | size | recommend | calibrate"""

from __future__ import annotations

import argparse
from pathlib import Path

from sizer.common import BENCH_COLUMNS, DEFAULT_RESULTS_DIR, append_row, utc_now


def cmd_bench(a) -> int:
    from sizer.bench import run_reps
    from sizer.gpu import Gpu
    from sizer.prompts import load_tokenizer

    gpu = Gpu()
    base = dict(run_id=f"{a.tier}__{a.tag or 'adhoc'}__c{a.concurrency}__p{a.prompt_tokens}__o{a.output_tokens}",
                tier=a.tier, gpu_name=gpu.name() if gpu.available else "none", engine_version=a.engine_version,
                model=a.model, quant=a.quant, weight_bytes="", slots="", ctx_total="",
                idle_vram_mb="", loaded_vram_mb="", notes=f"tag={a.tag}" if a.tag else "")
    out = Path(a.out)

    def write(row):
        append_row(out, row, BENCH_COLUMNS)
        print({k: row[k] for k in ("rep", "status", "ttft_p50_ms", "tpot_p50_ms", "req_tok_s_p50",
                                   "agg_tok_s", "peak_vram_mb", "tokens_estimated", "notes")})

    print(f"{utc_now()} bench {a.url} c={a.concurrency} p={a.prompt_tokens} o={a.output_tokens} -> {out}")
    run_reps(a.url, load_tokenizer(a.tokenizer), a.concurrency, a.prompt_tokens, a.output_tokens,
             list(range(1, a.reps + 1)), base, gpu=gpu, warmup=a.warmup, on_row=write)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="benchmark an already-running OpenAI-compatible server")
    b.add_argument("--url", default="http://localhost:8080")
    b.add_argument("--concurrency", type=int, default=1)
    b.add_argument("--prompt-tokens", type=int, default=512)
    b.add_argument("--output-tokens", type=int, default=128)
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--tag", default="")
    b.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct",
                   help="HF repo id or local dir; 'whitespace' for the mock server")
    b.add_argument("--tier", default="adhoc")
    b.add_argument("--model", default="")
    b.add_argument("--quant", default="")
    b.add_argument("--engine-version", default="")
    b.add_argument("--out", default=str(DEFAULT_RESULTS_DIR / "bench_adhoc.csv"),
                   help="ad-hoc runs stay out of bench.csv, which run_grid.py owns")
    b.set_defaults(func=cmd_bench)

    a = ap.parse_args(argv)
    return a.func(a)
