"""Run the benchmark grid: per (model, quant, concurrency) launch a server, bench every rep, stop.

    python scripts/run_grid.py --tier laptop --binary bin/llama-b13171/llama-server.exe
    python scripts/run_grid.py --tier t4 --binary /kaggle/working/llama.cpp/build/bin/llama-server \
        --models-dir /tmp/models --model Qwen/Qwen2.5-1.5B-Instruct
    python scripts/run_grid.py --tier dryrun --binary mock --tokenizer whitespace

Rows go to results/<tier>/bench.csv and server logs to results/<tier>/logs/.

Resumable: (run_id, rep) pairs already in bench.csv with status ok or oom are skipped; error rows
are retried on the next run. One failing config never stops the grid.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sizer.bench import run_reps  # noqa: E402
from sizer.common import (BENCH_COLUMNS, DEFAULT_GRID, DEFAULT_MODELS_DIR, DEFAULT_RESULTS_DIR,  # noqa: E402
                          append_row, find_gguf, load_grid, model_dir, read_rows, run_id, utc_now)
from sizer.gpu import Gpu  # noqa: E402
from sizer.prompts import load_tokenizer  # noqa: E402
from sizer.server import PID_FILE_NAME, LlamaServer, engine_version, kill_stale  # noqa: E402

DONE_STATUSES = {"ok", "oom"}


def done_pairs(csv_path: Path) -> set[tuple[str, int]]:
    return {(r["run_id"], int(r["rep"])) for r in read_rows(csv_path) if r.get("status") in DONE_STATUSES}


def tokenizer_spec(arg: str | None, models_dir: Path, model_id: str) -> str:
    if arg:
        return arg
    local = model_dir(models_dir, model_id)
    return str(local) if (local / "tokenizer.json").exists() else model_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, help="laptop | t4 | dryrun ...")
    ap.add_argument("--binary", required=True, help="path to llama-server, or 'mock'")
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--results-dir", help="default: results/<tier>/ (tiers never overwrite each other)")
    ap.add_argument("--model", action="append", help="only these model ids (repeatable)")
    ap.add_argument("--quants", nargs="+", help="only these quants")
    ap.add_argument("--concurrency", nargs="+", type=int, help="only these concurrency levels")
    ap.add_argument("--reps", type=int, help="override grid reps")
    ap.add_argument("--output-tokens", type=int, help="override grid output_tokens (tests)")
    ap.add_argument("--tokenizer", help="'whitespace' for the mock; default: model's local tokenizer")
    ap.add_argument("--health-timeout", type=float, default=120)
    a = ap.parse_args(argv)

    grid = load_grid(a.grid)
    models_dir = Path(a.models_dir)
    results_dir = Path(a.results_dir) if a.results_dir else DEFAULT_RESULTS_DIR / a.tier
    csv_path = results_dir / "bench.csv"
    logs_dir = results_dir / "logs"
    pid_file = results_dir / PID_FILE_NAME
    kill_stale(pid_file)

    models = [m for m in grid["models"] if not a.model or m["id"] in a.model]
    quants = [q for q in grid["quants"] if not a.quants or q in a.quants]
    concs = [c for c in grid["concurrency"] if not a.concurrency or c in a.concurrency]
    P = grid["prompt_tokens"]
    O = a.output_tokens or grid["output_tokens"]
    n_reps = a.reps or grid["reps"]
    margin = grid.get("ctx_margin", 64)

    gpu = Gpu()
    gpu_name = gpu.name() if gpu.available else "none"
    version = engine_version(a.binary)
    print(f"tier={a.tier} gpu={gpu_name} engine={version} -> {csv_path}")
    done = done_pairs(csv_path)
    tokenizers: dict[str, object] = {}
    t_start = time.monotonic()
    counts = {"ok": 0, "oom": 0, "error": 0, "skipped": 0}

    for m in models:
        for q in quants:
            for c in concs:
                rid = run_id(a.tier, m["id"], q, c, P, O)
                missing = [r for r in range(1, n_reps + 1) if (rid, r) not in done]
                if not missing:
                    counts["skipped"] += n_reps
                    print(f"skip  {rid} (all {n_reps} reps done)")
                    continue
                slots = c
                ctx_total = slots * (P + O + margin)
                base = dict(run_id=rid, tier=a.tier, gpu_name=gpu_name, engine_version=version, model=m["id"],
                            quant=q, slots=slots, ctx_total=ctx_total, prompt_tokens=P, output_tokens=O,
                            concurrency=c, tokens_estimated="", notes="")

                def write(row: dict) -> None:
                    append_row(csv_path, row, BENCH_COLUMNS)
                    counts[row["status"]] = counts.get(row["status"], 0) + 1
                    print(f"  rep {row['rep']}: {row['status']} agg={row.get('agg_tok_s')} tok/s "
                          f"req={row.get('req_tok_s_p50')} tok/s peak={row.get('peak_vram_mb')} MiB")

                def fail_rows(status: str, message: str, extra: dict | None = None) -> None:
                    for r in missing:
                        write({**base, **(extra or {}), "timestamp": utc_now(), "rep": r, "status": status,
                               "notes": message.replace("\n", " ")[:500]})

                print(f"run   {rid} reps={missing}")
                shards = find_gguf(models_dir, m["id"], q)
                if not shards:
                    fail_rows("error", f"GGUF not found under {models_dir} for {m['id']} {q}")
                    continue
                base["weight_bytes"] = sum(p.stat().st_size for p in shards)
                server = LlamaServer(a.binary, shards[0], ctx_total, slots, logs_dir / f"{rid}.log", gpu=gpu,
                                     health_timeout=a.health_timeout, pid_file=pid_file)
                try:
                    with server:
                        res = server.start()
                        vram = dict(idle_vram_mb=_r(res.idle_vram_mb), loaded_vram_mb=_r(res.loaded_vram_mb))
                        if res.status != "ok":
                            print(f"  launch {res.status}: {res.message}")
                            fail_rows(res.status, res.message, vram)
                            continue
                        base.update(vram)
                        expected = P + O + margin
                        base["notes"] = f"n_ctx_slot={res.n_ctx_slot}"
                        if res.n_ctx_slot != expected:
                            base["notes"] += f" (requested {expected}; llama.cpp pads to 256)"
                        spec = tokenizer_spec(a.tokenizer, models_dir, m["id"])
                        if spec not in tokenizers:
                            tokenizers[spec] = load_tokenizer(spec)
                        run_reps(res.url, tokenizers[spec], c, P, O, missing, base, gpu=gpu,
                                 warmup=grid.get("warmup_requests", 2), min_requests=grid.get("min_requests", 8),
                                 on_row=write)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    traceback.print_exc()
                    done_now = done_pairs(csv_path)
                    missing = [r for r in missing if (rid, r) not in done_now]
                    fail_rows("error", f"{e.__class__.__name__}: {e}")

    mins = (time.monotonic() - t_start) / 60
    print(f"done in {mins:.1f} min: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


def _r(v):
    return "" if v is None else round(v)


if __name__ == "__main__":
    raise SystemExit(main())
