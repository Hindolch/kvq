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


def cmd_extract(a) -> int:
    """Invoice extraction check: one server launch per (model, quant), slots = extract concurrency."""
    import asyncio
    import json
    import traceback

    from sizer.common import EXTRACT_COLUMNS, find_gguf, load_grid, model_short, read_rows
    from sizer.extract_eval import parse_output, run_extraction, score
    from sizer.gpu import Gpu
    from sizer.invoices import SCORED_FIELDS, generate
    from sizer.server import PID_FILE_NAME, LlamaServer, engine_version, kill_stale

    grid = load_grid(a.grid)
    ex = grid["extract"]
    conc, n_inv, ctx_slot = ex["concurrency"], a.n or ex["n_invoices"], ex["ctx_per_slot"]
    results_dir = Path(a.results_dir) if a.results_dir else DEFAULT_RESULTS_DIR / a.tier
    csv_path, raw_dir = results_dir / "extract.csv", results_dir / "extract_raw"
    pid_file = results_dir / PID_FILE_NAME
    kill_stale(pid_file)
    invoices = generate(n_inv, ex["seed"])
    models = [m for m in grid["models"] if not a.model or m["id"] in a.model]
    quants = [q for q in grid["quants"] if not a.quants or q in a.quants]
    gpu = Gpu()
    gpu_name = gpu.name() if gpu.available else "none"
    version = engine_version(a.binary)
    done = {(r["run_id"], r["invoice_id"]) for r in read_rows(csv_path) if r.get("status") in ("ok", "oom")}
    print(f"extract tier={a.tier} gpu={gpu_name} engine={version} invoices={n_inv} -> {csv_path}")

    for m in models:
        for q in quants:
            rid = f"{a.tier}__extract__{model_short(m['id'])}__{q}__c{conc}"
            todo = [inv for inv in invoices if (rid, inv.invoice_id) not in done]
            if not todo:
                print(f"skip  {rid}")
                continue
            base = dict(run_id=rid, tier=a.tier, gpu_name=gpu_name, engine_version=version, model=m["id"], quant=q)

            def write_fail(status: str, msg: str) -> None:
                for inv in todo:
                    append_row(csv_path, {**base, "timestamp": utc_now(), "invoice_id": inv.invoice_id,
                                          "template": inv.template, "status": status, "notes": msg[:500]},
                               EXTRACT_COLUMNS)
                print(f"  {status}: {msg[:200]}")

            print(f"run   {rid} invoices={len(todo)}")
            shards = find_gguf(Path(a.models_dir), m["id"], q)
            if not shards:
                write_fail("error", f"GGUF not found under {a.models_dir} for {m['id']} {q}")
                continue
            server = LlamaServer(a.binary, shards[0], conc * ctx_slot, conc,
                                 results_dir / "logs" / f"{rid}.log", gpu=gpu,
                                 health_timeout=a.health_timeout, pid_file=pid_file)
            try:
                with server:
                    res = server.start()
                    if res.status != "ok":
                        write_fail(res.status, res.message)
                        continue
                    mode, outs = asyncio.run(run_extraction(res.url, todo, conc))
                raw_dir.mkdir(parents=True, exist_ok=True)
                n_all = 0
                with open(raw_dir / f"{rid}.jsonl", "a", encoding="utf-8") as raw:
                    for inv, o in zip(todo, outs):
                        raw.write(json.dumps({"invoice_id": inv.invoice_id, "mode": mode, **o}) + "\n")
                        ok_http = o.get("http_status") == 200
                        pred, valid = parse_output(o["content"]) if ok_http else (None, False)
                        s = score(pred, inv.truth)
                        n_all += all(s.values())
                        usage = o.get("usage") or {}
                        append_row(csv_path, {
                            **base, "timestamp": utc_now(), "invoice_id": inv.invoice_id, "template": inv.template,
                            "mode": mode, "json_valid": valid, "n_correct": sum(s.values()),
                            "all_correct": all(s.values()), **{f"ok_{f}": s[f] for f in SCORED_FIELDS},
                            "latency_ms": round(o["latency_ms"]) if o.get("latency_ms") else "",
                            "prompt_tokens": usage.get("prompt_tokens", ""),
                            "completion_tokens": usage.get("completion_tokens", ""),
                            "status": "ok" if ok_http else "error",
                            "notes": "" if ok_http else str(o.get("error", ""))[:300],
                        }, EXTRACT_COLUMNS)
                print(f"  mode={mode} all-fields-correct {n_all}/{len(todo)}")
            except KeyboardInterrupt:
                raise
            except Exception as e:
                traceback.print_exc()
                write_fail("error", f"{e.__class__.__name__}: {e}")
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

    from sizer.common import DEFAULT_GRID, DEFAULT_MODELS_DIR

    e = sub.add_parser("extract", help="invoice extraction check: launch server per (model, quant), score fields")
    e.add_argument("--tier", required=True)
    e.add_argument("--binary", required=True, help="path to llama-server, or 'mock'")
    e.add_argument("--grid", default=str(DEFAULT_GRID))
    e.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    e.add_argument("--results-dir", help="default: results/<tier>/")
    e.add_argument("--model", action="append")
    e.add_argument("--quants", nargs="+")
    e.add_argument("--n", type=int, help="number of invoices (default: grid extract.n_invoices)")
    e.add_argument("--health-timeout", type=float, default=120)
    e.set_defaults(func=cmd_extract)

    a = ap.parse_args(argv)
    return a.func(a)
