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


DERIVED = DEFAULT_RESULTS_DIR / "derived"
VALIDATION_COLUMNS = ["gpu", "tier", "model", "quant", "concurrency", "split", "status", "pred_fits", "fit_check",
                      "meas_vram_mib", "pred_vram_mib", "err_vram", "meas_req_tok_s", "pred_req_tok_s",
                      "err_req_tok_s", "meas_agg_tok_s", "pred_agg_tok_s", "err_agg_tok_s"]


def _pct(x):
    return "" if x is None else f"{x * 100:+.1f}%"


def cmd_calibrate(a) -> int:
    import csv
    import json

    from sizer.calculator import MIB, calibrate_all, load_hardware
    from sizer.common import load_grid

    cal, val = calibrate_all(Path(a.results_dir), load_grid(a.grid), load_hardware(), Path(a.models_dir))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    with open(out / "validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=VALIDATION_COLUMNS)
        w.writeheader()
        for r in val:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for gid, c in cal["gpus"].items():
        oh = "" if c["overhead_bytes"] is None else f"{c['overhead_bytes'] / MIB:.0f} MiB"
        print(f"{gid}: eta={c['eta']:.3f} (range {c['eta_min']:.3f}-{c['eta_max']:.3f}, {c['n_configs']} configs) "
              f"overhead={oh}")
    print(f"\n{'gpu':8} {'model':28} {'quant':7} {'c':>2} {'split':11} {'status':6} {'vram':>8} {'per-user':>9} "
          f"{'agg':>8}  fit")
    for r in val:
        print(f"{r['gpu']:8} {r['model']:28} {r['quant']:7} {r['concurrency']:>2} {r['split']:11} {r['status']:6} "
              f"{_pct(r.get('err_vram')):>8} {_pct(r.get('err_req_tok_s')):>9} {_pct(r.get('err_agg_tok_s')):>8}  "
              f"{r['fit_check']}")
    print(f"\nwrote {out / 'calibration.json'} and {out / 'validation.csv'}")
    return 0


def _load_cal(path: str) -> dict:
    import json

    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `python -m sizer calibrate` first")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_size(a) -> int:
    from sizer.calculator import load_hardware, size

    hw = load_hardware()
    if a.gpu not in hw:
        raise SystemExit(f"unknown GPU {a.gpu!r}; choose from {sorted(hw)}")
    s = size(a.model, a.quant, a.ctx, a.users, hw[a.gpu], _load_cal(a.calibration), Path(a.models_dir))
    print(f"{s['model']} {s['quant']}, {s['users']} users x {s['ctx']} ctx on {s['gpu_name']} [{s['label']}]")
    print(f"  fits:        {'YES' if s['fits'] else 'NO'}  ({s['total_mib']:,.0f} of {s['usable_mib']:,.0f} MiB usable)")
    print(f"  weights:     {s['weights_mib']:,.0f} MiB  ({s['weights_how']})")
    print(f"  KV cache:    {s['kv_mib']:,.0f} MiB  ({s['users']} x {s['ctx_slot']} tokens, fp16)")
    print(f"  overhead:    {s['overhead_mib']:,.0f} MiB  (fitted)")
    print(f"  decode:      {s['per_user_tok_s']:,.1f} tok/s per user, {s['agg_tok_s']:,.0f} tok/s aggregate "
          f"(eta {s['eta']:.2f} x {s['bandwidth_gbs']} GB/s; decode-only, full context)")
    print(f"  max users at {s['ctx']} ctx: {s['max_users']}")
    return 0


def cmd_recommend(a) -> int:
    from sizer.calculator import load_hardware, recommend

    rows = recommend(a.model, a.quant, a.ctx, a.users, a.min_tok_s, load_hardware(), _load_cal(a.calibration),
                     Path(a.models_dir))
    print(f"{a.model} {a.quant}, {a.users} users x {a.ctx} ctx, >= {a.min_tok_s} tok/s per user "
          "(smallest GPU first)")
    print(f"  {'gpu':10} {'label':9} {'fits':4} {'VRAM MiB':>14} {'tok/s/user':>10} {'agg tok/s':>9} {'max users':>9}")
    for r in rows:
        mark = "->" if r["recommended"] else "  "
        print(f"{mark}{r['gpu']:10} {r['label']:9} {'yes' if r['fits'] else 'no':4} "
              f"{r['total_mib']:>6,.0f}/{r['usable_mib']:<7,.0f} {r['per_user_tok_s']:>10.1f} {r['agg_tok_s']:>9.0f} "
              f"{r['max_users']:>9}")
    if not any(r["recommended"] for r in rows):
        print("  no GPU in hardware.json meets the target")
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

    c = sub.add_parser("calibrate", help="fit eta/overhead per GPU on 1.5B runs; validate on 3B holdout")
    c.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    c.add_argument("--grid", default=str(DEFAULT_GRID))
    c.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    c.add_argument("--out-dir", default=str(DERIVED))
    c.set_defaults(func=cmd_calibrate)

    for name, fn, helptext in [("size", cmd_size, "VRAM breakdown, fit and decode speed on one GPU"),
                               ("recommend", cmd_recommend, "rank every GPU in hardware.json, smallest first")]:
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--model", required=True, help="HF id; config.json is read from models/ or the Hub")
        s.add_argument("--quant", required=True, choices=["Q4_K_M", "Q8_0", "F16"])
        s.add_argument("--ctx", type=int, required=True, help="context tokens per user")
        s.add_argument("--users", type=int, required=True)
        if name == "size":
            s.add_argument("--gpu", required=True, help="id from configs/hardware.json, e.g. T4")
        else:
            s.add_argument("--min-tok-s", type=float, required=True, help="minimum decode tok/s per user")
        s.add_argument("--calibration", default=str(DERIVED / "calibration.json"))
        s.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
        s.set_defaults(func=fn)

    a = ap.parse_args(argv)
    return a.func(a)
