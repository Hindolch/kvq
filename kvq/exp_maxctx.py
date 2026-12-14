"""Experiment 1: which contexts fit on the 4 GB GPU per (model, KV type), and Phi-3.5 decode speed per KV type.

    python -m kvq.exp_maxctx                 # both parts, resumable (done rows are skipped)
    python -m kvq.exp_maxctx --part fit
    python -m kvq.exp_maxctx --part decode

fit:    for model x KV type x ctx: launch llama-server (1 slot, -fa on), record ok/oom and VRAM after load,
        send one 8-token request to prove the server can generate, stop.
        -> kvq/results/maxctx.csv
decode: Phi-3.5 only, ctx 2048, 1 user, kvq.harness.bench.run_reps per KV type.
        -> kvq/results/decode.csv
Every row records cache_type_k, cache_type_v and flash_attn.
"""

from __future__ import annotations

import argparse
import time

import httpx

from kvq.common import (CTX_GRID, DEFAULT_BIN_DIR, FLASH_ATTN, GPU_ID, KV_CONFIGS, MAIN, MODELS, PREDICTIONS,
                        RESULTS, gguf_path, predicted_vram_mib)
from kvq.harness.bench import run_reps
from kvq.harness.common import BENCH_COLUMNS, DEFAULT_MODELS_DIR, append_row, model_dir, read_rows, utc_now
from kvq.harness.gpu import Gpu
from kvq.harness.prompts import load_tokenizer
from kvq.harness.server import LlamaServer, engine_version, kill_stale

KV_COLS = ["cache_type_k", "cache_type_v", "flash_attn"]
MAXCTX_COLUMNS = [
    "timestamp", "gpu_name", "engine_version", "model", *KV_COLS, "ctx", "n_ctx_slot", "status",
    "smoke_ok", "idle_vram_mb", "loaded_vram_mb", "predicted_vram_mb", "load_s", "message", "log",
]
DECODE_COLUMNS = BENCH_COLUMNS + KV_COLS
DECODE_CTX, DECODE_PROMPT, DECODE_OUT, DECODE_REPS, DECODE_MIN_REQ = 2048, 1536, 256, 3, 4
PID_FILE = RESULTS / ".server.pid"


def predictions() -> dict[tuple, dict]:
    rows = read_rows(PREDICTIONS)
    if not rows:
        raise SystemExit(f"{PREDICTIONS} missing: run `python -m kvq.predict` first (predictions come before runs)")
    return {(r["model"], r["cache_type_k"], r["cache_type_v"]): r for r in rows}


def smoke(url: str) -> bool:
    try:
        r = httpx.post(f"{url}/v1/chat/completions", timeout=120,
                       json={"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8,
                             "temperature": 0})
        return r.status_code == 200 and bool(r.json()["choices"][0]["message"]["content"] is not None)
    except (httpx.HTTPError, KeyError, ValueError):
        return False


def server(binary, model, k, v, ctx, log, gpu) -> LlamaServer:
    return LlamaServer(binary=binary, model_path=gguf_path(model), ctx_total=ctx, slots=1, log_path=log, gpu=gpu,
                       pid_file=PID_FILE, cache_type_k=k, cache_type_v=v, flash_attn=FLASH_ATTN,
                       health_timeout=180)


def run_fit(binary: str, gpu: Gpu, engine: str) -> None:
    out = RESULTS / "maxctx.csv"
    preds = predictions()
    done = {(r["model"], r["cache_type_k"], r["cache_type_v"], int(r["ctx"])) for r in read_rows(out)
            if r["status"] in ("ok", "oom", "skipped")}
    for m in MODELS:
        for k, v in KV_CONFIGS:
            unsupported = False
            for ctx in CTX_GRID:
                if (m["id"], k, v, ctx) in done:
                    continue
                row = {"gpu_name": gpu.name(), "engine_version": engine, "model": m["id"], "cache_type_k": k,
                       "cache_type_v": v, "flash_attn": FLASH_ATTN, "ctx": ctx,
                       "predicted_vram_mb": round(predicted_vram_mib(preds[(m["id"], k, v)], ctx))}
                if unsupported:
                    append_row(out, {**row, "timestamp": utc_now(), "status": "skipped",
                                     "message": "server would not start with this KV combo (see first row)"},
                               MAXCTX_COLUMNS)
                    continue
                log = RESULTS / "logs" / f"maxctx_{m['label']}_{k}_{v}_{ctx}.log"
                kill_stale(PID_FILE)
                t0 = time.monotonic()
                srv = server(binary, m, k, v, ctx, log, gpu)
                res = srv.start()
                load_s = time.monotonic() - t0
                ok = res.status == "ok" and smoke(res.url)
                srv.stop()
                row.update(timestamp=utc_now(), n_ctx_slot=res.n_ctx_slot or "", status=res.status,
                           smoke_ok=int(ok) if res.status == "ok" else "",
                           idle_vram_mb=res.idle_vram_mb if res.idle_vram_mb is not None else "",
                           loaded_vram_mb=res.loaded_vram_mb if res.loaded_vram_mb is not None else "",
                           load_s=f"{load_s:.1f}", message=res.message, log=str(log.relative_to(RESULTS)))
                append_row(out, row, MAXCTX_COLUMNS)
                print(f"{m['label']:13s} K={k:5s} V={v:5s} ctx={ctx:6d} (slot {res.n_ctx_slot}) {res.status:5s} "
                      f"smoke={ok} loaded={res.loaded_vram_mb} MiB predicted={row['predicted_vram_mb']} MiB "
                      f"{res.message[:90]}")
                # an asymmetric combo that cannot even start at the smallest ctx is logged once and skipped
                if res.status == "error" and k != v and ctx == CTX_GRID[0]:
                    unsupported = True
                time.sleep(2)  # let the driver release memory before the next idle reading


def run_decode(binary: str, gpu: Gpu, engine: str) -> None:
    out = RESULTS / "decode.csv"
    fit_rows = read_rows(RESULTS / "maxctx.csv")
    done = {(r["cache_type_k"], r["cache_type_v"], r["rep"]) for r in read_rows(out) if r["status"] == "ok"}
    tok = load_tokenizer(model_dir(DEFAULT_MODELS_DIR, MAIN["id"]))
    for k, v in KV_CONFIGS:
        fit = [r for r in fit_rows if r["model"] == MAIN["id"] and r["cache_type_k"] == k
               and r["cache_type_v"] == v and int(r["ctx"]) == DECODE_CTX]
        if fit and fit[0]["status"] != "ok":
            print(f"decode K={k} V={v}: skipped, ctx {DECODE_CTX} did not start ({fit[0]['status']})")
            continue
        reps = [r for r in range(1, DECODE_REPS + 1) if (k, v, str(r)) not in done]
        if not reps:
            continue
        log = RESULTS / "logs" / f"decode_{MAIN['label']}_{k}_{v}.log"
        kill_stale(PID_FILE)
        srv = server(binary, MAIN, k, v, DECODE_CTX, log, gpu)
        res = srv.start()
        try:
            base = {"run_id": f"kvq-decode-{k}-{v}", "tier": GPU_ID, "gpu_name": gpu.name(), "engine_version": engine,
                    "model": MAIN["id"], "quant": "Q4_K_M", "weight_bytes": gguf_path(MAIN).stat().st_size,
                    "slots": 1, "ctx_total": DECODE_CTX, "idle_vram_mb": res.idle_vram_mb,
                    "loaded_vram_mb": res.loaded_vram_mb, "cache_type_k": k, "cache_type_v": v,
                    "flash_attn": FLASH_ATTN}
            if res.status != "ok":
                append_row(out, {**base, "timestamp": utc_now(), "status": res.status, "notes": res.message},
                           DECODE_COLUMNS)
                continue
            rows = run_reps(res.url, tok, 1, DECODE_PROMPT, DECODE_OUT, reps, base, gpu=gpu,
                            min_requests=DECODE_MIN_REQ, on_row=lambda r: append_row(out, r, DECODE_COLUMNS))
            for r in rows:
                print(f"decode K={k:5s} V={v:5s} rep {r['rep']}: {r['req_tok_s_p50']} tok/s  "
                      f"ttft {r['ttft_p50_ms']} ms  {r['notes']}")
        finally:
            srv.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=str(DEFAULT_BIN_DIR / "llama-server.exe"))
    ap.add_argument("--part", choices=["fit", "decode", "all"], default="all")
    a = ap.parse_args(argv)
    predictions()  # fail fast if predictions were not written first
    gpu = Gpu()
    engine = engine_version(a.binary)
    if a.part in ("fit", "all"):
        run_fit(a.binary, gpu, engine)
    if a.part in ("decode", "all"):
        run_decode(a.binary, gpu, engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
