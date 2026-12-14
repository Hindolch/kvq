"""Write kvq/predictions.csv: predicted max context per (model, KV type) on the 4 GB laptop GPU.

Run this BEFORE any experiment; exp_maxctx.py refuses to start without it and never rewrites it.

    python -m kvq.predict            # refuses to overwrite an existing file
    python -m kvq.predict --force

max ctx = largest multiple of 256 with idle + weights + overhead + kv_per_token * ctx <= 4096 MiB,
capped at the model's max_position_embeddings. Inputs: config.json (architecture), the GGUF file size
(weights), kvq/laptop_gpu.json (4096 MiB GPU; idle and overhead with their provenance).
"""

from __future__ import annotations

import argparse
import math

from kvq.common import (BYTES_PER_ELEM, CTX_GRID, GPU_ID, KV_CONFIGS, MODELS, PREDICTIONS, gguf_path,
                        gpu_budget_mib, kv_bytes_per_token, laptop_calibration, load_model_arch, max_positions)
from kvq.harness.memory import LLAMA_CPP_CTX_PAD, MIB
from kvq.harness.common import append_row, utc_now

COLUMNS = [
    "predicted_at", "gpu", "budget_mib", "model", "n_layers", "n_kv_heads", "head_dim",
    "cache_type_k", "cache_type_v", "bytes_per_elem_k", "bytes_per_elem_v", "kv_bytes_per_token",
    "weight_bytes", "idle_mib", "overhead_bytes", "free_for_kv_mib", "max_positions",
    "predicted_max_ctx", "predicted_max_ctx_in_grid",
]


def predict_rows() -> list[dict]:
    cal = laptop_calibration()
    budget = gpu_budget_mib()
    now = utc_now()
    rows = []
    for m in MODELS:
        arch = load_model_arch(m)
        w = gguf_path(m).stat().st_size
        cap = max_positions(m)
        for k, v in KV_CONFIGS:
            per_tok = kv_bytes_per_token(arch, k, v)
            free = budget * MIB - cal["idle_mib"] * MIB - w - cal["overhead_bytes"]
            max_ctx = max(0, math.floor(free / per_tok / LLAMA_CPP_CTX_PAD) * LLAMA_CPP_CTX_PAD)
            max_ctx = min(max_ctx, cap)
            in_grid = max([c for c in CTX_GRID if c <= max_ctx], default=0)
            rows.append({
                "predicted_at": now, "gpu": GPU_ID, "budget_mib": round(budget),
                "model": m["id"], "n_layers": arch.n_layers, "n_kv_heads": arch.n_kv_heads,
                "head_dim": arch.head_dim, "cache_type_k": k, "cache_type_v": v,
                "bytes_per_elem_k": BYTES_PER_ELEM[k], "bytes_per_elem_v": BYTES_PER_ELEM[v],
                "kv_bytes_per_token": round(per_tok), "weight_bytes": w, "idle_mib": cal["idle_mib"],
                "overhead_bytes": round(cal["overhead_bytes"]), "free_for_kv_mib": round(free / MIB),
                "max_positions": cap, "predicted_max_ctx": max_ctx, "predicted_max_ctx_in_grid": in_grid,
            })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite an existing predictions.csv")
    a = ap.parse_args(argv)
    if PREDICTIONS.exists() and not a.force:
        raise SystemExit(f"{PREDICTIONS} exists; predictions are written once, before the runs (--force to redo)")
    PREDICTIONS.unlink(missing_ok=True)
    for r in predict_rows():
        append_row(PREDICTIONS, r, COLUMNS)
        print(f"{r['model']:35s} K={r['cache_type_k']:5s} V={r['cache_type_v']:5s} "
              f"{r['kv_bytes_per_token']:>7} B/tok  free {r['free_for_kv_mib']} MiB -> max ctx {r['predicted_max_ctx']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
