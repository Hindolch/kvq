"""Synthetic results/<tier>/ trees for testing calibrate/size/recommend/report without a GPU.

Rows are generated FROM the calculator's own model with a known eta and overhead, so a correct fit must recover
them. These numbers are test fixtures only and are never written under the repo's results/.
"""

from __future__ import annotations

import json
from pathlib import Path

from sizer.calculator import MIB, arch_from_config, decode_speed, kv_bytes
from sizer.common import BENCH_COLUMNS, EXTRACT_COLUMNS, append_row, run_id

CONFIGS = {
    "Qwen/Qwen2.5-1.5B-Instruct": {"model_type": "qwen2", "hidden_size": 1536, "intermediate_size": 8960,
                                   "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
                                   "vocab_size": 151936, "tie_word_embeddings": True},
    "Qwen/Qwen2.5-3B-Instruct": {"model_type": "qwen2", "hidden_size": 2048, "intermediate_size": 11008,
                                 "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2,
                                 "vocab_size": 151936, "tie_word_embeddings": True},
}
BPW = {"Q4_K_M": 5.0, "Q8_0": 8.5, "F16": 16.0}
TIERS = {"laptop": dict(bw=192e9, eta=0.55, overhead=150 * MIB, idle=158, total=4096),
         "t4": dict(bw=320e9, eta=0.65, overhead=300 * MIB, idle=0, total=15360)}


def write_models_dir(models_dir: Path) -> None:
    for mid, cfg in CONFIGS.items():
        d = Path(models_dir) / mid.split("/")[-1].lower()
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))


def write_results(results_dir: Path, models_dir: Path) -> None:
    write_models_dir(models_dir)
    P, O = 512, 128
    for tier, t in TIERS.items():
        for mid, cfg in CONFIGS.items():
            a = arch_from_config(cfg, mid)
            for q, bpw in BPW.items():
                w = a.n_params * bpw / 8
                for c in (1, 4, 8):
                    rid = run_id(tier, mid, q, c, P, O)
                    kv_alloc = kv_bytes(a, 768, c)
                    footprint = (w + kv_alloc + t["overhead"]) / MIB
                    base = dict(run_id=rid, tier=tier, gpu_name=tier, engine_version="b0", model=mid, quant=q,
                                weight_bytes=int(w), slots=c, ctx_total=704 * c, prompt_tokens=P, output_tokens=O,
                                concurrency=c, idle_vram_mb=t["idle"])
                    for rep in (1, 2, 3):
                        if footprint + t["idle"] > t["total"]:
                            row = {**base, "rep": rep, "status": "oom", "notes": "cudaMalloc failed: out of memory"}
                        else:
                            per_user, agg = decode_speed(w, a.kv_bytes_per_token() * (P + O / 2), c, t["bw"], t["eta"])
                            row = {**base, "rep": rep, "status": "ok", "loaded_vram_mb": t["idle"] + footprint,
                                   "peak_vram_mb": t["idle"] + footprint, "req_tok_s_p50": per_user,
                                   "agg_tok_s": agg * 0.8, "ttft_p50_ms": 100 * c, "tpot_p50_ms": 1000 / per_user,
                                   "tokens_estimated": False, "notes": "n_ctx_slot=768; requests=8/8"}
                        append_row(Path(results_dir) / tier / "bench.csv", row, BENCH_COLUMNS)
                if tier == "t4":
                    acc = {"Q4_K_M": 0.8, "Q8_0": 0.9, "F16": 0.9}[q] * (1.0 if "3B" in mid else 0.7)
                    for i in range(10):
                        ok = i < round(acc * 10)
                        append_row(Path(results_dir) / tier / "extract.csv", {
                            "run_id": f"{tier}__extract__{mid}__{q}", "tier": tier, "model": mid, "quant": q,
                            "invoice_id": f"inv{i:03d}", "template": "AB"[i % 2], "mode": "json_schema",
                            "json_valid": True, "n_correct": 8 if ok else 6, "all_correct": ok,
                            **{c: True for c in EXTRACT_COLUMNS if c.startswith("ok_")}, "status": "ok"},
                            EXTRACT_COLUMNS)
