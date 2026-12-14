"""Sizing calculator: memory model, bandwidth-bound decode model, calibration and validation.

Memory:  VRAM = weights + KV + overhead_gpu
         KV   = 2 * L * H_kv * d_head * C * U * s_kv
Decode:  step_time = (weight_bytes + U * KV_bytes_read_per_seq) / (eta_gpu * bandwidth)
         per-user tok/s = 1 / step_time;  aggregate tok/s = U / step_time

Architecture numbers are read from each model's config.json, never hardcoded. eta and overhead are fitted on
the calibration (1.5B) runs only; the holdout (3B) runs are used only to report error.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from sizer.common import DEFAULT_MODELS_DIR, find_gguf, model_dir

MIB = 2**20
LLAMA_CPP_CTX_PAD = 256  # b13171 pads each slot's context up to a multiple of 256 (see NOTES.md)

# Bits per weight implied by the GGUF block layouts, used only when no file size is known.
# F16: 2 bytes/weight. Q8_0: blocks of 32 int8 + one fp16 scale = 34 bytes / 32 weights.
# Q4_K_M mixes Q4_K/Q6_K tensors, so it has no single nominal value: it is fitted from real file sizes.
NOMINAL_BPW = {"F16": 16.0, "Q8_0": 8.5}


# ---------------------------------------------------------------- architecture

@dataclass(frozen=True)
class ModelArch:
    name: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden: int
    intermediate: int
    vocab: int
    tied_embeddings: bool
    attn_bias: bool
    n_params: int

    def kv_bytes_per_token(self, s_kv: float = 2) -> float:
        """K and V, every layer, one token."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * s_kv


SUPPORTED = {"qwen2", "llama", "mistral", "qwen3"}


def count_params(cfg: dict) -> int:
    """Dense decoder-only transformer (Qwen2/Llama family) parameter count from config.json."""
    mt = cfg.get("model_type")
    if mt not in SUPPORTED:
        raise ValueError(f"model_type {mt!r} not supported by the parameter counter (supported: {sorted(SUPPORTED)})")
    h, inter, L, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg.get("num_key_value_heads", nh)
    d = cfg.get("head_dim") or h // nh
    bias = mt == "qwen2" or bool(cfg.get("attention_bias", False))
    q, kv, o = h * nh * d, 2 * h * nkv * d, nh * d * h
    attn = q + kv + o + ((nh * d + 2 * nkv * d) if bias else 0)
    if mt == "qwen3":
        attn += 2 * d  # q_norm, k_norm
    mlp = 3 * h * inter
    per_layer = attn + mlp + 2 * h  # input + post-attention RMSNorm
    emb = V * h * (1 if cfg.get("tie_word_embeddings", False) else 2)
    return L * per_layer + emb + h  # + final norm


def arch_from_config(cfg: dict, name: str = "") -> ModelArch:
    nh = cfg["num_attention_heads"]
    return ModelArch(
        name=name or cfg.get("_name_or_path", ""), n_layers=cfg["num_hidden_layers"], n_heads=nh,
        n_kv_heads=cfg.get("num_key_value_heads", nh), head_dim=cfg.get("head_dim") or cfg["hidden_size"] // nh,
        hidden=cfg["hidden_size"], intermediate=cfg["intermediate_size"], vocab=cfg["vocab_size"],
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        attn_bias=cfg.get("model_type") == "qwen2" or bool(cfg.get("attention_bias", False)),
        n_params=count_params(cfg))


def load_arch(model_id: str, models_dir: Path = DEFAULT_MODELS_DIR) -> ModelArch:
    """config.json from models/<short>/ (download_models.py puts it there), else from the HF Hub."""
    local = model_dir(models_dir, model_id) / "config.json"
    if not local.exists():
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(model_id, "config.json"))
    return arch_from_config(json.loads(local.read_text(encoding="utf-8")), model_id)


# ---------------------------------------------------------------- memory model

def llama_cpp_ctx(ctx: int, pad: int = LLAMA_CPP_CTX_PAD) -> int:
    return math.ceil(ctx / pad) * pad


def kv_bytes(arch: ModelArch, ctx_per_user: int, users: int, s_kv: float = 2) -> float:
    return arch.kv_bytes_per_token(s_kv) * ctx_per_user * users


def fitted_bpw(known: list[tuple[int, int]]) -> float | None:
    """Median bits/weight from (file_bytes, n_params) pairs of real GGUF files."""
    vals = [b * 8 / p for b, p in known if b and p]
    return statistics.median(vals) if vals else None


def weight_bytes(arch: ModelArch, quant: str, models_dir: Path = DEFAULT_MODELS_DIR,
                 known_sizes: dict | None = None, bpw_fit: dict | None = None) -> tuple[float, str]:
    """(bytes, how). Order: local GGUF files > measured weight_bytes > P*bpw (fitted, then nominal)."""
    shards = find_gguf(models_dir, arch.name, quant)
    if shards:
        return float(sum(p.stat().st_size for p in shards)), "gguf file size"
    if known_sizes and (arch.name, quant) in known_sizes:
        return float(known_sizes[(arch.name, quant)]), "gguf file size (from bench.csv)"
    if bpw_fit and quant in bpw_fit:
        return arch.n_params * bpw_fit[quant] / 8, f"P x {bpw_fit[quant]:.3f} bpw (fitted from GGUF files)"
    if quant in NOMINAL_BPW:
        return arch.n_params * NOMINAL_BPW[quant] / 8, f"P x {NOMINAL_BPW[quant]} bpw (block format)"
    raise ValueError(f"no weight size for {arch.name} {quant}: download the GGUF or measure it first")


@dataclass
class VramBreakdown:
    weights: float
    kv: float
    overhead: float

    @property
    def total(self) -> float:
        return self.weights + self.kv + self.overhead


def vram(arch: ModelArch, weights: float, ctx_per_user: int, users: int, overhead: float,
         s_kv: float = 2) -> VramBreakdown:
    return VramBreakdown(weights, kv_bytes(arch, ctx_per_user, users, s_kv), overhead)


def fits(total_bytes: float, usable_bytes: float) -> bool:
    return total_bytes <= usable_bytes


def max_users(arch: ModelArch, weights: float, ctx_per_user: int, overhead: float, usable_bytes: float,
              s_kv: float = 2) -> int:
    free = usable_bytes - weights - overhead
    per_user = kv_bytes(arch, ctx_per_user, 1, s_kv)
    return max(0, int(free // per_user)) if per_user > 0 else 0


# ---------------------------------------------------------------- decode model

def decode_speed(weights: float, kv_read_per_seq: float, users: int, bandwidth_bytes_s: float,
                 eta: float = 1.0) -> tuple[float, float]:
    """(per-user tok/s, aggregate tok/s) for a memory-bandwidth-bound decode step."""
    step = (weights + users * kv_read_per_seq) / (eta * bandwidth_bytes_s)
    return 1 / step, users / step


# ---------------------------------------------------------------- hardware

def load_hardware(path: Path | None = None) -> dict[str, dict]:
    from sizer import REPO_ROOT

    p = path or REPO_ROOT / "configs" / "hardware.json"
    gpus = json.loads(Path(p).read_text(encoding="utf-8"))["gpus"]
    for g in gpus:
        if not (g.get("source_url") or g.get("source")):
            raise ValueError(f"hardware.json row {g['id']} has no source")
    return {g["id"]: g for g in gpus}


def usable_bytes(gpu: dict) -> float:
    mib = gpu.get("measured_total_mib") or gpu["vram_gb"] * 1024
    return mib * MIB


# ---------------------------------------------------------------- calibration and validation

NUMERIC = ["weight_bytes", "slots", "ctx_total", "prompt_tokens", "output_tokens", "concurrency", "ttft_p50_ms",
           "tpot_p50_ms", "req_tok_s_p50", "agg_tok_s", "idle_vram_mb", "loaded_vram_mb", "peak_vram_mb"]
N_CTX_SLOT_RE = re.compile(r"n_ctx_slot=(\d+)")


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def config_medians(rows: list[dict]) -> list[dict]:
    """Collapse reps to one record per (tier, model, quant, concurrency, prompt, output): the median of the
    latest ok row per rep. Configs with no ok rep but an oom row come back with status 'oom'."""
    latest: dict = {}
    for r in rows:  # later rows win (error rows are retried by run_grid)
        latest[(r["run_id"], r["rep"])] = r
    groups: dict = {}
    for r in latest.values():
        key = (r["tier"], r["model"], r["quant"], int(r["concurrency"]), int(r["prompt_tokens"]), int(r["output_tokens"]))
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        rec = dict(zip(["tier", "model", "quant", "concurrency", "prompt_tokens", "output_tokens"], key))
        if not ok:
            rec["status"] = "oom" if any(r["status"] == "oom" for r in rs) else "error"
            rec["weight_bytes"] = _f(rs[0].get("weight_bytes"))
            rec["idle_vram_mb"] = _f(rs[0].get("idle_vram_mb"))
            out.append(rec)
            continue
        rec["status"] = "ok"
        rec["n_reps"] = len(ok)
        for c in NUMERIC:
            vals = [x for x in (_f(r.get(c)) for r in ok) if x is not None]
            rec[c] = statistics.median(vals) if vals else None
        m = N_CTX_SLOT_RE.search(ok[0].get("notes", ""))
        rec["n_ctx_slot"] = int(m.group(1)) if m else None
        out.append(rec)
    return out


def _ctx_slot(rec: dict, margin: int = 64) -> int:
    if rec.get("n_ctx_slot"):
        return int(rec["n_ctx_slot"])
    return llama_cpp_ctx(int(rec["prompt_tokens"] + rec["output_tokens"] + margin))


def kv_read_tokens(rec: dict) -> float:
    """Average tokens each sequence attends over during decode: prompt + half the output."""
    return rec["prompt_tokens"] + rec["output_tokens"] / 2


def fit(records: list[dict], archs: dict[str, ModelArch], gpu: dict, calib_models: set[str]) -> dict:
    """Fit eta (median measured/predicted per-user decode) and overhead (median loaded - idle - weights - KV)
    on calibration-model ok records of one tier."""
    bw = gpu["bandwidth_gbs"] * 1e9
    ratios, overheads, idles = [], [], []
    for r in records:
        if r["status"] != "ok" or r["model"] not in calib_models:
            continue
        a = archs[r["model"]]
        kv_alloc = kv_bytes(a, _ctx_slot(r), int(r["concurrency"]))
        if r.get("loaded_vram_mb") is not None and r.get("idle_vram_mb") is not None:
            overheads.append((r["loaded_vram_mb"] - r["idle_vram_mb"]) * MIB - r["weight_bytes"] - kv_alloc)
            idles.append(r["idle_vram_mb"])
        if r.get("req_tok_s_p50"):
            kv_read = a.kv_bytes_per_token() * kv_read_tokens(r)
            pred, _ = decode_speed(r["weight_bytes"], kv_read, int(r["concurrency"]), bw, eta=1.0)
            ratios.append(r["req_tok_s_p50"] / pred)
    if not ratios:
        raise ValueError(f"no calibration runs for {gpu['id']}")
    return {"gpu": gpu["id"], "eta": statistics.median(ratios), "overhead_bytes": statistics.median(overheads) if overheads else None,
            "idle_mib": statistics.median(idles) if idles else None, "n_configs": len(ratios),
            "eta_min": min(ratios), "eta_max": max(ratios)}


def predict_record(r: dict, arch: ModelArch, gpu: dict, cal: dict) -> dict:
    """Predictions for one measured config with the fitted eta/overhead of its GPU."""
    bw = gpu["bandwidth_gbs"] * 1e9
    users = int(r["concurrency"])
    v = vram(arch, r["weight_bytes"], _ctx_slot(r), users, cal["overhead_bytes"] or 0)
    kv_read = arch.kv_bytes_per_token() * kv_read_tokens(r)
    per_user, agg = decode_speed(r["weight_bytes"], kv_read, users, bw, cal["eta"])
    idle = (r.get("idle_vram_mb") or cal.get("idle_mib") or 0) * MIB
    return {"pred_vram_mib": v.total / MIB, "pred_fits": fits(v.total + idle, usable_bytes(gpu)),
            "pred_req_tok_s": per_user, "pred_agg_tok_s": agg}


def rel_err(pred: float | None, meas: float | None) -> float | None:
    if pred is None or not meas:
        return None
    return (pred - meas) / meas


# ---------------------------------------------------------------- end-to-end: calibrate, size, recommend

PREDICT_FROM = "T4"  # unmeasured GPUs borrow this GPU's eta and overhead (PRD), and are labelled 'predicted'


def bench_tiers(results_dir: Path, hardware: dict[str, dict]) -> dict[str, Path]:
    """{gpu_id: results/<tier>/bench.csv} for every hardware row whose tier has a bench.csv."""
    out = {}
    for gid, g in hardware.items():
        p = Path(results_dir) / str(g.get("tier", "")) / "bench.csv"
        if g.get("tier") and p.exists():
            out[gid] = p
    return out


def calibrate_all(results_dir: Path, grid: dict, hardware: dict[str, dict],
                  models_dir: Path = DEFAULT_MODELS_DIR) -> tuple[dict, list[dict]]:
    """Fit every measured GPU on the calibration models, then predict every measured config.
    Returns (calibration dict, validation records)."""
    from sizer.common import read_rows

    calib_models = {m["id"] for m in grid["models"] if m.get("role") == "calibration"}
    margin = grid.get("ctx_margin", 64)
    tiers = bench_tiers(results_dir, hardware)
    if not tiers:
        raise FileNotFoundError(f"no results/<tier>/bench.csv under {results_dir} for any hardware.json tier")
    recs_by_gpu = {gid: config_medians(read_rows(p)) for gid, p in tiers.items()}
    models = sorted({r["model"] for recs in recs_by_gpu.values() for r in recs})
    archs = {m: load_arch(m, models_dir) for m in models}

    known_sizes: dict = {}
    for recs in recs_by_gpu.values():
        for r in recs:
            if r.get("weight_bytes"):
                known_sizes[(r["model"], r["quant"])] = r["weight_bytes"]
    quants = sorted({q for _, q in known_sizes})
    bpw = {q: fitted_bpw([(b, archs[m].n_params) for (m, qq), b in known_sizes.items() if qq == q]) for q in quants}

    cal = {"calibration_models": sorted(calib_models), "predict_unmeasured_from": PREDICT_FROM,
           "bpw_fit": bpw, "known_sizes": [[m, q, b] for (m, q), b in sorted(known_sizes.items())],
           "sources": {gid: str(p) for gid, p in tiers.items()}, "gpus": {}}
    for gid, recs in recs_by_gpu.items():
        cal["gpus"][gid] = fit(recs, archs, hardware[gid], calib_models)

    validation = []
    for gid, recs in recs_by_gpu.items():
        g, c = hardware[gid], cal["gpus"][gid]
        for r in recs:
            if r["status"] not in ("ok", "oom") or not r.get("weight_bytes"):
                continue
            row = {"gpu": gid, "tier": r["tier"], "model": r["model"], "quant": r["quant"],
                   "concurrency": r["concurrency"], "split": "calibration" if r["model"] in calib_models else "holdout",
                   "status": r["status"]}
            if r["status"] == "oom":
                r = {**r, "n_ctx_slot": llama_cpp_ctx(int(r["prompt_tokens"] + r["output_tokens"] + margin))}
            p = predict_record(r, archs[r["model"]], g, c)
            row.update(pred_vram_mib=p["pred_vram_mib"], pred_fits=p["pred_fits"],
                       fit_check="match" if p["pred_fits"] == (r["status"] == "ok") else "MISMATCH")
            if r["status"] == "ok":
                meas_vram = (r["peak_vram_mb"] - r["idle_vram_mb"]) if r.get("peak_vram_mb") is not None \
                    and r.get("idle_vram_mb") is not None else None
                row.update(meas_vram_mib=meas_vram, err_vram=rel_err(p["pred_vram_mib"], meas_vram),
                           meas_req_tok_s=r["req_tok_s_p50"], pred_req_tok_s=p["pred_req_tok_s"],
                           err_req_tok_s=rel_err(p["pred_req_tok_s"], r["req_tok_s_p50"]),
                           meas_agg_tok_s=r["agg_tok_s"], pred_agg_tok_s=p["pred_agg_tok_s"],
                           err_agg_tok_s=rel_err(p["pred_agg_tok_s"], r["agg_tok_s"]))
            validation.append(row)
    return cal, validation


def gpu_calibration(cal: dict, gpu_id: str) -> tuple[dict, str]:
    """(fit for this GPU, 'measured' | 'predicted')."""
    if gpu_id in cal["gpus"]:
        return cal["gpus"][gpu_id], "measured"
    src = cal.get("predict_unmeasured_from", PREDICT_FROM)
    if src not in cal["gpus"]:
        raise ValueError(f"{gpu_id} is unmeasured and needs {src}'s calibration, which is missing")
    return {**cal["gpus"][src], "idle_mib": 0.0}, "predicted"


def size(model_id: str, quant: str, ctx: int, users: int, gpu: dict, cal: dict,
         models_dir: Path = DEFAULT_MODELS_DIR) -> dict:
    """Everything `python -m sizer size` prints, for one GPU."""
    arch = load_arch(model_id, models_dir)
    known = {(m, q): b for m, q, b in cal.get("known_sizes", [])}
    w, how = weight_bytes(arch, quant, models_dir, known, cal.get("bpw_fit"))
    c, label = gpu_calibration(cal, gpu["id"])
    ctx_slot = llama_cpp_ctx(ctx)
    overhead = c["overhead_bytes"] or 0.0
    v = vram(arch, w, ctx_slot, users, overhead)
    usable = usable_bytes(gpu) - (c.get("idle_mib") or 0) * MIB
    kv_read = arch.kv_bytes_per_token() * ctx  # conservative: every user at full context
    per_user, agg = decode_speed(w, kv_read, users, gpu["bandwidth_gbs"] * 1e9, c["eta"])
    return {"gpu": gpu["id"], "gpu_name": gpu["name"], "label": label, "model": model_id, "quant": quant,
            "ctx": ctx, "ctx_slot": ctx_slot, "users": users, "weights_how": how, "weights_mib": w / MIB,
            "kv_mib": v.kv / MIB, "overhead_mib": overhead / MIB, "total_mib": v.total / MIB,
            "usable_mib": usable / MIB, "fits": fits(v.total, usable),
            "max_users": max_users(arch, w, ctx_slot, overhead, usable),
            "per_user_tok_s": per_user, "agg_tok_s": agg, "eta": c["eta"], "bandwidth_gbs": gpu["bandwidth_gbs"]}


def recommend(model_id: str, quant: str, ctx: int, users: int, min_tok_s: float, hardware: dict[str, dict],
              cal: dict, models_dir: Path = DEFAULT_MODELS_DIR) -> list[dict]:
    """All GPUs, smallest first (VRAM, then bandwidth); 'meets' = fits and per-user tok/s >= min_tok_s.
    The first row that meets is the recommendation (smallest GPU, not cheapest: no price data; see NOTES.md)."""
    rows = []
    for g in sorted(hardware.values(), key=lambda g: (g["vram_gb"], g["bandwidth_gbs"])):
        s = size(model_id, quant, ctx, users, g, cal, models_dir)
        s["meets"] = s["fits"] and s["per_user_tok_s"] >= min_tok_s
        rows.append(s)
    first = next((r for r in rows if r["meets"]), None)
    for r in rows:
        r["recommended"] = r is first
    return rows
