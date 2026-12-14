"""KV-cache quantization project: shared constants, paths and the memory model.

Memory model: VRAM = idle + weights + overhead + KV, with weights = GGUF file size, KV per token
= L * H_kv * head_dim * (s_k + s_v), the architecture read from config.json, and the GPU's size, idle and
overhead from kvq/laptop_gpu.json (fitted on earlier runs on this laptop; provenance inside).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from kvq import REPO_ROOT
from kvq.harness.common import DEFAULT_MODELS_DIR, find_gguf, model_dir
from kvq.harness.memory import LLAMA_CPP_CTX_PAD, MIB, ModelArch, load_arch

KVQ_DIR = REPO_ROOT / "kvq"
RESULTS = KVQ_DIR / "results"
FIGURES = KVQ_DIR / "figures"
PREDICTIONS = KVQ_DIR / "predictions.csv"
GPU_FILE = KVQ_DIR / "laptop_gpu.json"
WIKITEXT = REPO_ROOT / "data" / "wikitext-2-raw" / "wiki.test.raw"
WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
DEFAULT_BIN_DIR = REPO_ROOT / "bin" / "llama-b13171"

GPU_ID = "laptop"  # the 4 GB GTX 1650 described in kvq/laptop_gpu.json

# bytes per element; q8_0 = 34 B per 32-element block, q4_0 = 18 B per 32-element block
BYTES_PER_ELEM = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}

# (K type, V type); the last one is the asymmetric combo, skipped if the server will not start with it
KV_CONFIGS = [("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "q4_0")]
CTX_GRID = [2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768]
FLASH_ATTN = "on"  # a quantized V cache requires flash attention in llama.cpp; on for every run, f16 included

MODELS = [
    {"id": "microsoft/Phi-3.5-mini-instruct", "label": "Phi-3.5-mini", "role": "main",
     "gguf_repo": "bartowski/Phi-3.5-mini-instruct-GGUF", "gguf": "Phi-3.5-mini-instruct-Q4_K_M.gguf"},
    {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5-3B", "role": "control",
     "gguf_repo": "Qwen/Qwen2.5-3B-Instruct-GGUF", "gguf": None},
]
MAIN = MODELS[0]


BITS = {"f16": "16-bit", "q8_0": "8-bit", "q4_0": "4-bit"}


def kv_label(k: str, v: str) -> str:
    """Reader-facing name: '16-bit', '8-bit', '4-bit', or '8-bit K / 4-bit V'."""
    return BITS[k] if k == v else f"{BITS[k]} K / {BITS[v]} V"


def gguf_path(model: dict, models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    if model["gguf"]:
        p = model_dir(models_dir, model["id"]) / model["gguf"]
        if not p.exists():
            raise FileNotFoundError(f"{p} (download: hf download {model['gguf_repo']} {model['gguf']})")
        return p
    shards = find_gguf(models_dir, model["id"], "Q4_K_M")
    if len(shards) != 1:
        raise FileNotFoundError(f"expected one Q4_K_M GGUF for {model['id']}, found {shards}")
    return shards[0]


def max_positions(model: dict, models_dir: Path = DEFAULT_MODELS_DIR) -> int:
    cfg = json.loads((model_dir(models_dir, model["id"]) / "config.json").read_text(encoding="utf-8"))
    return int(cfg["max_position_embeddings"])


def kv_bytes_per_token(arch: ModelArch, k: str, v: str) -> float:
    return arch.n_layers * arch.n_kv_heads * arch.head_dim * (BYTES_PER_ELEM[k] + BYTES_PER_ELEM[v])


def padded(ctx: int) -> int:
    return math.ceil(ctx / LLAMA_CPP_CTX_PAD) * LLAMA_CPP_CTX_PAD


def laptop_calibration() -> dict:
    return json.loads(GPU_FILE.read_text(encoding="utf-8"))["calibration"]


def gpu_budget_mib() -> float:
    gpu = json.loads(GPU_FILE.read_text(encoding="utf-8"))["gpu"]
    return float(gpu.get("measured_total_mib") or gpu["vram_gb"] * 1024)


def predicted_vram_mib(p: dict, ctx: int) -> float:
    """p is a predictions.csv row (strings ok). Total used VRAM, idle included, as NVML reports it."""
    return (float(p["idle_mib"]) + (float(p["weight_bytes"]) + float(p["overhead_bytes"])
                                    + float(p["kv_bytes_per_token"]) * padded(ctx)) / MIB)


def load_model_arch(model: dict) -> ModelArch:
    return load_arch(model["id"])
