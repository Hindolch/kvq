"""Shared helpers: grid config, model file discovery, CSV I/O."""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from sizer import REPO_ROOT

DEFAULT_GRID = REPO_ROOT / "configs" / "grid.yaml"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

BENCH_COLUMNS = [
    "run_id", "timestamp", "tier", "gpu_name", "engine_version", "model", "quant", "weight_bytes",
    "slots", "ctx_total", "prompt_tokens", "output_tokens", "concurrency", "rep",
    "ttft_p50_ms", "tpot_p50_ms", "req_tok_s_p50", "agg_tok_s",
    "idle_vram_mb", "loaded_vram_mb", "peak_vram_mb", "status", "tokens_estimated", "notes",
]

EXTRACT_COLUMNS = [
    "run_id", "timestamp", "tier", "gpu_name", "engine_version", "model", "quant", "invoice_id", "template",
    "mode", "json_valid", "n_correct", "all_correct",
    "ok_invoice_number", "ok_invoice_date", "ok_vendor_name", "ok_vendor_gstin", "ok_buyer_name",
    "ok_subtotal", "ok_tax_amount", "ok_total_amount",
    "latency_ms", "prompt_tokens", "completion_tokens", "status", "notes",
]

# GGUF filename suffix per quant in the official Qwen/*-GGUF repos.
QUANT_FILE_TAG = {"Q4_K_M": "q4_k_m", "Q8_0": "q8_0", "F16": "fp16"}


def load_grid(path: Path | str = DEFAULT_GRID) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_short(model_id: str) -> str:
    """'Qwen/Qwen2.5-3B-Instruct' -> 'qwen2.5-3b-instruct'."""
    return model_id.split("/")[-1].lower()


def model_dir(models_dir: Path, model_id: str) -> Path:
    return Path(models_dir) / model_short(model_id)


def gguf_pattern(model_id: str, quant: str) -> re.Pattern:
    tag = QUANT_FILE_TAG.get(quant, quant.lower())
    stem = re.escape(model_short(model_id))
    # single file, or split shards: name-q-00001-of-00002.gguf
    return re.compile(rf"^{stem}-{re.escape(tag)}(-\d{{5}}-of-\d{{5}})?\.gguf$", re.IGNORECASE)


def find_gguf(models_dir: Path, model_id: str, quant: str) -> list[Path]:
    """All shards for (model, quant), sorted; first entry is what llama-server gets."""
    d = model_dir(models_dir, model_id)
    if not d.exists():
        return []
    pat = gguf_pattern(model_id, quant)
    return sorted(p for p in d.iterdir() if pat.match(p.name))


def run_id(tier: str, model_id: str, quant: str, concurrency: int, prompt_tokens: int, output_tokens: int) -> str:
    return f"{tier}__{model_short(model_id)}__{quant}__c{concurrency}__p{prompt_tokens}__o{output_tokens}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_row(path: Path, row: dict, columns: list[str]) -> None:
    """Append one row, writing the header if the file is new. Flushed immediately (resumability)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    extra = set(row) - set(columns)
    if extra:
        raise ValueError(f"unexpected columns: {sorted(extra)}")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in columns})
        f.flush()


def read_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
