"""Model architecture from config.json, and the constants of llama.cpp's KV allocation.

Architecture numbers are read from each model's config.json, never hardcoded. Carried over from the earlier
llm-sizer project (https://github.com/Hindolch/llm-sizer/tree/llm-sizer-final), trimmed to what kvq uses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from kvq.harness.common import DEFAULT_MODELS_DIR, model_dir

MIB = 2**20
LLAMA_CPP_CTX_PAD = 256  # b13171 pads each slot's context up to a multiple of 256 (see NOTES.md)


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


SUPPORTED = {"qwen2", "llama", "mistral", "qwen3", "phi3"}  # phi3: fused qkv/gate_up, same totals, no bias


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
