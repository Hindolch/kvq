"""kvq: memory model arithmetic and the server's KV-cache flags (no GPU, no model files)."""

import sys
from pathlib import Path

import pytest

from kvq.common import BYTES_PER_ELEM, kv_bytes_per_token, padded, predicted_vram_mib
from kvq.harness.memory import MIB, arch_from_config, count_params
from kvq.harness.server import LlamaServer

PHI35 = {"model_type": "phi3", "hidden_size": 3072, "num_hidden_layers": 32, "num_attention_heads": 32,
         "num_key_value_heads": 32, "intermediate_size": 8192, "vocab_size": 32064, "tie_word_embeddings": False}
QWEN_3B = {"model_type": "qwen2", "hidden_size": 2048, "intermediate_size": 11008, "num_hidden_layers": 36,
           "num_attention_heads": 16, "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True}


def test_param_count_qwen_3b_by_hand():
    # per layer: 2*2048^2 + 2*2048*256 + (2048 + 512) + 3*2048*11008 + 2*2048 = 77,076,992; x36 = 2,774,771,712
    # + tied embedding 151936*2048 = 311,164,928 + final norm 2048
    assert count_params(QWEN_3B) == 3_085_938_688
    with pytest.raises(ValueError):
        count_params({**QWEN_3B, "model_type": "mixtral"})


def test_qwen_3b_kv_is_gqa_small():
    arch = arch_from_config(QWEN_3B, "qwen")
    assert arch.head_dim == 128
    assert kv_bytes_per_token(arch, "f16", "f16") == 36 * 2 * 128 * 4 == 36_864


def test_phi3_params_and_kv_bytes():
    arch = arch_from_config(PHI35, "phi")
    assert arch.n_params == 3_821_079_552  # published size: 3.8B
    assert kv_bytes_per_token(arch, "f16", "f16") == 32 * 32 * 96 * 4 == arch.kv_bytes_per_token()
    assert kv_bytes_per_token(arch, "q4_0", "q4_0") == 32 * 32 * 96 * 2 * 0.5625
    assert kv_bytes_per_token(arch, "q8_0", "q4_0") == 32 * 32 * 96 * (1.0625 + 0.5625)
    assert BYTES_PER_ELEM["q8_0"] == 34 / 32 and BYTES_PER_ELEM["q4_0"] == 18 / 32


def test_predicted_vram_pads_ctx():
    p = {"idle_mib": 100, "weight_bytes": 1000 * MIB, "overhead_bytes": -10 * MIB, "kv_bytes_per_token": MIB}
    assert padded(2000) == 2048 and padded(2048) == 2048 and padded(1) == 256
    assert predicted_vram_mib(p, 2000) == 100 + 1000 - 10 + 2048


def test_server_cache_flags_only_when_set():
    base = dict(binary=sys.executable,  # any existing file; command() is only built, not run
                model_path=Path("m.gguf"), ctx_total=2048, slots=1, log_path=Path("x.log"))
    plain = LlamaServer(**base).command(8080)
    assert "--cache-type-k" not in plain and "-fa" not in plain
    cmd = LlamaServer(**base, cache_type_k="q8_0", cache_type_v="q4_0", flash_attn="on").command(8080)
    assert cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert cmd[cmd.index("--cache-type-v") + 1] == "q4_0"
    assert cmd[cmd.index("-fa") + 1] == "on"
