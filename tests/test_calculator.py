"""Calculator unit tests on hand-worked examples. Configs below are the published Qwen2.5 config.json fields."""

from __future__ import annotations

import pytest

from sizer.calculator import (MIB, arch_from_config, config_medians, count_params, decode_speed, fit, fits,
                              fitted_bpw, kv_bytes, llama_cpp_ctx, load_hardware, max_users, predict_record,
                              rel_err, usable_bytes, vram, weight_bytes)

QWEN_1_5B = {"model_type": "qwen2", "hidden_size": 1536, "intermediate_size": 8960, "num_hidden_layers": 28,
             "num_attention_heads": 12, "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True}
QWEN_3B = {"model_type": "qwen2", "hidden_size": 2048, "intermediate_size": 11008, "num_hidden_layers": 36,
           "num_attention_heads": 16, "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True}


def test_param_count_qwen_1_5b_by_hand():
    # per layer: q 1536*1536 + k,v 2*1536*256 + o 1536*1536 + biases (1536 + 2*256)
    #            + mlp 3*1536*8960 + 2 norms of 1536            = 46,797,824
    # 28 layers = 1,310,339,072; tied embedding 151936*1536 = 233,373,696; final norm 1536
    assert count_params(QWEN_1_5B) == 1_543_714_304  # equals the Hugging Face model card total


def test_param_count_qwen_3b_by_hand():
    # per layer: 2*2048^2 + 2*2048*256 + (2048 + 512) + 3*2048*11008 + 2*2048 = 77,076,992; x36 = 2,774,771,712
    # + 151936*2048 = 311,164,928 + 2048
    assert count_params(QWEN_3B) == 3_085_938_688


def test_param_count_untied_and_unsupported():
    untied = {**QWEN_1_5B, "tie_word_embeddings": False}
    assert count_params(untied) - count_params(QWEN_1_5B) == 151936 * 1536
    with pytest.raises(ValueError):
        count_params({**QWEN_1_5B, "model_type": "mixtral"})


def test_kv_bytes_by_hand():
    a = arch_from_config(QWEN_1_5B, "q")
    assert a.head_dim == 128
    assert a.kv_bytes_per_token() == 2 * 28 * 2 * 128 * 2 == 28_672  # bytes/token, fp16 cache
    # 4 slots x 768 ctx (llama.cpp pads 704 -> 768): 3072 tokens * 28,672 B = 84 MiB exactly
    assert kv_bytes(a, 768, 4) == 88_080_384 == 84 * MIB
    assert kv_bytes(a, 768, 4, s_kv=1) == 42 * MIB  # q8 cache halves it


def test_llama_cpp_ctx_padding():
    assert llama_cpp_ctx(704) == 768
    assert llama_cpp_ctx(768) == 768
    assert llama_cpp_ctx(4096) == 4096
    assert llama_cpp_ctx(1) == 256


def test_vram_total_and_fit():
    a = arch_from_config(QWEN_1_5B, "q")
    v = vram(a, weights=1_000 * MIB, ctx_per_user=768, users=4, overhead=300 * MIB)
    assert v.kv == 84 * MIB
    assert v.total == (1_000 + 84 + 300) * MIB
    assert fits(v.total, 4096 * MIB)
    assert not fits(5000 * MIB, 4096 * MIB)


def test_max_users_by_hand():
    a = arch_from_config(QWEN_1_5B, "q")
    # free = 4096 - 1000 - 300 = 2796 MiB; per user at 4096 ctx = 4096 * 28,672 B = 112 MiB -> 24 users (24.96)
    assert max_users(a, 1000 * MIB, 4096, 300 * MIB, 4096 * MIB) == 24
    assert max_users(a, 5000 * MIB, 4096, 0, 4096 * MIB) == 0


def test_decode_speed_by_hand():
    # step = (1e9 + 4 * 1e6) / (0.5 * 100e9) = 0.02008 s
    per_user, agg = decode_speed(1e9, 1e6, 4, 100e9, eta=0.5)
    assert per_user == pytest.approx(1 / 0.02008)
    assert agg == pytest.approx(4 / 0.02008)
    # single user, eta 1: tok/s = bandwidth / weights
    assert decode_speed(2e9, 0, 1, 320e9)[0] == pytest.approx(160.0)


def test_weight_bytes_fallbacks(tmp_path):
    a = arch_from_config(QWEN_1_5B, "Qwen/Qwen2.5-1.5B-Instruct")
    b, how = weight_bytes(a, "Q8_0", tmp_path)
    assert b == a.n_params * 8.5 / 8 and "block format" in how
    b, how = weight_bytes(a, "Q4_K_M", tmp_path, known_sizes={(a.name, "Q4_K_M"): 1_117_320_736})
    assert b == 1_117_320_736
    b, how = weight_bytes(a, "Q4_K_M", tmp_path, bpw_fit={"Q4_K_M": 5.0})
    assert b == a.n_params * 5.0 / 8 and "fitted" in how
    with pytest.raises(ValueError):
        weight_bytes(a, "Q4_K_M", tmp_path)
    d = tmp_path / "qwen2.5-1.5b-instruct"
    d.mkdir()
    (d / "qwen2.5-1.5b-instruct-q4_k_m.gguf").write_bytes(b"x" * 123)
    assert weight_bytes(a, "Q4_K_M", tmp_path) == (123.0, "gguf file size")


def test_fitted_bpw():
    assert fitted_bpw([(1_000, 1_000), (2_000, 1_000), (3_000, 1_000)]) == 16.0
    assert fitted_bpw([]) is None


def test_hardware_json_rows_have_sources_and_specs():
    hw = load_hardware()
    assert {"laptop", "T4", "L4", "A10", "A100-80GB", "RTX4090"} <= set(hw)
    for g in hw.values():
        assert g["vram_gb"] > 0 and g["bandwidth_gbs"] > 0
        assert g.get("source_url") or g.get("source")
        if g["id"] != "laptop":
            assert g["source_url"].startswith("https://")
    assert usable_bytes(hw["T4"]) == 15360 * MIB
    assert usable_bytes(hw["L4"]) == 24 * 1024 * MIB


def _row(model, quant, c, rep, req, loaded, status="ok", weight=1000 * MIB, run_suffix=""):
    return {"run_id": f"t__{model}__{quant}__c{c}{run_suffix}", "tier": "t", "model": model, "quant": quant,
            "concurrency": str(c), "prompt_tokens": "512", "output_tokens": "128", "rep": str(rep),
            "status": status, "weight_bytes": str(weight), "slots": str(c), "ctx_total": str(704 * c),
            "req_tok_s_p50": str(req), "agg_tok_s": "", "idle_vram_mb": "100", "loaded_vram_mb": str(loaded),
            "peak_vram_mb": str(loaded), "ttft_p50_ms": "", "tpot_p50_ms": "", "notes": "n_ctx_slot=768; x"}


def test_config_medians_and_latest_wins():
    rows = [_row("m", "Q", 1, 1, 10, 2000), _row("m", "Q", 1, 2, 30, 2000), _row("m", "Q", 1, 3, 20, 2000),
            _row("m", "Q", 4, 1, 0, 0, status="error"), _row("m", "Q", 4, 1, 50, 2100),  # retried: ok wins
            _row("m", "F", 1, 1, 0, 0, status="oom")]
    recs = {(r["quant"], r["concurrency"]): r for r in config_medians(rows)}
    assert recs[("Q", 1)]["req_tok_s_p50"] == 20 and recs[("Q", 1)]["n_reps"] == 3
    assert recs[("Q", 1)]["n_ctx_slot"] == 768
    assert recs[("Q", 4)]["status"] == "ok" and recs[("Q", 4)]["req_tok_s_p50"] == 50
    assert recs[("F", 1)]["status"] == "oom"


def test_fit_recovers_eta_and_overhead_and_ignores_holdout():
    a = arch_from_config(QWEN_1_5B, "cal")
    gpu = {"id": "g", "bandwidth_gbs": 100, "vram_gb": 4, "measured_total_mib": 4096}
    true_eta, true_overhead = 0.6, 250 * MIB
    rows = []
    for c in (1, 4, 8):
        kv_read = a.kv_bytes_per_token() * (512 + 64)
        per_user, _ = decode_speed(1000 * MIB, kv_read, c, 100e9, eta=true_eta)
        kv_alloc = kv_bytes(a, 768, c)
        loaded = 100 + (1000 * MIB + kv_alloc + true_overhead) / MIB
        rows += [_row("cal", "Q", c, rep, per_user, loaded) for rep in (1, 2, 3)]
    # a holdout model with a very different speed must not move the fit
    rows += [_row("hold", "Q", 1, rep, 1.0, 9999) for rep in (1, 2, 3)]
    recs = config_medians(rows)
    archs = {"cal": a, "hold": a}
    cal = fit(recs, archs, gpu, calib_models={"cal"})
    assert cal["eta"] == pytest.approx(true_eta)
    assert cal["overhead_bytes"] == pytest.approx(true_overhead)
    assert cal["n_configs"] == 3
    pred = predict_record(next(r for r in recs if r["model"] == "cal" and r["concurrency"] == 4), a, gpu, cal)
    assert pred["pred_fits"]
    assert pred["pred_vram_mib"] == pytest.approx(1000 + 84 + 250)


def test_rel_err():
    assert rel_err(110, 100) == pytest.approx(0.10)
    assert rel_err(None, 100) is None and rel_err(5, 0) is None
