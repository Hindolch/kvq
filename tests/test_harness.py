"""GPU-free tests of kvq.harness: everything runs against tests/mock_server.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from kvq import REPO_ROOT
from kvq.harness.bench import run_reps
from kvq.harness.common import BENCH_COLUMNS, append_row, find_gguf, read_rows
from kvq.harness.prompts import WhitespaceTokenizer, load_tokenizer, make_prompts
from kvq.harness.server import LlamaServer, engine_version, kill_tree, parse_n_ctx_slot

MODEL = "Qwen/Qwen2.5-3B-Instruct"


@pytest.fixture(autouse=True)
def fast_mock(monkeypatch):
    monkeypatch.setenv("MOCK_LOAD_DELAY", "0.2")
    monkeypatch.setenv("MOCK_TOKEN_DELAY_MS", "2")
    monkeypatch.setenv("MOCK_TTFT_MS", "5")


def fake_gguf(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_bytes(b"x" * 1000)
    return p


# ---------- prompts ----------

def test_whitespace_prompts_exact_and_unique():
    tok = WhitespaceTokenizer()
    ps = make_prompts(tok, 5, 64)
    assert all(tok.count_chat(p) == 64 for p in ps)
    assert len({p.split(".")[0] for p in ps}) == 5  # unique prefixes defeat prefix caching


LOCAL_TOK = REPO_ROOT / "models" / "phi-3.5-mini-instruct"


@pytest.mark.skipif(not (LOCAL_TOK / "tokenizer.json").exists(), reason="Phi-3.5 tokenizer not downloaded")
@pytest.mark.parametrize("n", [128, 512, 2048])
def test_hf_prompt_exact_length(n):
    tok = load_tokenizer(LOCAL_TOK)
    p = tok.build(n, "abc123")
    assert tok.count_chat(p) == n


# ---------- log parsing ----------

def test_parse_n_ctx_slot_real_line():
    line = "0.02.568.931 I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 768, kv_unified = 'false'"
    assert parse_n_ctx_slot(line) == 768


def test_parse_n_ctx_slot_raises_on_no_match():
    with pytest.raises(RuntimeError):
        parse_n_ctx_slot("nothing useful here")


def test_engine_version_mock():
    assert engine_version("mock") == "b0 (mock)"


# ---------- launcher + bench ----------

def test_launch_bench_stop(tmp_path):
    gguf = fake_gguf(tmp_path, "m-q4_k_m.gguf")
    slots, P, O = 2, 32, 16
    srv = LlamaServer("mock", gguf, slots * (P + O + 64), slots, tmp_path / "logs" / "r.log", health_timeout=30)
    with srv:
        res = srv.start()
        assert res.status == "ok", res.message
        assert res.n_ctx_slot == 256  # 112 padded to 256, as llama-server does
        out = tmp_path / "bench.csv"
        base = dict(run_id="t", tier="test", gpu_name="none", engine_version="b0", model=MODEL, quant="Q4_K_M",
                    weight_bytes=1000, slots=slots, ctx_total=slots * (P + O + 64), idle_vram_mb="",
                    loaded_vram_mb="", notes="")
        rows = run_reps(res.url, WhitespaceTokenizer(), slots, P, O, [1, 2], base, warmup=2,
                        on_row=lambda r: append_row(out, r, BENCH_COLUMNS))
    assert srv.proc.poll() is not None, "server must be stopped"
    assert len(rows) == 2
    back = read_rows(out)
    assert list(back[0].keys()) == BENCH_COLUMNS
    for r in back:
        assert r["status"] == "ok"
        assert r["tokens_estimated"] == "False"
        assert float(r["agg_tok_s"]) > 0 and float(r["ttft_p50_ms"]) > 0 and float(r["tpot_p50_ms"]) > 0
        assert "requests=8/8" in r["notes"] and "out_tok=16-16" in r["notes"]
        assert f"prompt_tok_server={P}" in r["notes"]


def test_oom_is_a_result(tmp_path):
    gguf = fake_gguf(tmp_path, "m-oom.gguf")
    with LlamaServer("mock", gguf, 512, 1, tmp_path / "oom.log", health_timeout=30) as srv:
        res = srv.start()
    assert res.status == "oom"
    assert "out of memory" in res.message


def test_missing_usage_sets_tokens_estimated(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_NO_USAGE", "1")
    gguf = fake_gguf(tmp_path, "m.gguf")
    with LlamaServer("mock", gguf, 512, 1, tmp_path / "r.log", health_timeout=30) as srv:
        res = srv.start()
        rows = run_reps(res.url, WhitespaceTokenizer(), 1, 16, 8, [1], {"notes": ""}, warmup=0)
    assert rows[0]["status"] == "ok"
    assert rows[0]["tokens_estimated"] is True
    assert "out_tok=8-8" in rows[0]["notes"]


def test_server_errors_give_error_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_ERROR_RATE", "1")
    gguf = fake_gguf(tmp_path, "m.gguf")
    with LlamaServer("mock", gguf, 512, 1, tmp_path / "r.log", health_timeout=30) as srv:
        res = srv.start()
        rows = run_reps(res.url, WhitespaceTokenizer(), 1, 16, 8, [1], {"notes": ""}, warmup=0)
    assert rows[0]["status"] == "error"
    assert "HTTP 500" in rows[0]["notes"]
