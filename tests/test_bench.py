"""GPU-free tests: everything runs against tests/mock_server.py."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from sizer import REPO_ROOT
from sizer.bench import run_reps
from sizer.common import BENCH_COLUMNS, append_row, find_gguf, read_rows
from sizer.prompts import WhitespaceTokenizer, load_tokenizer, make_prompts
from sizer.server import LlamaServer, engine_version, kill_tree, parse_n_ctx_slot

PY = sys.executable
RUN_GRID = str(REPO_ROOT / "scripts" / "run_grid.py")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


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


LOCAL_TOK = REPO_ROOT / "models" / "qwen2.5-1.5b-instruct"


@pytest.mark.skipif(not (LOCAL_TOK / "tokenizer.json").exists(), reason="Qwen tokenizer not downloaded")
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


# ---------- grid: resumable, failures recorded ----------

def make_grid(tmp_path: Path, concurrency=(1, 2), reps=2) -> tuple[Path, Path, Path]:
    models_dir, results = tmp_path / "models", tmp_path / "results"
    d = models_dir / "qwen2.5-1.5b-instruct"
    d.mkdir(parents=True)
    (d / "qwen2.5-1.5b-instruct-q4_k_m.gguf").write_bytes(b"x" * 100)  # Q8_0 deliberately missing
    grid = {"models": [{"id": MODEL, "gguf_repo": "x"}], "quants": ["Q4_K_M", "Q8_0"],
            "concurrency": list(concurrency), "prompt_tokens": 32, "output_tokens": 8, "reps": reps,
            "warmup_requests": 1, "ctx_margin": 64, "min_requests": 4}
    g = tmp_path / "grid.yaml"
    g.write_text(yaml.safe_dump(grid))
    return g, models_dir, results


def grid_cmd(g, models_dir, results):
    return [PY, RUN_GRID, "--tier", "test", "--binary", "mock", "--tokenizer", "whitespace", "--grid", str(g),
            "--models-dir", str(models_dir), "--results-dir", str(results), "--health-timeout", "30"]


def test_grid_runs_records_errors_and_resumes(tmp_path):
    g, models_dir, results = make_grid(tmp_path)
    assert find_gguf(models_dir, MODEL, "Q4_K_M")
    subprocess.run(grid_cmd(g, models_dir, results), check=True, capture_output=True, text=True)
    rows = read_rows(results / "bench.csv")
    ok = [r for r in rows if r["status"] == "ok"]
    err = [r for r in rows if r["status"] == "error"]
    assert len(ok) == 4  # Q4_K_M x c{1,2} x 2 reps
    assert len(err) == 4 and all("GGUF not found" in r["notes"] for r in err)
    assert all((results / "logs" / f"{r['run_id']}.log").exists() for r in ok)

    # re-run: ok pairs skipped, error pairs retried
    subprocess.run(grid_cmd(g, models_dir, results), check=True, capture_output=True, text=True)
    rows2 = read_rows(results / "bench.csv")
    assert len([r for r in rows2 if r["status"] == "ok"]) == 4
    assert len([r for r in rows2 if r["status"] == "error"]) == 8


def test_grid_resumes_after_forced_kill(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN_DELAY_MS", "40")  # slow enough to kill mid-config
    g, models_dir, results = make_grid(tmp_path, concurrency=(1,), reps=3)
    cmd = grid_cmd(g, models_dir, results) + ["--quants", "Q4_K_M"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    csv_path = results / "bench.csv"
    deadline = time.time() + 60
    while time.time() < deadline and len(read_rows(csv_path)) < 1:
        time.sleep(0.2)
    assert len(read_rows(csv_path)) >= 1, "first rep never finished"
    proc.kill()  # parent only: the server child is orphaned, as after a real crash
    proc.wait()
    assert (results / ".server.pid").exists()
    stale_pid = int((results / ".server.pid").read_text())

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    rows = read_rows(csv_path)
    assert sorted(int(r["rep"]) for r in rows if r["status"] == "ok") == [1, 2, 3]
    import psutil
    assert not psutil.pid_exists(stale_pid) or psutil.Process(stale_pid).status() == psutil.STATUS_ZOMBIE
    kill_tree(stale_pid)
