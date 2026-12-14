"""demo/app.py against the mock server."""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from sizer import REPO_ROOT
from sizer.server import LlamaServer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_LOAD_DELAY", "0.2")
    gguf = tmp_path / "qwen2.5-3b-instruct-q4_k_m.gguf"
    gguf.write_bytes(b"x")
    with LlamaServer("mock", gguf, 2048, 1, tmp_path / "s.log", health_timeout=30) as srv:
        res = srv.start()
        assert res.status == "ok"
        monkeypatch.setenv("LLM_SERVER_URL", res.url)
        import demo.app
        importlib.reload(demo.app)
        yield TestClient(demo.app.app)


def test_extract_sample(client):
    text = (REPO_ROOT / "demo" / "samples" / "invoice_1.txt").read_text(encoding="utf-8")
    r = client.post("/extract", json={"text": text})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["fields"]) == {"invoice_number", "invoice_date", "vendor_name", "vendor_gstin", "buyer_name",
                                   "subtotal", "tax_amount", "total_amount"}
    assert body["model"] == "qwen2.5-3b-instruct" and body["quant"] == "Q4_K_M"
    assert body["mode"] == "json_schema" and body["latency_ms"] > 0
    assert client.get("/health").json()["status"] == "ok"


def test_empty_text_rejected(client):
    assert client.post("/extract", json={"text": "  "}).status_code == 422


def test_server_down(monkeypatch):
    monkeypatch.setenv("LLM_SERVER_URL", "http://127.0.0.1:9")
    import demo.app
    importlib.reload(demo.app)
    r = TestClient(demo.app.app).post("/extract", json={"text": "Invoice No: 1"})
    assert r.status_code == 503
