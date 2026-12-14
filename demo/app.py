"""Minimal invoice-extraction endpoint on a local llama-server. No external calls.

    LLM_SERVER_URL=http://127.0.0.1:8080 uvicorn demo.app:app --port 8000
    curl -s -X POST localhost:8000/extract -H "Content-Type: application/json" \
         --data "{\"text\": $(python -c "import json;print(json.dumps(open('demo/samples/invoice_1.txt').read()))")}"

Uses the same prompt, JSON schema and Pydantic model as the extraction check (sizer/extract_eval.py).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from sizer.extract_eval import InvoiceFields, extract_payload, parse_output

SERVER_URL = os.environ.get("LLM_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
TIMEOUT = float(os.environ.get("LLM_TIMEOUT_S", "120"))

app = FastAPI(title="llm-sizer invoice extraction demo")


class ExtractRequest(BaseModel):
    text: str


class ExtractResponse(BaseModel):
    fields: InvoiceFields
    latency_ms: float
    model: str
    quant: str
    mode: str
    completion_tokens: int | None = None


def model_and_quant(served_id: str) -> tuple[str, str]:
    """llama-server reports the GGUF path as the model id: '.../qwen2.5-3b-instruct-q4_k_m.gguf'."""
    name = Path(served_id).name
    m = re.match(r"(.+?)-(q4_k_m|q8_0|fp16|f16)(?:-\d{5}-of-\d{5})?\.gguf$", name, re.IGNORECASE)
    if not m:
        return name, "unknown"
    q = m.group(2).upper()
    return m.group(1), "F16" if q in ("FP16", "F16") else q


async def served_model(client: httpx.AsyncClient) -> str:
    r = await client.get(f"{SERVER_URL}/v1/models")
    r.raise_for_status()
    return r.json()["data"][0]["id"]


@app.get("/health")
async def health():
    async with httpx.AsyncClient(timeout=5) as client:
        try:
            return {"status": "ok", "llm_server": SERVER_URL, "model": await served_model(client)}
        except httpx.HTTPError as e:
            raise HTTPException(503, f"llm server not reachable at {SERVER_URL}: {e.__class__.__name__}")


@app.post("/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    if not req.text.strip():
        raise HTTPException(422, "text is empty")
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            served = await served_model(client)
            mode = "json_schema"
            t0 = time.perf_counter()
            r = await client.post(f"{SERVER_URL}/v1/chat/completions", json=extract_payload(req.text, mode))
            if r.status_code == 400:  # server rejected json_schema: same fallback as the eval
                mode = "json_object"
                r = await client.post(f"{SERVER_URL}/v1/chat/completions", json=extract_payload(req.text, mode))
            latency = (time.perf_counter() - t0) * 1000
        except httpx.HTTPError as e:
            raise HTTPException(503, f"llm server not reachable at {SERVER_URL}: {e.__class__.__name__}")
    if r.status_code != 200:
        raise HTTPException(502, f"llm server returned HTTP {r.status_code}: {r.text[:300]}")
    body = r.json()
    content = body["choices"][0]["message"].get("content") or ""
    obj, valid = parse_output(content)
    if not valid:
        raise HTTPException(502, {"error": "model output failed schema validation", "raw": content[:2000]})
    model, quant = model_and_quant(served)
    return ExtractResponse(fields=InvoiceFields.model_validate(obj), latency_ms=round(latency, 1), model=model,
                           quant=quant, mode=mode, completion_tokens=(body.get("usage") or {}).get("completion_tokens"))
