"""Invoice field extraction against an OpenAI-compatible server, plus normalisation and scoring.

Structured output: response_format json_schema (built from the Pydantic model). If the server rejects it,
fall back to json_object + validation, and record which mode was used.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import date, datetime

import httpx
from pydantic import BaseModel, ValidationError

from sizer.invoices import SCORED_FIELDS

AMOUNT_FIELDS = {"subtotal", "tax_amount", "total_amount"}
NAME_FIELDS = {"vendor_name", "buyer_name"}

SYSTEM_PROMPT = (
    "You extract fields from Indian B2B GST invoices. Reply with one JSON object only, with these keys: "
    "invoice_number, invoice_date (YYYY-MM-DD), vendor_name (the seller), vendor_gstin (the seller's GSTIN), "
    "buyer_name, subtotal (taxable value before tax), tax_amount (total GST), total_amount (grand total). "
    "Amounts are plain numbers without currency symbols or commas."
)


class InvoiceFields(BaseModel):
    invoice_number: str
    invoice_date: str
    vendor_name: str
    vendor_gstin: str
    buyer_name: str
    subtotal: float
    tax_amount: float
    total_amount: float


def response_format(mode: str) -> dict:
    if mode == "json_schema":
        return {"type": "json_schema",
                "json_schema": {"name": "invoice", "strict": True, "schema": InvoiceFields.model_json_schema()}}
    return {"type": "json_object"}


def extract_payload(text: str, mode: str, max_tokens: int = 400) -> dict:
    return {"model": "default", "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            "response_format": response_format(mode)}


# ---------- normalisation ----------

_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                            "nov", "dec"])}


def norm_date(v) -> str | None:
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2})[\s-]+([A-Za-z]{3})[A-Za-z]*[\s,-]+(\d{4})", s)
    if m and m.group(2).lower() in _MONTHS:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1))).isoformat()
        except ValueError:
            return None
    return None


def norm_amount(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = re.sub(r"(?i)rs\.?|inr|₹|\s|,", "", str(v))
    try:
        return float(s)
    except ValueError:
        return None


def norm_text(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().casefold()


def field_correct(field: str, pred, truth) -> bool:
    if pred is None:
        return False
    if field in AMOUNT_FIELDS:
        p = norm_amount(pred)
        return p is not None and abs(p - float(truth)) <= 0.01 + 1e-9
    if field == "invoice_date":
        return norm_date(pred) == truth
    if field == "vendor_gstin":
        return re.sub(r"\s", "", str(pred)).upper() == truth
    return norm_text(pred) == norm_text(truth)


def score(pred: dict | None, truth: dict) -> dict[str, bool]:
    pred = pred or {}
    return {f: field_correct(f, pred.get(f), truth[f]) for f in SCORED_FIELDS}


def parse_output(content: str) -> tuple[dict | None, bool]:
    """Returns (parsed dict or None, json_valid). json_valid = parses AND validates against InvoiceFields."""
    s = content.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(obj, dict):
        return None, False
    try:
        InvoiceFields.model_validate(obj)
        return obj, True
    except ValidationError:
        return obj, False


# ---------- requests ----------

async def extract_one(client: httpx.AsyncClient, url: str, text: str, mode: str) -> dict:
    t0 = time.perf_counter()
    r = await client.post(f"{url}/v1/chat/completions", json=extract_payload(text, mode))
    latency = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        return {"http_status": r.status_code, "error": r.text[:300], "latency_ms": latency}
    body = r.json()
    content = body["choices"][0]["message"].get("content") or ""
    return {"http_status": 200, "content": content, "latency_ms": latency, "usage": body.get("usage") or {}}


async def detect_mode(client: httpx.AsyncClient, url: str) -> str:
    """json_schema if the server accepts it, else json_object. Probes with a dummy text, so no scored
    invoice gets a warm prompt cache."""
    r = await client.post(f"{url}/v1/chat/completions",
                          json=extract_payload("Invoice No: PROBE-1", "json_schema", max_tokens=8))
    return "json_schema" if r.status_code == 200 else "json_object"


async def run_extraction(url: str, invoices, concurrency: int = 4, timeout: float = 600) -> tuple[str, list[dict]]:
    """Returns (mode, results in invoice order). Each result has content/latency or an error."""
    limits = httpx.Limits(max_connections=concurrency + 2)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10), limits=limits) as client:
        mode = await detect_mode(client, url)
        sem = asyncio.Semaphore(concurrency)

        async def guarded(inv):
            async with sem:
                try:
                    return await extract_one(client, url, inv.text, mode)
                except Exception as e:
                    return {"http_status": None, "error": f"{e.__class__.__name__}: {e}"[:300], "latency_ms": None}

        results = await asyncio.gather(*(guarded(inv) for inv in invoices))
    return mode, list(results)


def extract_sync(url: str, text: str, mode: str = "json_schema", timeout: float = 120) -> dict:
    """One blocking extraction (used by the demo)."""

    async def go():
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await extract_one(client, url, text, mode)

    return asyncio.run(go())
