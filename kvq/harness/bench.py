"""Async streaming load generator for /v1/chat/completions, with GPU memory sampling.

One call of `run_reps` produces one CSV row per rep; see BENCH_COLUMNS in kvq/harness/common.py.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from kvq.harness.common import utc_now
from kvq.harness.gpu import Gpu, PeakSampler
from kvq.harness.prompts import make_prompts


@dataclass
class RequestResult:
    ok: bool
    t_send: float
    t_first: float | None = None
    t_end: float | None = None
    output_tokens: int = 0
    prompt_tokens: int | None = None
    tokens_estimated: bool = False
    error: str = ""


def chat_payload(content: str, max_tokens: int, **extra) -> dict:
    return {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # llama-server extension: always generate max_tokens
        **extra,
    }


async def one_request(client: httpx.AsyncClient, url: str, payload: dict) -> RequestResult:
    res = RequestResult(ok=False, t_send=time.perf_counter())
    chunks = 0
    usage = None
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:200]
                res.error = f"HTTP {r.status_code}: {body}"
                res.t_end = time.perf_counter()
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if res.t_first is None:
                            res.t_first = time.perf_counter()
                        chunks += 1
        res.t_end = time.perf_counter()
    except Exception as e:  # network errors, malformed stream
        res.t_end = time.perf_counter()
        res.error = f"{e.__class__.__name__}: {e}"[:200]
        return res
    if usage and usage.get("completion_tokens") is not None:
        res.output_tokens = int(usage["completion_tokens"])
        res.prompt_tokens = usage.get("prompt_tokens")
    else:
        res.output_tokens = chunks
        res.tokens_estimated = True
    res.ok = res.t_first is not None and res.output_tokens > 0
    if not res.ok and not res.error:
        res.error = "no content tokens streamed"
    return res


async def run_load(url: str, prompts: list[str], concurrency: int, output_tokens: int,
                   timeout: float = 900) -> tuple[list[RequestResult], float]:
    """Send every prompt through a semaphore of size `concurrency`. Returns results and wall time."""
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 2, max_keepalive_connections=concurrency + 2)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10), limits=limits) as client:

        async def guarded(p: str) -> RequestResult:
            async with sem:
                return await one_request(client, url, chat_payload(p, output_tokens))

        t0 = time.perf_counter()
        results = await asyncio.gather(*(guarded(p) for p in prompts))
        wall = time.perf_counter() - t0
    return list(results), wall


def summarize(results: list[RequestResult], wall: float) -> dict:
    ok = [r for r in results if r.ok]
    out: dict = {"n_ok": len(ok), "n_total": len(results)}
    if not ok:
        return out
    ttft = [(r.t_first - r.t_send) * 1000 for r in ok]
    tpot = [(r.t_end - r.t_first) * 1000 / (r.output_tokens - 1) for r in ok if r.output_tokens > 1]
    req_tps = [r.output_tokens / (r.t_end - r.t_first) for r in ok if r.t_end > r.t_first]
    window = max(r.t_end for r in results) - min(r.t_send for r in results)
    out.update(
        ttft_p50_ms=statistics.median(ttft),
        tpot_p50_ms=statistics.median(tpot) if tpot else None,
        req_tok_s_p50=statistics.median(req_tps) if req_tps else None,
        agg_tok_s=sum(r.output_tokens for r in ok) / window if window > 0 else None,
        tokens_estimated=any(r.tokens_estimated for r in ok),
        out_tok_min=min(r.output_tokens for r in ok),
        out_tok_max=max(r.output_tokens for r in ok),
        prompt_tok_server=sorted({r.prompt_tokens for r in ok if r.prompt_tokens is not None}),
    )
    return out


def _fmt(v, nd=2):
    return "" if v is None else round(float(v), nd)


def run_reps(url: str, tokenizer, concurrency: int, prompt_tokens: int, output_tokens: int,
             reps: list[int], base_row: dict, gpu: Gpu | None = None, warmup: int = 2,
             min_requests: int = 8, on_row: Callable[[dict], None] | None = None) -> list[dict]:
    """Warm up once, then run each rep back to back. Each finished rep row is passed to on_row
    immediately so an interrupted run keeps the reps it completed."""
    n_req = max(2 * concurrency, min_requests)
    if warmup:
        asyncio.run(run_load(url, make_prompts(tokenizer, warmup, prompt_tokens), min(warmup, concurrency),
                             output_tokens))
    rows = []
    for rep in reps:
        prompts = make_prompts(tokenizer, n_req, prompt_tokens)
        sampler = PeakSampler(gpu) if gpu and gpu.available else None
        if sampler:
            with sampler:
                results, wall = asyncio.run(run_load(url, prompts, concurrency, output_tokens))
        else:
            results, wall = asyncio.run(run_load(url, prompts, concurrency, output_tokens))
        s = summarize(results, wall)
        notes = [f"requests={s['n_ok']}/{s['n_total']}"]
        if s["n_ok"]:
            notes.append(f"out_tok={s['out_tok_min']}-{s['out_tok_max']}")
            if s["prompt_tok_server"]:
                notes.append("prompt_tok_server=" + "/".join(map(str, s["prompt_tok_server"])))
            if s["out_tok_min"] != output_tokens or s["out_tok_max"] != output_tokens:
                notes.append("WARN output length != max_tokens (ignore_eos not honoured?)")
        errors = [r.error for r in results if not r.ok]
        if errors:
            notes.append(f"first_error={errors[0]}")
        status = "ok" if s["n_ok"] == s["n_total"] else "error"
        row = dict(base_row)
        row.update(
            timestamp=utc_now(), concurrency=concurrency, prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, rep=rep,
            ttft_p50_ms=_fmt(s.get("ttft_p50_ms")), tpot_p50_ms=_fmt(s.get("tpot_p50_ms"), 3),
            req_tok_s_p50=_fmt(s.get("req_tok_s_p50")), agg_tok_s=_fmt(s.get("agg_tok_s")),
            peak_vram_mb=_fmt(sampler.peak_mb if sampler else None, 0),
            status=status, tokens_estimated=s.get("tokens_estimated", ""),
            notes="; ".join(filter(None, [base_row.get("notes", "")] + notes)),
        )
        rows.append(row)
        if on_row:
            on_row(row)
    return rows
