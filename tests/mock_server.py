"""Fake OpenAI-compatible streaming server that mimics llama-server's CLI, log lines and API.

    python tests/mock_server.py -m <file.gguf> -c 2816 --parallel 4 --port 8080
    python tests/mock_server.py --version

Behaviour (defaults can be set by env vars so the launcher passes nothing special):
  - a model filename containing "oom" prints a CUDA OOM line and exits 1 (simulated out of memory)
  - /health returns 503 for MOCK_LOAD_DELAY s, then 200
  - streams exactly max_tokens tokens, MOCK_TOKEN_DELAY_MS apart, after MOCK_TTFT_MS
  - at most --parallel requests are decoded at once (slots); others queue
  - usage in the final chunk when stream_options.include_usage, unless MOCK_NO_USAGE=1
  - MOCK_ERROR_RATE (0..1) of requests fail with HTTP 500; a body field "mock_fail": true always fails
  - response_format json_schema / json_object -> a JSON object with every schema property
    (MOCK_REJECT_JSON_SCHEMA=1 answers json_schema with HTTP 400, to exercise the json_object fallback)
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

VERSION_TEXT = "version: 0.0.0-mock (build 0, commit mock)\nbuilt with mock for any"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("-m", "--model", default="mock.gguf")
    ap.add_argument("-c", "--ctx-size", type=int, default=4096)
    ap.add_argument("-np", "--parallel", type=int, default=1)
    ap.add_argument("-ngl", "--n-gpu-layers", default="99")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--version", action="store_true")
    ap.add_argument("--token-delay-ms", type=float, default=float(os.environ.get("MOCK_TOKEN_DELAY_MS", "5")))
    ap.add_argument("--ttft-ms", type=float, default=float(os.environ.get("MOCK_TTFT_MS", "20")))
    ap.add_argument("--load-delay", type=float, default=float(os.environ.get("MOCK_LOAD_DELAY", "0.5")))
    ap.add_argument("--error-rate", type=float, default=float(os.environ.get("MOCK_ERROR_RATE", "0")))
    ap.add_argument("--no-usage", action="store_true", default=os.environ.get("MOCK_NO_USAGE") == "1")
    args, _unknown = ap.parse_known_args(argv)  # accept and ignore other llama-server flags
    return args


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def schema_skeleton(schema: dict | None) -> dict:
    if not schema:
        return {"result": "mock"}
    props = schema.get("properties", {})
    out = {}
    for k, v in props.items():
        t = v.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), "string")
        out[k] = 0.0 if t in ("number", "integer") else ""
    return out


def build_app(args):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI()
    started = time.monotonic()
    slots = asyncio.Semaphore(max(1, args.parallel))
    model_name = Path(args.model).name

    @app.get("/health")
    async def health():
        if time.monotonic() - started < args.load_delay:
            return JSONResponse({"error": {"code": 503, "message": "Loading model"}}, status_code=503)
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if body.get("mock_fail") or random.random() < args.error_rate:
            return JSONResponse({"error": {"code": 500, "message": "mock failure"}}, status_code=500)
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        max_tokens = int(body.get("max_tokens") or 16)
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema" and os.environ.get("MOCK_REJECT_JSON_SCHEMA") == "1":
            return JSONResponse({"error": {"code": 400, "message": "json_schema not supported"}}, status_code=400)
        if rf.get("type") in ("json_schema", "json_object"):
            schema = (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None
            text = json.dumps(schema_skeleton(schema))
            pieces = [text[i:i + 4] for i in range(0, len(text), 4)]
        else:
            pieces = [f" tok{i}" for i in range(max_tokens)]
        completion_tokens = len(pieces)
        include_usage = (body.get("stream_options") or {}).get("include_usage") and not args.no_usage
        created = int(time.time())
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "total_tokens": prompt_tokens + completion_tokens}

        def chunk(delta, finish=None):
            return {"id": "mock", "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        if not body.get("stream"):
            async with slots:
                await asyncio.sleep((args.ttft_ms + args.token_delay_ms * completion_tokens) / 1000)
            return {"id": "mock", "object": "chat.completion", "created": created, "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(pieces)},
                                 "finish_reason": "length"}], "usage": usage}

        async def gen():
            async with slots:
                await asyncio.sleep(args.ttft_ms / 1000)
                yield f"data: {json.dumps(chunk({'role': 'assistant', 'content': None}))}\n\n"
                for i, p in enumerate(pieces):
                    if i:
                        await asyncio.sleep(args.token_delay_ms / 1000)
                    yield f"data: {json.dumps(chunk({'content': p}))}\n\n"
                yield f"data: {json.dumps(chunk({}, 'length'))}\n\n"
                if include_usage:
                    u = {"id": "mock", "object": "chat.completion.chunk", "created": created,
                         "model": model_name, "choices": [], "usage": usage}
                    yield f"data: {json.dumps(u)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.version:
        log(VERSION_TEXT)
        return 0
    log(VERSION_TEXT.splitlines()[0])
    log(f"llama_model_loader: loaded meta data from {args.model}")
    if "oom" in Path(args.model).name.lower():
        log("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9999.00 MiB on device 0: "
            "cudaMalloc failed: out of memory")
        log("llama_model_load: error loading model: unable to allocate CUDA0 buffer")
        return 1
    # like llama-server b13171: per-slot context is padded up to a multiple of 256
    per_slot = args.ctx_size // max(1, args.parallel)
    n_ctx_slot = -(-per_slot // 256) * 256
    log(f"srv    load_model: initializing, n_slots = {args.parallel}, n_ctx_slot = {n_ctx_slot}, "
        "kv_unified = 'false'")
    log(f"srv  server_on_li: listening on http://{args.host}:{args.port}")

    import uvicorn

    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
