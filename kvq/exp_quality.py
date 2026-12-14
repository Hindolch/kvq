"""Experiment 2 (Phi-3.5 only): what KV-cache quantization costs in quality.

    python -m kvq.exp_quality                       # both parts, resumable
    python -m kvq.exp_quality --part ppl
    python -m kvq.exp_quality --part needle

ppl:    llama-perplexity on WikiText-2 raw test, -c 2048, --chunks 40, -fa on, per KV type
        -> kvq/results/perplexity.csv
needle: 3 needles x depths 10/50/90 %, at ctx 2048 and at the largest grid ctx that KV type fitted in
        kvq/results/maxctx.csv; score = exact match of the code extracted from the reply
        -> kvq/results/needle.csv
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time

import httpx

from kvq.common import (DEFAULT_BIN_DIR, FLASH_ATTN, KV_CONFIGS, MAIN, RESULTS, WIKITEXT, WIKITEXT_URL, gguf_path)
from kvq.exp_maxctx import PID_FILE, server
from kvq.harness.common import DEFAULT_MODELS_DIR, append_row, model_dir, read_rows, utc_now
from kvq.harness.gpu import Gpu
from kvq.harness.server import binary_cmd, engine_version, kill_stale

KV_COLS = ["cache_type_k", "cache_type_v", "flash_attn"]
PPL_CTX, PPL_CHUNKS = 2048, 40
PPL_COLUMNS = ["timestamp", "gpu_name", "engine_version", "model", *KV_COLS, "ctx", "chunks", "ppl", "ppl_err",
               "seconds", "status", "message", "log"]
NEEDLE_COLUMNS = ["timestamp", "gpu_name", "engine_version", "model", *KV_COLS, "ctx", "ctx_kind", "needle_id",
                  "depth_pct", "prompt_tokens", "expected", "extracted", "correct", "latency_s", "status", "reply"]

NEEDLES = [
    ("The secret passphrase for the blue vault is MARIGOLD-7421.",
     "What is the secret passphrase for the blue vault?", "MARIGOLD-7421"),
    ("The access code for the north warehouse is TUNDRA-3958.",
     "What is the access code for the north warehouse?", "TUNDRA-3958"),
    ("The serial number engraved on the old lighthouse bell is CINNABAR-6602.",
     "What is the serial number engraved on the old lighthouse bell?", "CINNABAR-6602"),
]
DEPTHS = [10, 50, 90]
ANSWER_TOKENS = 24
CODE_RE = re.compile(r"[A-Z]+-\d{4}")
PPL_RE = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def need_wikitext() -> None:
    if not WIKITEXT.exists():
        raise SystemExit(f"{WIKITEXT} missing; fetch wiki.test.raw from {WIKITEXT_URL}")


# ---------------------------------------------------------------- perplexity

def run_ppl(bin_dir, gpu: Gpu, engine: str) -> None:
    need_wikitext()
    out = RESULTS / "perplexity.csv"
    done = {(r["cache_type_k"], r["cache_type_v"]) for r in read_rows(out) if r["status"] == "ok"}
    exe = str(bin_dir / "llama-perplexity.exe") if (bin_dir / "llama-perplexity.exe").exists() \
        else str(bin_dir / "llama-perplexity")
    for k, v in KV_CONFIGS:
        if (k, v) in done:
            continue
        log = RESULTS / "logs" / f"ppl_{MAIN['label']}_{k}_{v}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = binary_cmd(exe) + ["-m", str(gguf_path(MAIN)), "-f", str(WIKITEXT), "-c", str(PPL_CTX),
                                 "--chunks", str(PPL_CHUNKS), "-ngl", "99", "-fa", FLASH_ATTN, "-fit", "off",
                                 "-ctk", k, "-ctv", v]
        t0 = time.monotonic()
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            f.write("# cmd: " + " ".join(cmd) + "\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        secs = time.monotonic() - t0
        text = log.read_text(encoding="utf-8", errors="replace")
        m = PPL_RE.search(text)
        row = {"timestamp": utc_now(), "gpu_name": gpu.name(), "engine_version": engine, "model": MAIN["id"],
               "cache_type_k": k, "cache_type_v": v, "flash_attn": FLASH_ATTN, "ctx": PPL_CTX,
               "chunks": PPL_CHUNKS, "seconds": f"{secs:.0f}", "log": str(log.relative_to(RESULTS))}
        if m and rc == 0:
            row.update(ppl=m.group(1), ppl_err=m.group(2), status="ok")
        else:
            last = [ln for ln in text.splitlines() if ln.strip()][-1:] or [""]
            row.update(status="error", message=f"exit {rc}: {last[0][:200]}")
        append_row(out, row, PPL_COLUMNS)
        print(f"ppl K={k:5s} V={v:5s}: {row.get('ppl')} +/- {row.get('ppl_err')} ({secs:.0f} s) {row.get('message', '')}")


# ---------------------------------------------------------------- needle in a haystack

class Haystack:
    """WikiText-2 test text from its second half (perplexity reads the first 40 x 2048 tokens)."""

    def __init__(self, tokenizer_dir):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        text = WIKITEXT.read_text(encoding="utf-8")
        self.ids = self.tok(text[len(text) // 2:], add_special_tokens=False)["input_ids"]

    def count(self, content: str) -> int:
        s = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
        return len(self.tok(s, add_special_tokens=False)["input_ids"])

    @staticmethod
    def prompt(hay: str, question: str) -> str:
        return ("Below is a long document. Read it, then answer the question after it.\n\n<document>\n"
                f"{hay}\n</document>\n\nQuestion: {question} Reply with the code only.")

    def build(self, ctx: int, needle: str, question: str, depth_pct: int) -> tuple[str, int]:
        """Prompt whose templated length is just under ctx - ANSWER_TOKENS, needle at depth_pct of the haystack."""
        target = ctx - ANSWER_TOKENS - 8
        n = target - 120
        best = None
        for _ in range(12):
            hay = self.tok.decode(self.ids[:n])
            pos = int(len(hay) * depth_pct / 100)
            cut = hay.find(". ", pos)
            cut = pos if cut < 0 else cut + 2
            content = self.prompt(hay[:cut] + needle + " " + hay[cut:], question)
            got = self.count(content)
            if got <= target:
                best = (content, got)
                if target - got <= 16:
                    break
            n += target - got - 4
        if best is None:
            raise RuntimeError(f"could not fit a haystack under {target} tokens")
        return best


def ask(url: str, content: str) -> tuple[str, int, float]:
    t0 = time.monotonic()
    r = httpx.post(f"{url}/v1/chat/completions", timeout=1800, json={
        "messages": [{"role": "user", "content": content}], "max_tokens": ANSWER_TOKENS, "temperature": 0})
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"] or "", j.get("usage", {}).get("prompt_tokens", ""), \
        time.monotonic() - t0


def needle_ctxs(k: str, v: str) -> list[tuple[int, str]]:
    ok = [int(r["ctx"]) for r in read_rows(RESULTS / "maxctx.csv")
          if r["model"] == MAIN["id"] and r["cache_type_k"] == k and r["cache_type_v"] == v
          and r["status"] == "ok" and r["smoke_ok"] == "1"]
    if not ok:
        return []
    out = [(2048, "2k")] if 2048 in ok else []
    if max(ok) != 2048:
        out.append((max(ok), "max_fit"))
    return out


def run_needle(binary: str, gpu: Gpu, engine: str) -> None:
    need_wikitext()
    out = RESULTS / "needle.csv"
    if not read_rows(RESULTS / "maxctx.csv"):
        raise SystemExit("run `python -m kvq.exp_maxctx --part fit` first: the needle ctx comes from it")
    done = {(r["cache_type_k"], r["cache_type_v"], r["ctx"], r["needle_id"], r["depth_pct"])
            for r in read_rows(out) if r["status"] == "ok"}
    hs = Haystack(model_dir(DEFAULT_MODELS_DIR, MAIN["id"]))
    for k, v in KV_CONFIGS:
        for ctx, kind in needle_ctxs(k, v):
            todo = [(i, d) for i in range(len(NEEDLES)) for d in DEPTHS
                    if (k, v, str(ctx), str(i), str(d)) not in done]
            if not todo:
                continue
            log = RESULTS / "logs" / f"needle_{MAIN['label']}_{k}_{v}_{ctx}.log"
            kill_stale(PID_FILE)
            srv = server(binary, MAIN, k, v, ctx, log, gpu)
            res = srv.start()
            try:
                base = {"gpu_name": gpu.name(), "engine_version": engine, "model": MAIN["id"], "cache_type_k": k,
                        "cache_type_v": v, "flash_attn": FLASH_ATTN, "ctx": ctx, "ctx_kind": kind}
                for i, d in todo:
                    needle, question, expected = NEEDLES[i]
                    row = {**base, "needle_id": i, "depth_pct": d, "expected": expected}
                    if res.status != "ok":
                        append_row(out, {**row, "timestamp": utc_now(), "status": res.status,
                                         "reply": res.message}, NEEDLE_COLUMNS)
                        continue
                    content, n_tok = hs.build(ctx, needle, question, d)
                    try:
                        reply, p_tok, secs = ask(res.url, content)
                    except httpx.HTTPError as e:
                        append_row(out, {**row, "timestamp": utc_now(), "prompt_tokens": n_tok, "status": "error",
                                         "reply": f"{e.__class__.__name__}: {e}"[:300]}, NEEDLE_COLUMNS)
                        continue
                    found = CODE_RE.search(reply)
                    extracted = found.group(0) if found else ""
                    row.update(timestamp=utc_now(), prompt_tokens=p_tok or n_tok, extracted=extracted,
                               correct=int(extracted == expected), latency_s=f"{secs:.1f}", status="ok",
                               reply=reply.strip().replace("\n", " ")[:200])
                    append_row(out, row, NEEDLE_COLUMNS)
                    print(f"needle K={k:5s} V={v:5s} ctx={ctx:6d} n{i} @{d:2d}%: {extracted or '-':14s} "
                          f"{'OK ' if row['correct'] else 'MISS'} ({p_tok} tok, {secs:.0f} s)")
            finally:
                srv.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR))
    ap.add_argument("--part", choices=["ppl", "needle", "all"], default="all")
    a = ap.parse_args(argv)
    from pathlib import Path

    bin_dir = Path(a.bin_dir)
    server_exe = bin_dir / "llama-server.exe" if (bin_dir / "llama-server.exe").exists() else bin_dir / "llama-server"
    gpu = Gpu()
    engine = engine_version(server_exe)
    if a.part in ("ppl", "all"):
        run_ppl(bin_dir, gpu, engine)
    if a.part in ("needle", "all"):
        run_needle(str(server_exe), gpu, engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
