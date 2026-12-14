"""Chat prompts of an exact token length (counted after the chat template), unique per request.

The unique prefix stops llama-server's prompt cache from reusing a previous request's prefix.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

FILLER = (
    "The regional warehouse received three pallets of industrial fasteners on Monday, and the "
    "receiving clerk logged each carton against the purchase order before moving it to aisle seven. "
    "Quality control sampled twelve units, measured thread pitch and tensile strength, and recorded "
    "the results in the inspection sheet. Accounts payable then matched the supplier invoice, the "
    "delivery challan and the purchase order, flagged a small price variance on hex bolts, and "
    "emailed the vendor for a revised credit note. Meanwhile the planning team updated the weekly "
    "forecast, raised reorder points for fast-moving items, and scheduled a cycle count for Friday. "
)


class WhitespaceTokenizer:
    """Counts whitespace-separated words of the user message only. Pairs with tests/mock_server.py."""

    name = "whitespace"

    def count_chat(self, content: str) -> int:
        return len(content.split())

    def build(self, n_tokens: int, uid: str) -> str:
        words = f"Request {uid}.".split()
        filler = FILLER.split()
        i = 0
        while len(words) < n_tokens:
            words.append(filler[i % len(filler)])
            i += 1
        return " ".join(words[:n_tokens])


class HFTokenizer:
    """Hugging Face tokenizer; counts the whole templated prompt, as the server will."""

    def __init__(self, name_or_path: str):
        from transformers import AutoTokenizer

        self.name = str(name_or_path)
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self._overhead = self.count_chat("")

    def _encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count_chat(self, content: str) -> int:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        return len(self._encode(text))

    def build(self, n_tokens: int, uid: str) -> str:
        need = n_tokens - self._overhead
        if need < 8:
            raise ValueError(f"n_tokens={n_tokens} is below the chat-template overhead ({self._overhead})")
        base = f"Request {uid}. "
        reps = need // 50 + 2
        ids = self._encode(base + FILLER * reps)
        m = need
        for _ in range(25):
            text = self.tok.decode(ids[:m])
            got = self.count_chat(text)
            if got == n_tokens:
                return text
            m += n_tokens - got
            if m <= 0 or m > len(ids):
                break
        raise RuntimeError(f"could not build a prompt of exactly {n_tokens} tokens")


def load_tokenizer(spec: str | Path):
    """'whitespace' for the mock server, else a local dir or HF repo id."""
    if str(spec) == "whitespace":
        return WhitespaceTokenizer()
    return HFTokenizer(str(spec))


def make_prompts(tokenizer, n_prompts: int, n_tokens: int, seed: int | None = None) -> list[str]:
    rng = random.Random(seed)
    return [tokenizer.build(n_tokens, f"{rng.getrandbits(48):012x}-{i}") for i in range(n_prompts)]
