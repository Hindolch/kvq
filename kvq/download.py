"""Fetch what the experiments read: config.json + tokenizer + Q4_K_M GGUF per model, and WikiText-2 raw test.

    python -m kvq.download            # everything missing
    python -m kvq.download --meta-only

Files land in models/<model-short>/ and data/wikitext-2-raw/wiki.test.raw (both gitignored).
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile

from kvq.common import MODELS, WIKITEXT, WIKITEXT_URL
from kvq.harness.common import DEFAULT_MODELS_DIR, gguf_pattern, model_dir

META_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "generation_config.json"]


def download_model(model: dict, meta_only: bool) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    out = model_dir(DEFAULT_MODELS_DIR, model["id"])
    out.mkdir(parents=True, exist_ok=True)
    for name in META_FILES:
        try:
            hf_hub_download(model["id"], name, local_dir=out)
        except Exception as e:  # vocab/merges exist only for BPE tokenizers; config.json is required
            if name == "config.json":
                raise
            print(f"  (optional {name} not fetched: {e.__class__.__name__})")
    if meta_only:
        return
    if model["gguf"]:
        files = [model["gguf"]]
    else:
        pat = gguf_pattern(model["id"], "Q4_K_M")
        files = sorted(f for f in HfApi().list_repo_files(model["gguf_repo"]) if pat.match(f.split("/")[-1]))
    if not files:
        raise SystemExit(f"no Q4_K_M GGUF for {model['id']} in {model['gguf_repo']}")
    for f in files:
        print(f"  {model['gguf_repo']}/{f}")
        hf_hub_download(model["gguf_repo"], f, local_dir=out)


def download_wikitext() -> None:
    if WIKITEXT.exists():
        return
    WIKITEXT.parent.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(WIKITEXT_URL).read()))
    name = next(n for n in z.namelist() if n.endswith("wiki.test.raw"))
    WIKITEXT.write_bytes(z.read(name))
    print(f"  {WIKITEXT} ({WIKITEXT.stat().st_size:,} bytes)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-only", action="store_true", help="config.json + tokenizer only, no GGUFs or data")
    a = ap.parse_args(argv)
    for m in MODELS:
        print(f"{m['id']}:")
        download_model(m, a.meta_only)
    if not a.meta_only:
        download_wikitext()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
