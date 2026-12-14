"""Fetch GGUF files plus config.json and tokenizer files for the grid's models.

    python scripts/download_models.py                       # every model x quant in grid.yaml
    python scripts/download_models.py --model Qwen/Qwen2.5-1.5B-Instruct --quants Q4_K_M
    python scripts/download_models.py --dry-run             # tiny placeholder GGUFs for the mock server

Files land in <models-dir>/<model-short>/. Weight bytes are later read from the GGUF file sizes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sizer.common import DEFAULT_GRID, DEFAULT_MODELS_DIR, QUANT_FILE_TAG, gguf_pattern, load_grid, model_dir, model_short  # noqa: E402

META_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]


def download(model: dict, quants: list[str], models_dir: Path, skip_meta: bool = False) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    out = model_dir(models_dir, model["id"])
    out.mkdir(parents=True, exist_ok=True)
    if not skip_meta:
        for name in META_FILES:
            try:
                hf_hub_download(model["id"], name, local_dir=out)
            except Exception as e:  # generation_config etc. are optional; config.json is not
                if name == "config.json":
                    raise
                print(f"  (optional {name} not fetched: {e.__class__.__name__})")
    files = HfApi().list_repo_files(model["gguf_repo"])
    for q in quants:
        pat = gguf_pattern(model["id"], q)
        matches = sorted(f for f in files if pat.match(Path(f).name))
        if not matches:
            raise SystemExit(f"no GGUF for {model['id']} {q} in {model['gguf_repo']}")
        for f in matches:
            print(f"  {model['gguf_repo']}/{f}")
            hf_hub_download(model["gguf_repo"], f, local_dir=out)


def dry_run(model: dict, quants: list[str], models_dir: Path) -> None:
    out = model_dir(models_dir, model["id"])
    out.mkdir(parents=True, exist_ok=True)
    for q in quants:
        p = out / f"{model_short(model['id'])}-{QUANT_FILE_TAG[q]}.gguf"
        p.write_bytes(b"MOCK-GGUF placeholder for DRY_RUN; not a model\n")
        print(f"  placeholder {p}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--model", action="append", help="model id (repeatable); default: all in grid")
    ap.add_argument("--quants", nargs="+", help="default: all in grid")
    ap.add_argument("--meta-only", action="store_true", help="config.json + tokenizer only, no GGUFs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    grid = load_grid(a.grid)
    models = [m for m in grid["models"] if not a.model or m["id"] in a.model]
    if a.model and len(models) != len(a.model):
        raise SystemExit(f"unknown model in {a.model}")
    quants = a.quants or grid["quants"]
    for m in models:
        print(f"{m['id']}:")
        if a.dry_run:
            dry_run(m, quants, Path(a.models_dir))
        else:
            download(m, [] if a.meta_only else quants, Path(a.models_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
