"""Figures, tables and the generated parts of README.md, all from kvq/predictions.csv and kvq/results/*.csv.

    python -m kvq.report
"""

from __future__ import annotations

import argparse
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from kvq import REPO_ROOT  # noqa: E402
from kvq.common import (CTX_GRID, FIGURES, KV_CONFIGS, KVQ_DIR, MAIN, MODELS, PREDICTIONS, RESULTS,  # noqa: E402
                        gpu_budget_mib, kv_label, predicted_vram_mib)
from kvq.harness.common import read_rows  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# categorical slots 1, 2, 3 and 8 of the reference palette (validated all-pairs; the K q8_0 / V q4_0 vs q8_0
# pair sits in the 6-8 CVD band, so every series also has its own marker and a direct label)
KV_COLOR = {("f16", "f16"): "#257de0", ("q8_0", "q8_0"): "#f47230", ("q4_0", "q4_0"): "#00b894",
            ("q8_0", "q4_0"): "#ec4647"}
KV_MARKER = {("f16", "f16"): "o", ("q8_0", "q8_0"): "s", ("q4_0", "q4_0"): "D", ("q8_0", "q4_0"): "^"}
LABEL = {m["id"]: m["label"] for m in MODELS}


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def kvkey(r: dict) -> tuple[str, str]:
    return r["cache_type_k"], r["cache_type_v"]


def fmt_ctx(c: int | None) -> str:
    return "none" if not c else (f"{c // 1024}k" if c % 1024 == 0 else f"{c:,}")


# ---------------------------------------------------------------- data

def load():
    preds = {(r["model"], *kvkey(r)): r for r in read_rows(PREDICTIONS)}
    fit = read_rows(RESULTS / "maxctx.csv")
    return preds, fit, read_rows(RESULTS / "perplexity.csv"), read_rows(RESULTS / "needle.csv"), \
        read_rows(RESULTS / "decode.csv")


def fits(r: dict) -> bool:
    return r["status"] == "ok" and r["smoke_ok"] == "1"


def measured_max(fit: list[dict], model: str, kv: tuple) -> dict:
    rows = [r for r in fit if r["model"] == model and kvkey(r) == kv]
    ok = [int(r["ctx"]) for r in rows if fits(r)]
    bad = [int(r["ctx"]) for r in rows if r["status"] in ("oom", "error") or (r["status"] == "ok" and not fits(r))]
    top = max(ok) if ok else None
    first_fail = min([c for c in bad if top is None or c > top], default=None)
    return {"max_ok": top, "first_fail": first_fail, "n": len(rows),
            "started": any(r["status"] != "skipped" for r in rows),
            "skipped": rows and all(r["status"] in ("skipped", "error") for r in rows)}


def kv_present(fit: list[dict], model: str) -> list[tuple]:
    return [kv for kv in KV_CONFIGS if not measured_max(fit, model, kv)["skipped"]]


# ---------------------------------------------------------------- figures

def fig1(preds, fit, out: Path) -> None:
    budget = gpu_budget_mib()
    fig, ax = plt.subplots(figsize=(9, 6.2))
    xs = list(range(1024, CTX_GRID[-1] + 1, 256))
    ymax = budget * 1.45
    ymin = 1800
    for m in MODELS:
        ls = "-" if m is MAIN else "--"
        for kv_i, kv in enumerate(KV_CONFIGS):
            p = preds.get((m["id"], *kv))
            if not p:
                continue
            c = KV_COLOR[kv]
            oom_y = budget + 70 + kv_i * 75 + (0 if m is MAIN else 300)
            ys = [predicted_vram_mib(p, x) for x in xs]
            ax.plot(xs, ys, color=c, linestyle=ls, linewidth=2 if m is MAIN else 1.5, alpha=0.9)
            rows = [r for r in fit if r["model"] == m["id"] and kvkey(r) == kv]
            okr = [r for r in rows if fits(r) and r["loaded_vram_mb"]]
            ax.plot([int(r["ctx"]) for r in okr], [float(r["loaded_vram_mb"]) for r in okr], linestyle="none",
                    marker=KV_MARKER[kv], markersize=8 if m is MAIN else 6, color=c,
                    markeredgecolor="white" if m is MAIN else c, markeredgewidth=1.5,
                    markerfacecolor=c if m is MAIN else "white")
            for r in rows:
                if r["status"] in ("oom", "error") or (r["status"] == "ok" and not fits(r)):
                    ax.plot(int(r["ctx"]), oom_y, marker="x", markersize=7, color=c, linestyle="none",
                            markeredgewidth=2)
            if m is MAIN:  # direct label where the predicted Phi line leaves the plot or ends
                lx = next((x for x, y in zip(xs, ys) if y > ymax * 0.97), xs[-1])
                ly = min(predicted_vram_mib(p, lx), ymax * 0.97)
                ax.annotate(kv_label(*kv), (lx, ly), xytext=(4, 0), textcoords="offset points", fontsize=8.5,
                            color=INK, va="center")
    ax.axhline(budget, color=INK, linewidth=1)
    ax.text(CTX_GRID[-1] * 1.07, budget - 30, f"{budget:,.0f} MiB GPU", va="top", ha="right", fontsize=8.5,
            color=INK)
    ax.set_xticks(CTX_GRID)
    ax.set_xticklabels([fmt_ctx(c) for c in CTX_GRID])
    ax.set_xlim(0, CTX_GRID[-1] * 1.08)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("context length (tokens, 1 slot)")
    ax.set_ylabel("GPU memory used after load (MiB)")
    style(ax)
    handles = [Line2D([], [], color=INK2, linestyle="-", marker="o", markerfacecolor=INK2,
                      label=f"{MAIN['label']} (32 KV heads): solid, filled"),
               Line2D([], [], color=INK2, linestyle="--", marker="o", markerfacecolor="white",
                      label=f"{MODELS[1]['label']} (2 KV heads): dashed, hollow"),
               Line2D([], [], color=INK2, linestyle="-", label="line = prediction (written before the runs)"),
               Line2D([], [], color=INK2, marker="x", linestyle="none", markeredgewidth=2,
                      label="x above the GPU line = OOM at load (stacked per KV type)")]
    handles += [Line2D([], [], color=KV_COLOR[kv], marker=KV_MARKER[kv], linestyle="none", label=kv_label(*kv))
                for kv in KV_CONFIGS]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.suptitle("Fig 1. GPU memory vs context, GTX 1650 4 GB, -fa on", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def needle_cells(needle, kv):
    rows = [r for r in needle if kvkey(r) == kv and r["status"] == "ok"]
    out = {}
    for kind in ("2k", "max_fit"):
        rr = [r for r in rows if r["ctx_kind"] == kind]
        if rr:
            out[kind] = (int(rr[0]["ctx"]), {(int(r["needle_id"]), int(r["depth_pct"])): r["correct"] == "1"
                                            for r in rr})
    return out


def fig2(ppl, needle, kvs, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    okp = [r for r in ppl if r["status"] == "ok"]
    ys = list(range(len(kvs)))[::-1]
    for y, kv in zip(ys, kvs):
        r = next((r for r in okp if kvkey(r) == kv), None)
        if r is None:
            a1.text(0, y, "  no result", va="center", fontsize=8.5, color=INK2)
            continue
        v, e = float(r["ppl"]), float(r["ppl_err"])
        a1.errorbar(v, y, xerr=e, marker=KV_MARKER[kv], color=KV_COLOR[kv], markersize=9, capsize=3,
                    markeredgecolor="white", linewidth=1.5)
        a1.annotate(f"{v:.3f} ± {e:.3f}", (v, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK)
    a1.set_yticks(ys)
    a1.set_yticklabels([kv_label(*kv) for kv in kvs])
    a1.set_ylim(-0.6, len(kvs) - 0.4)
    a1.set_xlabel("WikiText-2 perplexity (lower is better)")
    a1.set_title("Perplexity, ctx 2048, 40 chunks", fontsize=9.5, color=INK, loc="left")
    style(a1)
    a1.margins(x=0.25)

    # needle grid: one row per (KV type, ctx), 9 cells = 3 needles x 3 depths; filled = exact match
    rows = []
    for kv in kvs:
        for kind, (ctx, cells) in needle_cells(needle, kv).items():
            rows.append((kv, ctx, cells))
    for i, (kv, ctx, cells) in enumerate(rows):
        y = len(rows) - 1 - i
        for d_i, d in enumerate((10, 50, 90)):
            for n_i in range(3):
                x = d_i * 3.4 + n_i
                hit = cells.get((n_i, d))
                if hit is None:
                    continue
                a2.add_patch(plt.Rectangle((x - 0.42, y - 0.36), 0.84, 0.72, facecolor=INK if hit else "white",
                                           edgecolor=INK2, linewidth=1))
        score = sum(cells.values())
        a2.text(10.2, y, f"{score}/{len(cells)}", va="center", fontsize=9, color=INK)
    a2.set_yticks(range(len(rows))[::-1] if rows else [])
    a2.set_yticklabels([f"{kv_label(*kv)} @ {fmt_ctx(ctx)}" for kv, ctx, _ in rows])
    a2.set_xticks([1, 4.4, 7.8])
    a2.set_xticklabels(["depth 10%", "50%", "90%"])
    a2.set_xlim(-0.7, 11)
    a2.set_ylim(-0.7, max(len(rows), 1) - 0.3)
    a2.set_title("Needle in a haystack (filled = exact match)", fontsize=9.5, color=INK, loc="left")
    for s in ("top", "right", "left", "bottom"):
        a2.spines[s].set_visible(False)
    a2.tick_params(colors=INK2, labelsize=9, length=0)
    fig.suptitle(f"Fig 2. Quality per KV-cache type, {MAIN['label']} Q4_K_M", x=0.01, ha="left", fontsize=11,
                 color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def decode_stats(decode, kv):
    v = [float(r["req_tok_s_p50"]) for r in decode if kvkey(r) == kv and r["status"] == "ok" and r["req_tok_s_p50"]]
    return v


def fig3(decode, kvs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ys = list(range(len(kvs)))[::-1]
    for y, kv in zip(ys, kvs):
        v = decode_stats(decode, kv)
        if not v:
            ax.text(0.5, y, "no result", va="center", fontsize=8.5, color=INK2)
            continue
        med = st.median(v)
        ax.barh(y, med, height=0.45, color=KV_COLOR[kv])
        ax.plot(v, [y] * len(v), linestyle="none", marker="|", markersize=14, color=INK, markeredgewidth=1.5)
        ax.text(med, y, f"  {med:.1f} tok/s", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([kv_label(*kv) for kv in kvs])
    ax.set_xlabel("decode tokens/s per request (median of reps; ticks = each rep)")
    ax.margins(x=0.18)
    style(ax)
    fig.suptitle(f"Fig 3. Decode speed per KV type, {MAIN['label']}, ctx 2048, 1 user, 1536-token prompt",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- tables and answer

def md(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def table_fit(preds, fit) -> str:
    rows = []
    for m in MODELS:
        for kv in KV_CONFIGS:
            p = preds.get((m["id"], *kv))
            mm = measured_max(fit, m["id"], kv)
            if not mm["n"]:
                continue
            ok_rows = [r for r in fit if r["model"] == m["id"] and kvkey(r) == kv and fits(r)]
            top = max(ok_rows, key=lambda r: int(r["ctx"])) if ok_rows else None
            err = ""
            if top and top["loaded_vram_mb"]:
                pv = predicted_vram_mib(p, int(top["ctx"]))
                err = f"{(pv - float(top['loaded_vram_mb'])) / float(top['loaded_vram_mb']) * 100:+.1f}%"
            measured = "would not start" if mm["skipped"] else (
                f"{fmt_ctx(mm['max_ok'])}" + (f" (OOM at {fmt_ctx(mm['first_fail'])})" if mm["first_fail"] else
                                              " (whole grid)"))
            fail = next((r for r in fit if r["model"] == m["id"] and kvkey(r) == kv and r["status"] == "oom"
                         and mm["first_fail"] and int(r["ctx"]) == mm["first_fail"]), None)
            fa = re.search(r"allocating ([\d.]+) MiB", fail["message"]) if fail else None
            what = ""
            if fa:
                kv_mib = int(p["kv_bytes_per_token"]) * mm["first_fail"] / 2**20
                what = f"{float(fa.group(1)):,.0f} MiB " + ("(KV cache)" if abs(float(fa.group(1)) - kv_mib) < 1
                                                             else "(compute buffer, after KV fit)")
            rows.append([m["label"], kv_label(*kv), f"{int(p['kv_bytes_per_token']):,}",
                         fmt_ctx(int(p["predicted_max_ctx"])), measured,
                         f"{float(top['loaded_vram_mb']):,.0f}" if top and top["loaded_vram_mb"] else "", err, what])
    return md(["model", "KV type", "KV bytes/token", "predicted max ctx", "measured max ctx (grid)",
               "VRAM at that ctx (MiB)", "predicted vs measured VRAM", "allocation that failed at the next point"], rows)


def table_quality(ppl, needle, decode, kvs) -> str:
    base_ppl = next((float(r["ppl"]) for r in ppl if kvkey(r) == ("f16", "f16") and r["status"] == "ok"), None)
    base_tok = st.median(decode_stats(decode, ("f16", "f16"))) if decode_stats(decode, ("f16", "f16")) else None
    rows = []
    for kv in kvs:
        r = next((r for r in ppl if kvkey(r) == kv and r["status"] == "ok"), None)
        cells = needle_cells(needle, kv)
        nd = {k: f"{sum(c.values())}/{len(c)} @ {fmt_ctx(ctx)}" for k, (ctx, c) in cells.items()}
        tok = decode_stats(decode, kv)
        tmed = st.median(tok) if tok else None
        rows.append([
            kv_label(*kv),
            f"{float(r['ppl']):.3f} ± {float(r['ppl_err']):.3f}" if r else "",
            f"{(float(r['ppl']) / base_ppl - 1) * 100:+.2f}%" if r and base_ppl else "",
            nd.get("2k", ""), nd.get("max_fit", ""),
            f"{tmed:.1f}" if tmed else "", f"{(tmed / base_tok - 1) * 100:+.1f}%" if tmed and base_tok else "",
        ])
    return md(["KV type", "perplexity", "vs f16", "needle @ 2k", "needle @ max fit", "decode tok/s", "vs f16"], rows)


def answer(preds, fit, ppl, needle, decode, kvs) -> str:
    phi, qwen = MAIN, MODELS[1]
    f16 = ("f16", "f16")
    mx = {kv: measured_max(fit, phi["id"], kv)["max_ok"] for kv in kvs}
    base = mx.get(f16)
    parts = []
    for kv in kvs:
        if kv == f16 or not mx.get(kv):
            continue
        mult = f" ({mx[kv] / base:.1f}x)" if base else ""
        parts.append(f"{fmt_ctx(mx[kv])} with {kv_label(*kv)}{mult}")
    b1 = (f"**How much it buys:** on the 4 GB GTX 1650, {phi['label']} (Q4_K_M, 32 KV heads, "
          f"{int(preds[(phi['id'], *f16)]['kv_bytes_per_token']):,} B of KV per token at f16) starts and answers at "
          f"up to {fmt_ctx(base)} tokens with an f16 KV cache, " + ", ".join(parts) +
          " (largest grid point that loaded and generated; grid steps are 2k-8k apart).")
    pred_parts = [f"{int(preds[(phi['id'], *kv)]['predicted_max_ctx']):,}" for kv in kvs if mx.get(kv)]
    ff = {kv: measured_max(fit, phi["id"], kv)["first_fail"] for kv in kvs if mx.get(kv)}
    over = [int(preds[(phi['id'], *kv)]['predicted_max_ctx']) / f for kv, f in ff.items() if f]
    if over and len(over) == len(ff):
        b1 += (f" The memory model, written down before the runs, predicted {' / '.join(pred_parts)} tokens; the "
               f"real limits lie below the first failing grid points ({' / '.join(fmt_ctx(f) for f in ff.values())}), "
               f"so it overestimated by at least {min(over):.1f}-{max(over):.1f}x. At most of those failing points the "
               "KV cache itself was allocated and the context-sized compute buffer after it was not.")

    bp = next((float(r["ppl"]) for r in ppl if kvkey(r) == f16 and r["status"] == "ok"), None)
    cost = []
    for kv in kvs:
        if kv == f16:
            continue
        r = next((r for r in ppl if kvkey(r) == kv and r["status"] == "ok"), None)
        if r and bp:
            cost.append(f"{kv_label(*kv)} {(float(r['ppl']) / bp - 1) * 100:+.2f}%")
    needles = []
    for kv in kvs:
        c = needle_cells(needle, kv)
        if c:
            needles.append(f"{kv_label(*kv)} " + ", ".join(f"{sum(v.values())}/{len(v)} at {fmt_ctx(ctx)}"
                                                             for ctx, v in c.values()))
    bt = decode_stats(decode, f16)
    speed = []
    for kv in kvs:
        t = decode_stats(decode, kv)
        if kv != f16 and t and bt:
            speed.append(f"{kv_label(*kv)} {(st.median(t) / st.median(bt) - 1) * 100:+.1f}%")
    b2 = "**What it costs:** "
    b2 += (f"WikiText-2 perplexity vs f16 ({bp:.3f}): " + ", ".join(cost or ["n/a"]) + ". ") if bp else \
        "perplexity not measured. "
    b2 += ("Needle exact match (9 probes each): " + "; ".join(needles) + ". ") if needles else "needle not measured. "
    b2 += (f"Decode speed at 2k vs f16 ({st.median(bt):.1f} tok/s): " + ", ".join(speed or ["n/a"]) + ".") if bt \
        else "decode speed not measured."

    qf = measured_max(fit, qwen["id"], f16)
    qp = preds[(qwen["id"], *f16)]
    ratio = int(preds[(phi['id'], *f16)]['kv_bytes_per_token']) / int(qp['kv_bytes_per_token'])
    b3 = (f"**When it matters:** only when the KV cache, not the weights, fills the GPU. {qwen['label']} uses "
          f"grouped-query attention (2 KV heads, {int(qp['kv_bytes_per_token']):,} B/token at f16, {ratio:.1f}x less "
          f"than {phi['label']}); with a plain f16 cache it already "
          + (f"reached {fmt_ctx(qf['max_ok'])}" + (" (the top of the grid and its 32k position limit)"
                                                    if qf["max_ok"] == CTX_GRID[-1] else "")
             if qf["max_ok"] else ("did not fit" if qf["n"] else "(not measured)")) +
          ", so quantizing its cache buys it no usable context on this GPU. For a full-MHA model like "
          f"{phi['label']} it moves the context window from {fmt_ctx(base)} to "
          f"{fmt_ctx(max(v for v in mx.values() if v) if any(mx.values()) else None)} tokens.")
    deltas = [st.median(decode_stats(decode, kv)) / st.median(bt) - 1 for kv in kvs
              if kv != f16 and bt and decode_stats(decode, kv)]
    if deltas and max(deltas) < 0:
        b3 += (f" Quantized caches also decoded {-max(deltas) * 100:.0f}-{-min(deltas) * 100:.0f}% slower at 2k on "
               "this GPU, so use them only when the context you need does not fit at f16.")
    elif deltas:
        b3 += (f" Decode speed at 2k changed by {min(deltas) * 100:+.0f}% to {max(deltas) * 100:+.0f}% vs f16.")
    return "\n".join(f"- {b}" for b in (b1, b2, b3))


def inject(readme: Path, blocks: dict[str, str]) -> None:
    text = readme.read_text(encoding="utf-8")
    for key, body in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN generated:{key} -->).*?(<!-- END generated:{key} -->)", re.S)
        if not pat.search(text):
            raise RuntimeError(f"{readme} has no generated:{key} block")
        text = pat.sub(lambda m: m.group(1) + "\n" + body.strip() + "\n" + m.group(2), text)
    readme.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-readme", action="store_true")
    a = ap.parse_args(argv)
    preds, fit, ppl, needle, decode = load()
    if not preds:
        raise SystemExit("no kvq/predictions.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    kvs = kv_present(fit, MAIN["id"]) if fit else KV_CONFIGS
    fig1(preds, fit, FIGURES / "fig1_vram_vs_ctx.png")
    fig2(ppl, needle, kvs, FIGURES / "fig2_quality.png")
    fig3(decode, kvs, FIGURES / "fig3_decode.png")
    blocks = {"answer": answer(preds, fit, ppl, needle, decode, kvs), "fit": table_fit(preds, fit),
              "quality": table_quality(ppl, needle, decode, kvs)}
    (KVQ_DIR / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()) + "\n",
                                       encoding="utf-8")
    if not a.no_readme:
        inject(REPO_ROOT / "README.md", blocks)
    print("\n\n".join(blocks.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
