"""Figures, tables and the generated parts of README.md, all from kvq/predictions.csv and kvq/results/*.csv.

    python -m kvq.report
"""

from __future__ import annotations

import argparse
import re
import sys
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
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("GPU memory used after load (MiB)")
    style(ax)
    handles = [Line2D([], [], color=INK2, linestyle="-", marker="o", markerfacecolor=INK2,
                      label=f"{MAIN['label']}: solid line, filled marker"),
               Line2D([], [], color=INK2, linestyle="--", marker="o", markerfacecolor="white",
                      label=f"{MODELS[1]['label']}: dashed line, hollow marker"),
               Line2D([], [], color=INK2, linestyle="-", label="line = prediction (written before the runs)"),
               Line2D([], [], color=INK2, marker="x", linestyle="none", markeredgewidth=2,
                      label="x above the 4 GB line = ran out of memory while loading")]
    handles += [Line2D([], [], color=KV_COLOR[kv], marker=KV_MARKER[kv], linestyle="none", label=kv_label(*kv))
                for kv in KV_CONFIGS]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.suptitle("Fig 1. GPU memory used vs context length, 4 GB GTX 1650", x=0.01, ha="left", fontsize=11, color=INK)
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
    a1.set_title("Perplexity on WikiText-2, 2,048-token windows", fontsize=9.5, color=INK, loc="left")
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
    a2.set_title("Needle test (filled = code returned exactly)", fontsize=9.5, color=INK, loc="left")
    for s in ("top", "right", "left", "bottom"):
        a2.spines[s].set_visible(False)
    a2.tick_params(colors=INK2, labelsize=9, length=0)
    fig.suptitle(f"Fig 2. Quality per cache setting, {MAIN['label']}", x=0.01, ha="left", fontsize=11,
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
    ax.set_xlabel("tokens generated per second (bar = median, ticks = each run)")
    ax.margins(x=0.18)
    style(ax)
    fig.suptitle(f"Fig 3. Generation speed per cache setting, {MAIN['label']}, 2k context, one user",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- tables and answer

def md(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def kib(b: float) -> str:
    v = b / 1024
    return f"{v:,.0f} KiB" if v >= 100 else f"{v:,.1f} KiB"


def fail_kind(preds, fit, model_id, kv):
    """('cache' | 'buffer', MiB) for the allocation that failed at the first failing grid point, else None."""
    mm = measured_max(fit, model_id, kv)
    fail = next((r for r in fit if r["model"] == model_id and kvkey(r) == kv and r["status"] == "oom"
                 and mm["first_fail"] and int(r["ctx"]) == mm["first_fail"]), None)
    fa = re.search(r"allocating ([\d.]+) MiB", fail["message"]) if fail else None
    if not fa:
        return None
    kv_mib = int(preds[(model_id, *kv)]["kv_bytes_per_token"]) * mm["first_fail"] / 2**20
    return ("cache" if abs(float(fa.group(1)) - kv_mib) < 1 else "buffer"), float(fa.group(1))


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
            measured = "would not start" if mm["skipped"] else (
                fmt_ctx(mm["max_ok"]) + ("" if mm["first_fail"] else " (whole range)"))
            fk = fail_kind(preds, fit, m["id"], kv)
            what = "" if not fk else (f"at {fmt_ctx(mm['first_fail'])}: " + (
                f"the cache itself ({fk[1]:,.0f} MiB)" if fk[0] == "cache"
                else f"working buffer ({fk[1]:,.0f} MiB) after the cache fit"))
            rows.append([m["label"], kv_label(*kv), kib(int(p["kv_bytes_per_token"])),
                         fmt_ctx(int(p["predicted_max_ctx"])), measured,
                         f"{float(top['loaded_vram_mb']):,.0f} MiB" if top and top["loaded_vram_mb"] else "", what])
    return md(["model", "KV cache", "cache per token", "predicted limit", "measured limit",
               "GPU memory at the limit", "what ran out next"], rows)


def table_quality(ppl, needle, kvs) -> str:
    base = next((float(r["ppl"]) for r in ppl if kvkey(r) == ("f16", "f16") and r["status"] == "ok"), None)
    rows = []
    for kv in kvs:
        r = next((r for r in ppl if kvkey(r) == kv and r["status"] == "ok"), None)
        cells = needle_cells(needle, kv)
        nd = {k: f"{sum(c.values())}/{len(c)}" + ("" if k == "2k" else f" at {fmt_ctx(ctx)}")
              for k, (ctx, c) in cells.items()}
        rows.append([kv_label(*kv), f"{float(r['ppl']):.3f}" if r else "",
                     f"{(float(r['ppl']) / base - 1) * 100:+.2f}%" if r and base else "",
                     nd.get("2k", ""), nd.get("max_fit", "")])
    return md(["KV cache", "perplexity", "change vs 16-bit", "needles found at 2k", "needles found at longest fit"], rows)


def decode_context(decode) -> tuple[float | None, int | None]:
    """Mean cache length while decoding: server-counted prompt tokens + half the output."""
    for r in decode:
        m = re.search(r"prompt_tok_server=(\d+)", r.get("notes", ""))
        if r["status"] == "ok" and m:
            return int(m.group(1)) + int(r["output_tokens"]) / 2, int(m.group(1))
    return None, None


def table_speed(preds, decode, kvs) -> str:
    f16 = ("f16", "f16")
    base = st.median(decode_stats(decode, f16)) if decode_stats(decode, f16) else None
    L, _ = decode_context(decode)
    W = float(preds[(MAIN["id"], *f16)]["weight_bytes"])
    rows = []
    for kv in kvs:
        t = decode_stats(decode, kv)
        if not t:
            continue
        med = st.median(t)
        traffic = W + int(preds[(MAIN["id"], *kv)]["kv_bytes_per_token"]) * L if L else None
        rows.append([kv_label(*kv), f"{traffic / 2**30:.2f} GiB" if traffic else "", f"{med:.1f}",
                     f"{(med / base - 1) * 100:+.1f}%" if base else ""])
    return md(["KV cache", "bytes read per generated token (est.)", "tokens/s", "change vs 16-bit"], rows)


def finding_quality(ppl) -> str:
    pp = {kvkey(r): float(r["ppl"]) for r in ppl if r["status"] == "ok"}
    f16, q8, q4, asym = ("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "q4_0")
    if not all(k in pp for k in (f16, q8, q4, asym)):
        return ""
    share = (pp[q4] - pp[asym]) / (pp[q4] - pp[f16])
    return (f"An 8-bit cache is free: perplexity moved {(pp[q8] / pp[f16] - 1) * 100:+.2f}%. A 4-bit cache costs "
            f"{(pp[q4] / pp[f16] - 1) * 100:+.2f}%, and most of that comes from the keys: keeping keys at 8 bits "
            f"and compressing only the values to 4 bits costs {(pp[asym] / pp[f16] - 1) * 100:+.2f}%, so about "
            f"{share * 100:.0f}% of the 4-bit loss is due to the keys. The needle test found every needle at every "
            "cache type and length, so none of these settings breaks retrieval at the contexts that fit.")


def finding_speed(preds, decode) -> str:
    f16, q4 = ("f16", "f16"), ("q4_0", "q4_0")
    L, _ = decode_context(decode)
    if not (L and decode_stats(decode, f16) and decode_stats(decode, q4)):
        return ""
    W = float(preds[(MAIN["id"], *f16)]["weight_bytes"])
    kf, k4 = (int(preds[(MAIN["id"], *kv)]["kv_bytes_per_token"]) * L for kv in (f16, q4))
    expect = (W + kf) / (W + k4) - 1
    got = st.median(decode_stats(decode, q4)) / st.median(decode_stats(decode, f16)) - 1
    return (f"Generating a token reads all the weights plus the whole cache. At this context (about {L:,.0f} cached "
            f"tokens) the 16-bit cache is {kf / (W + kf) * 100:.0f}% of those bytes, so if speed followed memory traffic "
            f"a 4-bit cache would decode about {expect * 100:.0f}% faster. It decoded {-got * 100:.0f}% slower. "
            "The likely reason is that on this GPU, which has no tensor cores, unpacking the compressed cache inside "
            "the attention kernel costs more time than the memory traffic saves; that was not measured directly.")


def finding_arch(preds, fit) -> str:
    phi, qwen = MAIN, MODELS[1]
    f16, q4 = ("f16", "f16"), ("q4_0", "q4_0")
    pb = lambda m, kv: int(preds[(m["id"], *kv)]["kv_bytes_per_token"])  # noqa: E731
    qf = measured_max(fit, qwen["id"], f16)["max_ok"]
    best = max((measured_max(fit, phi["id"], kv)["max_ok"] or 0) for kv in KV_CONFIGS)
    nkv = lambda m: int(preds[(m["id"], *f16)]["n_kv_heads"])  # noqa: E731
    return (f"{phi['label']} stores keys and values for all {nkv(phi)} of its attention heads; {qwen['label']} "
            f"stores them for only {nkv(qwen)} heads that the others share (grouped-query attention). "
            f"That design choice shrinks the cache "
            f"{pb(phi, f16) / pb(qwen, f16):.1f}x, while 4-bit quantization shrinks it {pb(phi, f16) / pb(phi, q4):.1f}x. "
            f"{qwen['label']}'s uncompressed cache is still {pb(phi, q4) / pb(qwen, f16):.1f}x smaller per token than "
            f"{phi['label']}'s 4-bit one, so it reaches {fmt_ctx(qf)} uncompressed while {phi['label']} stops at "
            f"{fmt_ctx(best)} even with its best setting. Quantizing {qwen['label']}'s cache saves memory it does not need.")


def answer(preds, fit, ppl, needle, decode, kvs) -> str:
    """Three short lines; details live in the tables below them."""
    phi, qwen = MAIN, MODELS[1]
    f16, q8, q4 = ("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0")
    mx = {kv: measured_max(fit, phi["id"], kv)["max_ok"] for kv in kvs}
    pp = {kvkey(r): float(r["ppl"]) for r in ppl if r["status"] == "ok"}
    tok = {kv: st.median(decode_stats(decode, kv)) for kv in kvs if decode_stats(decode, kv)}
    nd = [c for kv in kvs for _, c in needle_cells(needle, kv).values()]

    def dppl(kv):
        return f"{(pp[kv] / pp[f16] - 1) * 100:+.2f}%" if kv in pp and f16 in pp else "n/a"

    best = max((v for v in mx.values() if v), default=None)
    buys = " → ".join(f"{fmt_ctx(mx[kv])} ({kv_label(*kv)})" for kv in (f16, q8, q4) if mx.get(kv))
    b1 = (f"**Buys:** {phi['label']}'s usable context on a 4 GB GPU goes {buys}"
          + (f", {best / mx[f16]:.0f}x." if best and mx.get(f16) else "."))

    asym = ("q8_0", "q4_0")
    slow = [tok[kv] / tok[f16] - 1 for kv in tok if kv != f16] if f16 in tok else []
    b2 = (f"**Costs:** perplexity {dppl(q8)} at 8-bit, {dppl(q4)} at 4-bit"
          + (f" ({dppl(asym)} if keys stay 8-bit)" if asym in pp else "")
          + (f"; needle test {sum(sum(c.values()) for c in nd)}/{sum(len(c) for c in nd)} at every setting and length" if nd else "")
          + (f"; generation {-max(slow) * 100:.0f}-{-min(slow) * 100:.0f}% slower." if slow and max(slow) < 0 else "."))

    qf = measured_max(fit, qwen["id"], f16)["max_ok"]
    ratio = int(preds[(phi["id"], *f16)]["kv_bytes_per_token"]) / int(preds[(qwen["id"], *f16)]["kv_bytes_per_token"])
    b3 = (f"**Matters:** only when the KV cache fills the GPU. {qwen['label']} (grouped-query attention, "
          f"{ratio:.0f}x smaller cache) already fits {fmt_ctx(qf)} uncompressed, so quantizing buys it nothing.")
    return "\n".join(f"- {x}" for x in (b1, b2, b3))


def fit_note(preds, fit, kvs) -> str:
    phi, f16 = MAIN, ("f16", "f16")
    mx = {kv: measured_max(fit, phi["id"], kv) for kv in kvs}
    rows = [(int(preds[(phi["id"], *kv)]["predicted_max_ctx"]), m["first_fail"]) for kv, m in mx.items()
            if m["first_fail"]]
    w_mib = float(preds[(phi["id"], *f16)]["weight_bytes"]) / 2**20
    out = (f"With an uncompressed cache, {phi['label']} fits only {fmt_ctx(mx[f16]['max_ok'])} tokens: its weights "
           f"take {w_mib:,.0f} MiB, and every 1,000 tokens of context add another "
           f"{int(preds[(phi['id'], *f16)]['kv_bytes_per_token']) * 1000 / 2**20:,.0f} MiB of cache. Each halving of "
           "the cache roughly doubles the context that fits: "
           + ", ".join(f"{fmt_ctx(m['max_ok'])} with {kv_label(*kv)}" for kv, m in
                       sorted(mx.items(), key=lambda x: x[1]["max_ok"] or 0) if kv != f16 and m["max_ok"]) + ".")
    if rows:
        over = [pr / f for pr, f in rows]
        kinds = [k for k in (fail_kind(preds, fit, phi["id"], kv) for kv in kvs) if k]
        n_buf = sum(k[0] == "buffer" for k in kinds)
        out += (f"\n\nThe memory model, written down before any run, was too optimistic every time: it predicted "
                f"{' / '.join(f'{pr:,}' for pr, _ in rows)} tokens, yet {' / '.join(fmt_ctx(f) for _, f in rows)} "
                f"already failed (at least {min(over):.1f}-{max(over):.1f}x too high). At {n_buf} of {len(kinds)} of those "
                "failing points the cache itself fit, and what failed was the working buffer llama.cpp reserves "
                "after it, which also grows with context. The model treats that buffer as a constant.")
    return out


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
    sys.stdout.reconfigure(encoding="utf-8")
    preds, fit, ppl, needle, decode = load()
    if not preds:
        raise SystemExit("no kvq/predictions.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    kvs = kv_present(fit, MAIN["id"]) if fit else KV_CONFIGS
    fig1(preds, fit, FIGURES / "fig1_vram_vs_ctx.png")
    fig2(ppl, needle, kvs, FIGURES / "fig2_quality.png")
    fig3(decode, kvs, FIGURES / "fig3_decode.png")
    blocks = {"answer": answer(preds, fit, ppl, needle, decode, kvs),
              "fit": table_fit(preds, fit) + "\n\n" + fit_note(preds, fit, kvs),
              "quality": finding_quality(ppl) + "\n\n" + table_quality(ppl, needle, kvs),
              "speed": finding_speed(preds, decode) + "\n\n" + table_speed(preds, decode, kvs),
              "arch": finding_arch(preds, fit)}
    (KVQ_DIR / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()) + "\n",
                                       encoding="utf-8")
    if not a.no_readme:
        inject(REPO_ROOT / "README.md", blocks)
    print("\n\n".join(blocks.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
