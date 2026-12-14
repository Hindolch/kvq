"""Figures and markdown tables, all generated from results/*/bench.csv and results/*/extract.csv.

    python analysis/report.py

Writes results/derived/{calibration.json, validation.csv, tables.md} and figures/fig{1,2,3}_*.png.
Nothing here is typed by hand: every number comes from the CSVs, configs/hardware.json or configs/workloads.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from sizer import REPO_ROOT  # noqa: E402
from sizer.calculator import MIB, calibrate_all, config_medians, load_hardware, recommend  # noqa: E402
from sizer.cli import VALIDATION_COLUMNS  # noqa: E402
from sizer.common import DEFAULT_GRID, DEFAULT_MODELS_DIR, DEFAULT_RESULTS_DIR, load_grid, read_rows  # noqa: E402
from sizer.invoices import SCORED_FIELDS  # noqa: E402

# Validated categorical slots 1-3 (dataviz reference palette, all-pairs PASS); quant -> color everywhere.
QUANT_COLOR = {"Q4_K_M": "#257de0", "Q8_0": "#f47230", "F16": "#00b894"}
QUANT_ORDER = ["Q4_K_M", "Q8_0", "F16"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TIER_TITLE = {"laptop": "Laptop GTX 1650 (4 GB)", "t4": "Kaggle T4 (16 GB)"}


def short(model: str) -> str:
    return model.split("/")[-1].replace("Qwen2.5-", "").replace("-Instruct", "")


def model_style(model: str, calib: set[str]) -> dict:
    """Calibration model: filled circle, solid line. Holdout: hollow diamond, dashed line."""
    if model in calib:
        return {"marker": "o", "linestyle": "-", "fill": True}
    return {"marker": "D", "linestyle": "--", "fill": False}


def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def legend_handles(models: list[str], calib: set[str]) -> list:
    h = [Line2D([], [], color=QUANT_COLOR[q], linewidth=2, label=q) for q in QUANT_ORDER]
    for m in models:
        st = model_style(m, calib)
        role = "calibration" if m in calib else "holdout"
        h.append(Line2D([], [], color=INK2, marker=st["marker"], linestyle=st["linestyle"], markersize=7,
                        markerfacecolor=INK2 if st["fill"] else "white", label=f"{short(m)} ({role})"))
    return h


def tiers_present(results_dir: Path) -> list[str]:
    return [t for t in ("laptop", "t4") if (results_dir / t / "bench.csv").exists()]


# ---------------------------------------------------------------- figures

def fig1_throughput(recs_by_tier: dict, calib: set[str], out: Path) -> None:
    tiers = list(recs_by_tier)
    fig, axes = plt.subplots(1, len(tiers), figsize=(5.2 * len(tiers), 4.2), squeeze=False)
    models = sorted({r["model"] for recs in recs_by_tier.values() for r in recs})
    for ax, tier in zip(axes[0], tiers):
        recs = recs_by_tier[tier]
        for m in models:
            st = model_style(m, calib)
            for q in QUANT_ORDER:
                pts = sorted((r["concurrency"], r["agg_tok_s"]) for r in recs
                             if r["model"] == m and r["quant"] == q and r["status"] == "ok" and r.get("agg_tok_s"))
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=QUANT_COLOR[q], linewidth=2, linestyle=st["linestyle"], marker=st["marker"],
                        markersize=7, markerfacecolor=QUANT_COLOR[q] if st["fill"] else "white",
                        markeredgewidth=1.6)
        ooms = sorted({f"{short(r['model'])} {r['quant']} c{r['concurrency']}" for r in recs if r["status"] == "oom"})
        if ooms:
            ax.text(0.02, 0.98, "did not fit (oom):\n" + "\n".join(ooms), transform=ax.transAxes, va="top",
                    fontsize=8, color=INK2)
        ax.set_title(TIER_TITLE.get(tier, tier), fontsize=11, loc="left")
        ax.set_xlabel("concurrent users (= server slots)")
        ax.set_xticks(sorted({r["concurrency"] for r in recs}))
        ax.set_ylim(bottom=0)
        style_axes(ax)
    axes[0][0].set_ylabel("aggregate output tokens/s")
    fig.legend(handles=legend_handles(models, calib), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Fig 1. Aggregate throughput vs concurrency (llama.cpp, 512-token prompt, 128-token output)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig2_pred_vs_meas(validation: list[dict], calib: set[str], out: Path) -> None:
    ok = [v for v in validation if v["status"] == "ok"]
    gpus = list(dict.fromkeys(v["gpu"] for v in ok))
    panels = [("meas_vram_mib", "pred_vram_mib", "GPU memory (MiB)", 0.15, "memory"),
              ("meas_req_tok_s", "pred_req_tok_s", "per-user decode tokens/s", 0.30, "decode speed")]
    fig, axes = plt.subplots(len(gpus), 2, figsize=(9, 4.4 * len(gpus)), squeeze=False)
    models = sorted({v["model"] for v in ok})
    for row, gid in zip(axes, gpus):
        vs = [v for v in ok if v["gpu"] == gid]
        tier = vs[0]["tier"]
        for ax, (mk, pk, label, tol, title) in zip(row, panels):
            pts = [(v[mk], v[pk], v) for v in vs if v.get(mk) is not None and v.get(pk) is not None]
            if not pts:
                ax.set_axis_off()
                continue
            hi = max(max(a, b) for a, b, _ in pts) * 1.1
            ax.plot([0, hi], [0, hi], color=INK2, linewidth=1, label="y = x")
            for f in (1 + tol, 1 - tol):
                ax.plot([0, hi], [0, hi * f], color="#bdbdbd", linewidth=1, linestyle=":")
            ax.text(0.03, 0.97, f"dotted: ±{tol:.0%} target band", transform=ax.transAxes, fontsize=8, color=INK2,
                    va="top")
            for a, b, v in pts:
                st = model_style(v["model"], calib)
                ax.plot([a], [b], linestyle="none", marker=st["marker"], markersize=8, markeredgewidth=1.6,
                        color=QUANT_COLOR[v["quant"]], markerfacecolor=QUANT_COLOR[v["quant"]] if st["fill"] else "white")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect("equal")
            ax.set_xlabel(f"measured {label}")
            ax.set_ylabel(f"predicted {label}")
            ax.set_title(f"{TIER_TITLE.get(tier, tier)}: {title}", fontsize=10, loc="left")
            style_axes(ax)
    fig.legend(handles=legend_handles(models, calib), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Fig 2. Calculator predictions vs measurements (eta and overhead fitted on 1.5B only; 3B = holdout)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def extract_summary(results_dir: Path) -> list[dict]:
    out = []
    for tier in tiers_present(results_dir):
        p = results_dir / tier / "extract.csv"
        latest = {}
        for r in read_rows(p):
            latest[(r["run_id"], r["invoice_id"])] = r
        groups: dict = {}
        for r in latest.values():
            groups.setdefault((tier, r["model"], r["quant"]), []).append(r)
        for (t, m, q), rs in sorted(groups.items()):
            ok = [r for r in rs if r["status"] == "ok"]
            rec = {"tier": t, "model": m, "quant": q, "n": len(ok), "status": "ok" if ok else rs[0]["status"],
                   "mode": ok[0]["mode"] if ok else ""}
            if ok:
                rec["json_valid"] = statistics.mean(r["json_valid"] == "True" for r in ok)
                rec["all_fields"] = statistics.mean(r["all_correct"] == "True" for r in ok)
                rec["field_acc"] = statistics.mean(int(r["n_correct"]) / len(SCORED_FIELDS) for r in ok)
                for f in SCORED_FIELDS:
                    rec[f] = statistics.mean(r[f"ok_{f}"] == "True" for r in ok)
            out.append(rec)
    return out


def fig3_quality_speed(ext: list[dict], recs_by_tier: dict, calib: set[str], conc: int, out: Path) -> bool:
    tiers = [t for t in recs_by_tier if any(e["tier"] == t and e["status"] == "ok" for e in ext)]
    if not tiers:
        return False
    width = max(8.5, 5.2 * len(tiers))
    fig, axes = plt.subplots(1, len(tiers), figsize=(width, 4.6), squeeze=False)
    models = sorted({e["model"] for e in ext})
    for ax, tier in zip(axes[0], tiers):
        speed = {(r["model"], r["quant"]): r["agg_tok_s"] for r in recs_by_tier[tier]
                 if r["status"] == "ok" and r["concurrency"] == conc}
        for e in ext:
            if e["tier"] != tier or e["status"] != "ok" or (e["model"], e["quant"]) not in speed:
                continue
            st = model_style(e["model"], calib)
            x, y = speed[(e["model"], e["quant"])], e["all_fields"] * 100
            ax.plot([x], [y], linestyle="none", marker=st["marker"], markersize=9, markeredgewidth=1.6,
                    color=QUANT_COLOR[e["quant"]], markerfacecolor=QUANT_COLOR[e["quant"]] if st["fill"] else "white")
            ax.annotate(f"{short(e['model'])} {e['quant']}", (x, y), xytext=(6, 4), textcoords="offset points",
                        fontsize=8, color=INK2)
        ax.set_title(TIER_TITLE.get(tier, tier), fontsize=11, loc="left")
        ax.set_xlabel(f"aggregate output tokens/s at {conc} concurrent users (bench)")
        ax.set_ylim(0, 105)
        ax.set_xlim(left=0)
        style_axes(ax)
    axes[0][0].set_ylabel("invoices with all 8 fields correct (%)")
    fig.legend(handles=legend_handles(models, calib), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Fig 3. Extraction quality vs speed per model and quantization (50 synthetic invoices)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- tables

def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def n(x, nd=1):
    return "" if x is None else f"{x:,.{nd}f}"


def pct(x, signed=True):
    return "" if x is None else (f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%")


def table_configs(recs_by_tier: dict) -> str:
    rows = []
    for tier, recs in recs_by_tier.items():
        for r in recs:
            vram = (r["peak_vram_mb"] - r["idle_vram_mb"]) if r["status"] == "ok" and r.get("peak_vram_mb") is not None \
                and r.get("idle_vram_mb") is not None else None
            rows.append([tier, short(r["model"]), r["quant"], r["concurrency"], r["status"], r.get("n_reps", ""),
                         n(r.get("ttft_p50_ms"), 0), n(r.get("tpot_p50_ms"), 2), n(r.get("req_tok_s_p50")),
                         n(r.get("agg_tok_s")), n(vram, 0)])
    return md_table(["tier", "model", "quant", "users", "status", "reps", "TTFT p50 ms", "TPOT p50 ms",
                     "per-user tok/s", "aggregate tok/s", "peak VRAM MiB (− idle)"], rows)


def table_errors(validation: list[dict]) -> str:
    rows = []
    for gid in dict.fromkeys(v["gpu"] for v in validation):
        for split in ("calibration", "holdout"):
            vs = [v for v in validation if v["gpu"] == gid and v["split"] == split and v["status"] == "ok"]
            if not vs:
                continue
            row = [gid, split, len(vs)]
            for k, tol in (("err_vram", 0.15), ("err_req_tok_s", 0.30), ("err_agg_tok_s", None)):
                errs = [abs(v[k]) for v in vs if v.get(k) is not None]
                cells = [pct(statistics.median(errs), False), pct(max(errs), False)] if errs else ["", ""]
                if tol:
                    cells.append(f"{sum(e <= tol for e in errs)}/{len(errs)}" if errs else "")
                row += cells
            rows.append(row)
    return md_table(["GPU", "split", "configs", "VRAM median abs err", "VRAM max abs err", "VRAM within 15%",
                     "per-user median abs err", "per-user max abs err", "per-user within 30%",
                     "aggregate median abs err", "aggregate max abs err"], rows)


def table_single_user(validation: list[dict]) -> str:
    """The PRD success criterion: 3B holdout, single-user decode and peak VRAM."""
    rows = [[v["gpu"], short(v["model"]), v["quant"], n(v.get("meas_vram_mib"), 0), n(v.get("pred_vram_mib"), 0),
             pct(v.get("err_vram")), n(v.get("meas_req_tok_s")), n(v.get("pred_req_tok_s")), pct(v.get("err_req_tok_s"))]
            for v in validation if v["split"] == "holdout" and v["status"] == "ok" and v["concurrency"] == 1]
    return md_table(["GPU", "model", "quant", "measured VRAM MiB", "predicted", "error", "measured tok/s",
                     "predicted", "error"], rows)


def table_fit(validation: list[dict]) -> str:
    rows = []
    for gid in dict.fromkeys(v["gpu"] for v in validation):
        vs = [v for v in validation if v["gpu"] == gid]
        mism = [f"{short(v['model'])} {v['quant']} c{v['concurrency']}" for v in vs if v["fit_check"] != "match"]
        rows.append([gid, len(vs), sum(v["status"] == "oom" for v in vs), sum(v["fit_check"] == "match" for v in vs),
                     ", ".join(mism) or "none"])
    return md_table(["GPU", "configs", "measured oom", "fit call matches", "mismatches"], rows)


def table_extract(ext: list[dict]) -> str:
    rows = [[e["tier"], short(e["model"]), e["quant"], e["status"], e["n"], e.get("mode", ""),
             pct(e.get("json_valid"), False), pct(e.get("all_fields"), False), pct(e.get("field_acc"), False)]
            + [pct(e.get(f), False) for f in SCORED_FIELDS] for e in ext]
    return md_table(["tier", "model", "quant", "status", "invoices", "mode", "JSON valid", "all fields correct",
                     "mean field accuracy"] + SCORED_FIELDS, rows)


def table_recommend(workloads: list[dict], hw: dict, cal: dict, models_dir: Path) -> str:
    rows = []
    for w in workloads:
        try:
            rs = recommend(w["model"], w["quant"], w["ctx"], w["users"], w["min_tok_s"], hw, cal, models_dir)
        except Exception as e:  # e.g. no internet for an unmeasured model's config.json
            rows.append([w["name"], short(w["model"]), w["quant"], w["ctx"], w["users"], w["min_tok_s"],
                         f"error: {e.__class__.__name__}", "", "", ""])
            continue
        rec = next((r for r in rs if r["recommended"]), None)
        if rec is None:
            rows.append([w["name"], short(w["model"]), w["quant"], w["ctx"], w["users"], w["min_tok_s"],
                         "none in hardware.json", "", "", ""])
            continue
        basis = "measured GPU (own eta)" if rec["label"] == "measured" else "predicted (T4 eta)"
        rows.append([w["name"], short(w["model"]), w["quant"], w["ctx"], w["users"], w["min_tok_s"], rec["gpu"],
                     n(rec["per_user_tok_s"]), n(rec["agg_tok_s"], 0), basis])
    return md_table(["workload", "model", "quant", "ctx/user", "users", "min tok/s/user", "smallest GPU that meets it",
                     "predicted tok/s/user", "predicted aggregate tok/s", "basis"], rows)


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--workloads", default=str(REPO_ROOT / "configs" / "workloads.yaml"))
    ap.add_argument("--figures-dir", default=str(REPO_ROOT / "figures"))
    a = ap.parse_args(argv)

    results_dir, models_dir = Path(a.results_dir), Path(a.models_dir)
    figs, derived = Path(a.figures_dir), results_dir / "derived"
    figs.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    grid, hw = load_grid(a.grid), load_hardware()
    calib = {m["id"] for m in grid["models"] if m.get("role") == "calibration"}

    cal, validation = calibrate_all(results_dir, grid, hw, models_dir)
    (derived / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    with open(derived / "validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=VALIDATION_COLUMNS)
        w.writeheader()
        for r in validation:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    recs_by_tier = {t: config_medians(read_rows(results_dir / t / "bench.csv")) for t in tiers_present(results_dir)}
    ext = extract_summary(results_dir)

    fig1_throughput(recs_by_tier, calib, figs / "fig1_throughput.png")
    fig2_pred_vs_meas(validation, calib, figs / "fig2_pred_vs_measured.png")
    has3 = fig3_quality_speed(ext, recs_by_tier, calib, grid["extract"]["concurrency"],
                              figs / "fig3_quality_vs_speed.png")

    workloads = yaml.safe_load(Path(a.workloads).read_text(encoding="utf-8"))["workloads"]
    cal_lines = []
    for gid, c in cal["gpus"].items():
        overhead = "n/a" if c["overhead_bytes"] is None else f"{c['overhead_bytes'] / MIB:,.0f} MiB"
        cal_lines.append(f"- **{gid}**: eta = {c['eta']:.3f} (range {c['eta_min']:.3f}–{c['eta_max']:.3f} over "
                         f"{c['n_configs']} 1.5B configs), overhead = {overhead}")
    parts = [
        "<!-- generated by analysis/report.py from results/*/bench.csv and results/*/extract.csv; do not edit -->",
        "## Calibration", "\n".join(cal_lines),
        "## Calculator error (holdout = 3B, never used for fitting)", table_errors(validation),
        "### 3B holdout, single user", table_single_user(validation),
        "## Fit / no-fit check", table_fit(validation),
        "## GPU recommendation (smallest GPU that meets the target)", table_recommend(workloads, hw, cal, models_dir),
        "## Extraction check", table_extract(ext) if ext else "_no extract.csv yet_",
        "## Median per config", table_configs(recs_by_tier),
    ]
    (derived / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {derived / 'tables.md'}, {derived / 'calibration.json'}, {derived / 'validation.csv'}")
    print(f"wrote figures to {figs} (fig3: {'yes' if has3 else 'skipped, no extraction data'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
