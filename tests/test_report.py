"""analysis/report.py end to end on synthetic results (no GPU, no network for the measured models)."""

from __future__ import annotations

import importlib.util

import yaml

from sizer import REPO_ROOT
from tests.synthetic import write_results


def test_report_writes_figures_and_tables(tmp_path):
    results, models, figs = tmp_path / "results", tmp_path / "models", tmp_path / "figures"
    write_results(results, models)
    wl = tmp_path / "workloads.yaml"  # measured models only: keeps the test offline
    all_wl = yaml.safe_load((REPO_ROOT / "configs" / "workloads.yaml").read_text())["workloads"]
    wl.write_text(yaml.safe_dump({"workloads": [w for w in all_wl if "7B" not in w["model"]]}))
    spec = importlib.util.spec_from_file_location("report", REPO_ROOT / "analysis" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    assert report.main(["--results-dir", str(results), "--models-dir", str(models), "--figures-dir", str(figs),
                        "--workloads", str(wl)]) == 0
    for f in ("fig1_throughput.png", "fig2_pred_vs_measured.png", "fig3_quality_vs_speed.png"):
        assert (figs / f).stat().st_size > 10_000
    md = (results / "derived" / "tables.md").read_text(encoding="utf-8")
    for heading in ("## Calibration", "## Calculator error", "## Fit / no-fit check", "## GPU recommendation",
                    "## Extraction check", "## Median per config"):
        assert heading in md
    assert "|err|" not in md  # pipes inside cells would break the markdown table
    assert "MISMATCH" not in md
