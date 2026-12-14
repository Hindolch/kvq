"""calibrate -> size -> recommend on synthetic results generated with known eta/overhead."""

from __future__ import annotations

import csv
import json

import pytest

from sizer.calculator import MIB, calibrate_all, load_hardware, recommend, size
from sizer.cli import main as cli_main
from sizer.common import load_grid
from tests.synthetic import TIERS, write_results


@pytest.fixture
def synth(tmp_path):
    results, models = tmp_path / "results", tmp_path / "models"
    write_results(results, models)
    return results, models


def test_calibrate_recovers_truth_and_validates_holdout(synth):
    results, models = synth
    cal, val = calibrate_all(results, load_grid(), load_hardware(), models)
    for gid, tier in (("laptop", "laptop"), ("T4", "t4")):
        assert cal["gpus"][gid]["eta"] == pytest.approx(TIERS[tier]["eta"])
        assert cal["gpus"][gid]["overhead_bytes"] == pytest.approx(TIERS[tier]["overhead"], rel=1e-6)
    hold = [v for v in val if v["split"] == "holdout" and v["status"] == "ok"]
    assert hold and all(abs(v["err_vram"]) < 1e-6 and abs(v["err_req_tok_s"]) < 1e-6 for v in hold)
    # aggregate in the fixture is 80% of the decode model (prefill time): the error must show it, not hide it
    assert all(v["err_agg_tok_s"] == pytest.approx(0.25) for v in hold)
    ooms = [v for v in val if v["status"] == "oom"]
    assert ooms and all(v["gpu"] == "laptop" for v in ooms)  # 3B F16 cannot fit in 4 GB
    assert all(v["fit_check"] == "match" for v in val)
    assert cal["bpw_fit"]["Q4_K_M"] == pytest.approx(5.0)


def test_size_and_recommend(synth):
    results, models = synth
    hw = load_hardware()
    cal, _ = calibrate_all(results, load_grid(), hw, models)
    s = size("Qwen/Qwen2.5-3B-Instruct", "F16", 4096, 16, hw["laptop"], cal, models)
    assert not s["fits"] and s["label"] == "measured" and s["max_users"] == 0
    s = size("Qwen/Qwen2.5-3B-Instruct", "Q4_K_M", 4096, 16, hw["A10"], cal, models)
    assert s["fits"] and s["label"] == "predicted" and s["eta"] == pytest.approx(TIERS["t4"]["eta"])
    assert s["ctx_slot"] == 4096 and s["kv_mib"] == pytest.approx(16 * 4096 * 2 * 36 * 2 * 128 * 2 / MIB)
    rows = recommend("Qwen/Qwen2.5-3B-Instruct", "Q4_K_M", 4096, 16, 15, hw, cal, models)
    assert [r["gpu"] for r in rows][0] == "laptop"           # smallest first
    rec = [r for r in rows if r["recommended"]]
    assert len(rec) == 1 and rec[0]["meets"]
    assert all(not r["meets"] for r in rows[:rows.index(rec[0])])


def test_cli_calibrate_size_recommend(synth, tmp_path, capsys):
    results, models = synth
    out = tmp_path / "derived"
    assert cli_main(["calibrate", "--results-dir", str(results), "--models-dir", str(models),
                     "--out-dir", str(out)]) == 0
    cal = json.loads((out / "calibration.json").read_text())
    assert set(cal["gpus"]) == {"laptop", "T4"}
    with open(out / "validation.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 36
    args = ["--model", "Qwen/Qwen2.5-3B-Instruct", "--quant", "Q4_K_M", "--ctx", "4096", "--users", "16",
            "--calibration", str(out / "calibration.json"), "--models-dir", str(models)]
    assert cli_main(["size", *args, "--gpu", "T4"]) == 0
    assert cli_main(["recommend", *args, "--min-tok-s", "15"]) == 0
    text = capsys.readouterr().out
    assert "fits:" in text and "->" in text
