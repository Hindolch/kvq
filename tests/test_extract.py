"""Invoice generator, normalisation, scoring and the extract command (against the mock server)."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest
import yaml

from sizer import REPO_ROOT
from sizer.common import EXTRACT_COLUMNS, read_rows
from sizer.extract_eval import norm_amount, norm_date, parse_output, score
from sizer.invoices import SCORED_FIELDS, generate, indian_grouping

GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9]Z[0-9A-Z]$")


def test_generate_is_deterministic_and_balanced():
    a, b = generate(50, 42), generate(50, 42)
    assert [i.text for i in a] == [i.text for i in b]
    assert [i.truth for i in a] == [i.truth for i in b]
    assert {i.template for i in a} == {"A", "B"}
    assert len({i.invoice_id for i in a}) == 50


def test_ground_truth_is_consistent_and_printed():
    for inv in generate(50, 42):
        t = inv.truth
        assert GSTIN_RE.match(t["vendor_gstin"]) and len(t["vendor_gstin"]) == 15
        assert abs(t["subtotal"] + t["tax_amount"] - t["total_amount"]) <= 0.011
        for f in ("invoice_number", "vendor_name", "vendor_gstin", "buyer_name"):
            assert t[f] in inv.text, (inv.invoice_id, f)
        for f in ("subtotal", "tax_amount", "total_amount"):
            assert indian_grouping(t[f]) in inv.text, (inv.invoice_id, f)


def test_date_formats_vary():
    texts = " ".join(i.text for i in generate(50, 42))
    assert re.search(r"\d{2}/\d{2}/\d{4}", texts)
    assert re.search(r"\d{4}-\d{2}-\d{2}", texts)
    assert re.search(r"\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{4}", texts)
    for cur in ("Rs.", "INR", "₹"):
        assert cur in texts


@pytest.mark.parametrize("x,s", [(0.5, "0.50"), (999, "999.00"), (1000, "1,000.00"), (123456, "1,23,456.00"),
                                 (12345678.9, "1,23,45,678.90")])
def test_indian_grouping(x, s):
    assert indian_grouping(x) == s


@pytest.mark.parametrize("v", ["2026-03-12", "12/03/2026", "12 Mar 2026", "12 March 2026", "12-03-2026"])
def test_norm_date(v):
    assert norm_date(v) == "2026-03-12"


@pytest.mark.parametrize("v", ["₹1,23,456.00", "Rs. 1,23,456", "INR 123456.00", 123456, "123,456.0"])
def test_norm_amount(v):
    assert norm_amount(v) == 123456.0


def test_score_perfect_and_tolerances():
    t = generate(1, 42)[0].truth
    assert all(score(dict(t), t).values())
    pred = {**t, "vendor_name": "  " + t["vendor_name"].upper() + " ", "subtotal": t["subtotal"] + 0.01,
            "total_amount": t["total_amount"] + 0.05, "vendor_gstin": t["vendor_gstin"].lower()}
    s = score(pred, t)
    assert s["vendor_name"] and s["subtotal"] and s["vendor_gstin"] and not s["total_amount"]
    assert not any(score(None, t).values())


def test_parse_output():
    t = generate(1, 42)[0].truth
    obj, valid = parse_output('```json\n' + __import__("json").dumps(t) + '\n```')
    assert valid and obj == t
    assert parse_output("not json") == (None, False)
    obj, valid = parse_output('{"invoice_number": "X"}')
    assert obj == {"invoice_number": "X"} and not valid


def _extract_env(tmp_path):
    models_dir, results = tmp_path / "models", tmp_path / "results"
    d = models_dir / "qwen2.5-1.5b-instruct"
    d.mkdir(parents=True)
    (d / "qwen2.5-1.5b-instruct-q4_k_m.gguf").write_bytes(b"x")
    (d / "qwen2.5-1.5b-instruct-oom-test.gguf").write_bytes(b"x")
    grid = yaml.safe_load((REPO_ROOT / "configs" / "grid.yaml").read_text())
    grid["models"] = grid["models"][:1]
    g = tmp_path / "grid.yaml"
    g.write_text(yaml.safe_dump(grid))
    cmd = [sys.executable, "-m", "sizer", "extract", "--tier", "test", "--binary", "mock", "--grid", str(g),
           "--models-dir", str(models_dir), "--results-dir", str(results), "--quants", "Q4_K_M", "--n", "6",
           "--health-timeout", "30"]
    return cmd, results


@pytest.mark.parametrize("reject,mode", [("0", "json_schema"), ("1", "json_object")])
def test_extract_command_against_mock(tmp_path, monkeypatch, reject, mode):
    monkeypatch.setenv("MOCK_LOAD_DELAY", "0.2")
    monkeypatch.setenv("MOCK_REJECT_JSON_SCHEMA", reject)
    cmd, results = _extract_env(tmp_path)
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO_ROOT)
    rows = read_rows(results / "extract.csv")
    assert len(rows) == 6 and list(rows[0].keys()) == EXTRACT_COLUMNS
    assert all(r["status"] == "ok" and r["mode"] == mode for r in rows)
    # json_object mode carries no schema: the mock's {"result": "mock"} must fail validation
    assert all(r["json_valid"] == ("True" if mode == "json_schema" else "False") for r in rows)
    # the mock returns empty strings / zeros, so nothing should score as correct
    assert all(r["n_correct"] == "0" for r in rows)
    assert (results / "extract_raw").exists()
    # resume: a second run adds nothing
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO_ROOT)
    assert len(read_rows(results / "extract.csv")) == 6


def test_scored_fields_match_columns():
    assert [c[3:] for c in EXTRACT_COLUMNS if c.startswith("ok_")] == SCORED_FIELDS
