import csv

import pytest

from scripts.check_results import ROOT, summarize, validate
from sweep import append_progress, load_progress


def test_reference_tables():
    groups = list(summarize(ROOT))
    assert len(groups) == 143
    assert {row[5] for row in groups} == {3}


def test_reject_duplicate_cell(tmp_path):
    name = "nlp_sst2.csv"
    with (ROOT / name).open(newline="") as f:
        rows = list(csv.reader(f))
    with (tmp_path / name).open("w", newline="") as f:
        csv.writer(f).writerows(rows + [rows[1]])
    with pytest.raises(ValueError, match="duplicate"):
        validate(tmp_path, name)


def test_interrupted_sweep_resume(tmp_path):
    path = tmp_path / "progress.jsonl"
    cell = dict(run_key="k", method="DP-Mult", status="failed")
    append_progress(path, cell)
    assert load_progress(path) == []
    with path.open("a") as f:
        f.write('{"incomplete":')
    cell["status"] = "ok"
    append_progress(path, cell)
    assert load_progress(path) == [cell]
