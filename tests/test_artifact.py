"""End-to-end artifact verification: archived CSVs, plots, and CLI dry-runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_verify_results_script(tmp_path):
    summary = tmp_path / "summary.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_results.py"), "--out", str(summary)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Validated 52 three-seed settings (156 paired runs)" in proc.stdout
    assert "50/52 positive mean gains" in proc.stdout
    assert "54/54 ResNet-18 wins" in proc.stdout
    assert summary.exists()


def test_make_paper_figures(tmp_path):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "plotting" / "make_paper_figures.py"),
            "--out-dir",
            str(tmp_path),
        ],
        check=True,
    )
    for name in ("vision_final.pdf", "learning_final.pdf", "textrows.tex", "recoveryrows.tex"):
        assert (tmp_path / name).stat().st_size > 0


def test_suite_and_recovery_dry_runs():
    v = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_vision_suite.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(v.stdout)["total_runs"] == 249

    t = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_text_suite.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(t.stdout)["total_runs"] == 114

    rv = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reconstruct_vision.py"), "--check-grid"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(rv.stdout)["paired_k"] == [32, 128, 512, 2048]

    rt = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reconstruct_text.py"), "--check-grid"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(rt.stdout)["paired_k"] == [32, 128, 512, 1024]
