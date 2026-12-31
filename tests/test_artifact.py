"""End-to-end artifact verification: archived CSVs, plots, and CLI dry-runs."""

from __future__ import annotations

import csv
import json
import math
import shutil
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
    assert "Validated 84 three-seed settings (252 paired runs)" in proc.stdout
    assert "82/84 beating all 3 baselines" in proc.stdout
    assert "34/36 vision, 48/48 text, 70/70 five strongest" in proc.stdout
    assert "54/54 ResNet-18 wins" in proc.stdout
    assert "246/252 per-seed wins" in proc.stdout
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
    for name in (
        "vision_final.pdf",
        "text_final.pdf",
        "learning_final.pdf",
        "recoveryrows.tex",
        "rep_comparison_rows.tex",
    ):
        assert (tmp_path / name).stat().st_size > 0


def test_suite_and_recovery_dry_runs():
    v = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_vision_suite.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(v.stdout)["total_runs"] == 465

    t = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_text_suite.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(t.stdout)["total_runs"] == 600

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
    rt_payload = json.loads(rt.stdout)
    assert rt_payload["direct_epsilons"] == [100, 500, 1000, 5000]
    assert rt_payload["paired_k"] == [32, 128, 512, 1024]


def test_classification_grid_matches_launchers():
    from dpmult.language.models import get_text_task
    from dpmult.vision.loop import PAPER_RADII

    with (ROOT / "results_paper/classification.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {(r["task"], int(r["epsilon"]), int(r["seed"])) for r in rows}
    assert len(expected) == 252
    for row in rows:
        if row["modality"] == "vision":
            radii = PAPER_RADII[row["task"]]
            assert math.isclose(float(row["radius"]), radii[int(row["seed"])], rel_tol=1e-12)
        else:
            assert math.isclose(float(row["radius"]), math.sqrt(float(row["p"])), rel_tol=1e-12)

    for method in ("DP-Mult", "Add-Gauss", "Laplace", "DL-LDP"):
        actual = []
        for kind in ("text", "vision"):
            cmd = [sys.executable, ROOT / f"scripts/run_{kind}_suite.py", "--dry-run"]
            for job in json.loads(subprocess.check_output(cmd))["jobs"]:
                if job["method"] != method or job.get("group") == "noaug":
                    continue
                task = (
                    get_text_task(job["task_name"]).archive_name
                    if kind == "text"
                    else f"{job['dataset']}_{job['model']}"
                )
                actual.append((task, job["epsilon"], job["seed"]))
        assert len(actual) == len(expected) and set(actual) == expected


def test_verifier_rejects_duplicate_seed_under_optimization(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(ROOT / "results_paper", archive)
    path = archive / "vision_recovery.csv"
    lines = path.read_text().splitlines()
    lines[2] = lines[1]
    path.write_text("\n".join(lines))
    cmd = [sys.executable, "-O", ROOT / "scripts/verify_results.py", "--data-dir", archive]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode != 0 and "vision recovery" in proc.stderr


def test_suite_completion_requires_recovery_inputs(tmp_path):
    from dpmult.utils import PAPER_PROTOCOL, is_complete

    job = dict(method="DP-Mult", seed=0, epsilon=1000, save_checkpoint=True)
    cfg = dict(job, epochs=6, protocol=PAPER_PROTOCOL, delta=1e-5)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "final_metrics.json").write_text('{"final_test_acc":0.65}')
    (tmp_path / "epoch_metrics.csv").write_text("epoch,val_acc\n6,0.65")
    assert not is_complete(tmp_path, job)
    (tmp_path / "checkpoint_final.pt").write_bytes(b"fixture")
    assert is_complete(tmp_path, job)
    assert not is_complete(tmp_path, dict(job, seed=1))
    cfg["protocol"] = "paper-v8"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert not is_complete(tmp_path, job)
