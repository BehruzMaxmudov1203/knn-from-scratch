"""End-to-end smoke tests of main.py on a small dataset."""

import json
import os
import subprocess
import sys
from pathlib import Path

import main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PLOTS = {"data_distribution.png", "scatter_2d.png", "elbow_method.png",
                  "confusion_matrix.png", "metrics_comparison.png"}


def test_main_writes_metrics_and_plots(tmp_path):
    report = main.main(["--dataset", "iris", "--output-dir", str(tmp_path)])

    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved == json.loads(json.dumps(report))
    assert EXPECTED_PLOTS <= {p.name for p in tmp_path.iterdir()}

    selection = saved["model_selection"]
    assert selection["n_candidates"] == len(selection["results"]) == 20 * 4 * 2
    assert selection["selected"] == saved["test"]["model"]
    assert 0.0 <= saved["test"]["accuracy"] <= 1.0
    assert saved["split"]["n_train"] + saved["split"]["n_test"] == 150
    cm = saved["test"]["confusion_matrix"]["rows_true_columns_predicted"]
    assert sum(map(sum, cm)) == saved["test"]["n_test"]
    assert saved["test"]["n_correct"] == sum(cm[i][i] for i in range(len(cm)))


def test_main_is_reproducible(tmp_path):
    a = main.main(["--dataset", "iris", "--output-dir", str(tmp_path / "a"), "--no-plots"])
    b = main.main(["--dataset", "iris", "--output-dir", str(tmp_path / "b"), "--no-plots"])
    assert a == b


def test_cli_entry_point(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), "--dataset", "wine",
         "--output-dir", str(tmp_path), "--no-plots"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert "Test accuracy" in proc.stdout
    assert (tmp_path / "metrics.json").exists()
