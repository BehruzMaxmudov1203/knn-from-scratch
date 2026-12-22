"""Plotting functions return figures and only write files when asked to."""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from visualization import plotter

REPO_ROOT = Path(__file__).resolve().parents[1]

y = np.array([0, 0, 1, 1, 1])
X = np.array([[0.0, 1.0], [0.5, 1.5], [3.0, 0.0], [3.5, 0.2], [4.0, 0.1]])
names = ["a", "b"]
k_results = {"k_values": [1, 2, 3], "train_accs": [1.0, 0.9, 0.9],
             "cv_means": [0.8, 0.85, 0.83], "cv_stds": [0.05, 0.04, 0.05], "best_k": 2}

CASES = {
    "plot_elbow_method": lambda **kw: plotter.plot_elbow_method(k_results, **kw),
    "plot_confusion_matrix": lambda **kw: plotter.plot_confusion_matrix(
        np.array([[2, 0], [1, 2]]), names, **kw),
    "plot_metrics_comparison": lambda **kw: plotter.plot_metrics_comparison(
        {"euclidean": 0.9, "cosine": 0.8}, **kw),
    "plot_feature_importance": lambda **kw: plotter.plot_feature_importance(X, y, **kw),
    "plot_data_distribution": lambda **kw: plotter.plot_data_distribution(y, names, **kw),
    "plot_scatter_2d": lambda **kw: plotter.plot_scatter_2d(X, y, names, **kw),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_plot_returns_figure_and_writes_nothing_by_default(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fig = CASES[name]()
    assert isinstance(fig, Figure)
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


@pytest.mark.parametrize("name", sorted(CASES))
def test_plot_saves_when_path_given(name, tmp_path):
    target = tmp_path / f"{name}.png"
    fig = CASES[name](save_path=str(target), dpi=50)
    assert target.stat().st_size > 0
    plt.close(fig)


def test_elbow_plot_accepts_legacy_test_accuracy_results():
    legacy = {"k_values": [1, 2], "train_accs": [1.0, 0.9], "test_accs": [0.8, 0.9], "best_k": 2}
    plt.close(plotter.plot_elbow_method(legacy))


def test_importing_packages_creates_no_files(tmp_path):
    code = "import visualization, models, utils, config"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
    assert list(tmp_path.iterdir()) == []
