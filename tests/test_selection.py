"""Model selection uses training data only and is reproducible."""

import inspect

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as SkStandardScaler

import models.train as train_module
from models.train import (
    cross_validate_knn,
    k_curve,
    majority_class_baseline,
    metric_comparison,
    select_hyperparameters,
)
from utils.helpers import StandardScaler, train_test_split_custom


@pytest.fixture(scope="module")
def iris_split():
    data = load_iris()
    return train_test_split_custom(data.data, data.target, test_size=0.2, random_state=42)


def test_selection_function_takes_no_test_data():
    params = inspect.signature(select_hyperparameters).parameters
    assert not [name for name in params if "test" in name]


def test_cross_validation_matches_sklearn_pipeline():
    data = load_breast_cancer()
    X, y = data.data, data.target
    ours = cross_validate_knn(X, y, k=7, metric="euclidean", cv=5, random_state=0)
    ref = cross_val_score(
        make_pipeline(SkStandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
    )
    np.testing.assert_allclose(ours, ref)


def test_scaler_is_fitted_on_training_folds_only(iris_split, monkeypatch):
    X_train, _, y_train, _ = iris_split
    fitted_on = []
    original_fit = StandardScaler.fit

    def recording_fit(self, X):
        fitted_on.append(np.asarray(X).copy())
        return original_fit(self, X)

    monkeypatch.setattr(train_module.StandardScaler, "fit", recording_fit)
    splits = train_module.make_cv_splits(y_train, 5, 42)
    cross_validate_knn(X_train, y_train, k=3, cv=splits)

    assert len(fitted_on) == len(splits)
    for X_fit, (train_idx, _) in zip(fitted_on, splits, strict=True):
        np.testing.assert_array_equal(X_fit, X_train[train_idx])
        assert len(X_fit) == len(train_idx) < len(X_train)


def test_selection_is_reproducible(iris_split):
    X_train, _, y_train, _ = iris_split
    kwargs = dict(k_values=range(1, 8), metrics=("euclidean", "cosine"))
    a = select_hyperparameters(X_train, y_train, **kwargs)
    b = select_hyperparameters(X_train, y_train, **kwargs)
    assert a["best_params"] == b["best_params"]
    assert a["results"] == b["results"]


def test_selection_returns_the_best_cv_candidate(iris_split):
    X_train, _, y_train, _ = iris_split
    sel = select_hyperparameters(X_train, y_train, k_values=range(1, 10),
                                 metrics=("euclidean", "manhattan"))
    assert len(sel["results"]) == 9 * 2 * 2
    best_mean = max(r["cv_mean"] for r in sel["results"])
    assert sel["best_cv_mean"] == pytest.approx(best_mean)
    chosen = [r for r in sel["results"]
              if (r["k"], r["metric"], r["weights"]) == tuple(sel["best_params"].values())]
    assert chosen[0]["cv_mean"] == sel["best_cv_mean"]


def test_selection_ignores_the_test_set(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    before = select_hyperparameters(X_train, y_train, k_values=range(1, 6))
    X_test[:] = 0.0
    y_test[:] = 0
    after = select_hyperparameters(X_train, y_train, k_values=range(1, 6))
    assert before["results"] == after["results"]


def test_k_curve_and_metric_comparison_are_consistent(iris_split):
    X_train, _, y_train, _ = iris_split
    sel = select_hyperparameters(X_train, y_train, k_values=range(1, 6),
                                 metrics=("euclidean", "cosine"), weights_options=("uniform",))
    best = sel["best_params"]
    X_scaled = StandardScaler().fit_transform(X_train)
    curve = k_curve(sel, X_scaled, y_train, best["metric"], best["weights"])
    assert curve["k_values"] == [1, 2, 3, 4, 5]
    assert curve["best_k"] == best["k"]
    assert curve["train_accs"][0] == pytest.approx(1.0)
    comparison = metric_comparison(sel, best["k"], best["weights"])
    assert set(comparison) == {"euclidean", "cosine"}
    assert comparison[best["metric"]] == pytest.approx(sel["best_cv_mean"])


def test_majority_baseline():
    y_train = np.array([0] * 30 + [1] * 70)
    y_test = np.array([0] * 4 + [1] * 6)
    result = majority_class_baseline(y_train, y_test)
    assert result["majority_class"] == 1
    assert result["test_accuracy"] == pytest.approx(0.6)
    assert result["cv_mean"] == pytest.approx(0.7)


def test_deprecated_helpers_warn(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    with pytest.warns(DeprecationWarning):
        train_module.find_best_k(X_train, X_test, y_train, y_test, k_range=range(1, 3))
    with pytest.warns(DeprecationWarning):
        train_module.compare_metrics(X_train, X_test, y_train, y_test, metrics=["euclidean"])
