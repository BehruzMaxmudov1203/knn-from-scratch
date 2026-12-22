"""The vectorised KNN must reproduce scikit-learn and the original loop version."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier

from models.knn import KNN
from tests.reference_loop_knn import LoopKNN
from utils.helpers import StandardScaler, train_test_split_custom

METRICS = ["euclidean", "manhattan", "minkowski", "cosine"]
WEIGHTS = ["uniform", "distance"]


def _sklearn_knn(k, metric, weights):
    if metric == "minkowski":
        return KNeighborsClassifier(n_neighbors=k, weights=weights, metric="minkowski", p=3)
    return KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)


@pytest.fixture(scope="module", params=["breast_cancer", "iris", "wine"])
def scaled_split(request):
    data = getattr(datasets, f"load_{request.param}")()
    X_train, X_test, y_train, y_test = train_test_split_custom(
        data.data, data.target, test_size=0.2, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("k", [1, 5, 8, 15])
def test_predictions_match_sklearn(scaled_split, k, metric, weights):
    X_train, X_test, y_train, _ = scaled_split
    ours = KNN(k=k, metric=metric, weights=weights).fit(X_train, y_train).predict(X_test)
    ref = _sklearn_knn(k, metric, weights).fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(ours, ref)


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("metric", METRICS)
def test_probabilities_match_sklearn(scaled_split, metric, weights):
    X_train, X_test, y_train, _ = scaled_split
    ours = KNN(k=7, metric=metric, weights=weights).fit(X_train, y_train)
    ref = _sklearn_knn(7, metric, weights).fit(X_train, y_train)
    np.testing.assert_allclose(ours.predict_proba(X_test), ref.predict_proba(X_test), atol=1e-6)


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("metric", METRICS)
def test_predictions_match_original_loop_implementation(scaled_split, metric, weights):
    X_train, X_test, y_train, _ = scaled_split
    ours = KNN(k=5, metric=metric, weights=weights).fit(X_train, y_train).predict(X_test)
    old = LoopKNN(k=5, metric=metric, weights=weights).fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(ours, old)


@pytest.mark.parametrize("metric", METRICS)
def test_neighbour_distances_match_sklearn(scaled_split, metric):
    X_train, X_test, y_train, _ = scaled_split
    ours = KNN(k=6, metric=metric).fit(X_train, y_train)
    ref = _sklearn_knn(6, metric, "uniform").fit(X_train, y_train)
    d_ours, _ = ours.kneighbors(X_test)
    d_ref, _ = ref.kneighbors(X_test)
    np.testing.assert_allclose(d_ours, d_ref, atol=1e-7)


def test_chunked_computation_gives_same_result(monkeypatch):
    import models.knn as knn_module

    rng = np.random.default_rng(3)
    X_train, y_train = rng.normal(size=(120, 6)), rng.integers(0, 3, 120)
    X_test = rng.normal(size=(50, 6))
    full = KNN(k=4, metric="manhattan").fit(X_train, y_train).predict(X_test)
    # Force tiny chunks so that the query loop runs many times.
    monkeypatch.setattr(knn_module, "_CHUNK_BYTES", 1)
    chunked = KNN(k=4, metric="manhattan").fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(full, chunked)


def test_string_labels_are_supported():
    X = np.array([[0.0], [0.1], [1.0], [1.1]])
    y = np.array(["no", "no", "yes", "yes"])
    model = KNN(k=1).fit(X, y)
    np.testing.assert_array_equal(model.predict([[0.05], [1.05]]), ["no", "yes"])
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


def test_k_equal_to_n_train_uses_all_points():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 1])
    assert KNN(k=3).fit(X, y).predict([[0.0]])[0] == 1
