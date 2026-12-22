"""Contract tests: invalid parameters and inputs raise clear errors."""

import numpy as np
import pytest

from models.knn import KNN

X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
y = np.array([0, 0, 1, 1])


@pytest.mark.parametrize("k", [0, -1, 2.5, "3", None, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        KNN(k=k)


@pytest.mark.parametrize("metric", ["bogus", "Euclidean", "", None])
def test_unknown_metric_is_rejected(metric):
    with pytest.raises(ValueError, match="Unknown metric"):
        KNN(metric=metric)


@pytest.mark.parametrize("weights", ["bogus", "Uniform", None])
def test_unknown_weights_are_rejected(weights):
    # The original implementation silently returned [None, None, ...] here.
    with pytest.raises(ValueError, match="Unknown weights"):
        KNN(weights=weights)


@pytest.mark.parametrize("p", [0, 0.5, -2, "3"])
def test_invalid_minkowski_power_is_rejected(p):
    with pytest.raises(ValueError, match="p must be"):
        KNN(metric="minkowski", p=p)


def test_parameters_changed_after_construction_are_checked_in_fit():
    model = KNN()
    model.weights = "bogus"
    with pytest.raises(ValueError, match="Unknown weights"):
        model.fit(X, y)


@pytest.mark.parametrize("method", ["predict", "predict_proba", "kneighbors"])
def test_predict_before_fit_raises(method):
    with pytest.raises(RuntimeError, match="not fitted"):
        getattr(KNN(), method)(X)


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        KNN().score(X, y)


def test_feature_count_mismatch_raises():
    model = KNN(k=1).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.ones((2, 3)))


def test_k_larger_than_training_set_raises():
    with pytest.raises(ValueError, match="larger than the number of training samples"):
        KNN(k=5).fit(X, y)


def test_inconsistent_lengths_raise():
    with pytest.raises(ValueError, match="inconsistent lengths"):
        KNN(k=1).fit(X, y[:3])


@pytest.mark.parametrize("bad_X", [np.ones(4), np.ones((2, 2, 2)), np.empty((0, 2))])
def test_bad_shapes_raise(bad_X):
    with pytest.raises(ValueError):
        KNN(k=1).fit(bad_X, np.zeros(len(bad_X)))


def test_non_finite_values_raise():
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        KNN(k=1).fit(bad, y)
    model = KNN(k=1).fit(X, y)
    with pytest.raises(ValueError, match="NaN or infinite"):
        model.predict(bad)


def test_two_dimensional_y_is_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        KNN(k=1).fit(X, y.reshape(-1, 1))


def test_score_rejects_mismatched_y():
    model = KNN(k=1).fit(X, y)
    with pytest.raises(ValueError):
        model.score(X, y[:2])


def test_numpy_integer_k_is_accepted():
    model = KNN(k=np.int64(3)).fit(X, y)
    assert model.predict(X).shape == (4,)
