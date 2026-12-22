import numpy as np
import pytest

from utils.helpers import StandardScaler, standardize_custom, train_test_split_custom


@pytest.fixture
def split():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=3.0, size=(200, 4))
    y = rng.integers(0, 2, size=200)
    return train_test_split_custom(X, y, test_size=0.25, random_state=1)


def test_transform_uses_training_statistics_only(split):
    X_train, X_test, _, _ = split
    scaler = StandardScaler().fit(X_train)
    expected = (X_test - X_train.mean(axis=0)) / X_train.std(axis=0)
    np.testing.assert_allclose(scaler.transform(X_test), expected)
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))


def test_changing_test_rows_does_not_change_fitted_statistics(split):
    X_train, X_test, _, _ = split
    a = StandardScaler().fit(X_train)
    X_test *= 1000.0
    b = StandardScaler().fit(X_train)
    np.testing.assert_array_equal(a.mean_, b.mean_)
    np.testing.assert_array_equal(a.scale_, b.scale_)


def test_constant_feature_is_not_divided_by_zero():
    X = np.array([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]])
    Z = StandardScaler().fit_transform(X)
    assert np.all(np.isfinite(Z))
    np.testing.assert_allclose(Z[:, 0], 0.0)


def test_inverse_transform_round_trip(split):
    X_train, _, _, _ = split
    scaler = StandardScaler().fit(X_train)
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(X_train)), X_train)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        StandardScaler().transform(np.ones((2, 2)))


def test_transform_rejects_wrong_feature_count(split):
    X_train, _, _, _ = split
    scaler = StandardScaler().fit(X_train)
    with pytest.raises(ValueError):
        scaler.transform(np.ones((3, X_train.shape[1] + 1)))


def test_standardize_custom_is_backward_compatible():
    X = np.arange(12, dtype=float).reshape(4, 3)
    np.testing.assert_allclose(standardize_custom(X), (X - X.mean(0)) / X.std(0))


def test_split_matches_legacy_global_seed_behaviour():
    X = np.arange(50).reshape(25, 2)
    y = np.arange(25)
    np.random.seed(42)
    legacy = np.random.permutation(25)
    _, X_test, _, y_test = train_test_split_custom(X, y, test_size=0.2, random_state=42)
    np.testing.assert_array_equal(y_test, legacy[:5])


def test_split_does_not_touch_global_random_state():
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    train_test_split_custom(np.ones((10, 2)), np.arange(10), random_state=7)
    assert np.random.random() == expected
