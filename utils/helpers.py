"""Data-splitting, scaling and evaluation helpers implemented with NumPy."""

import numpy as np


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    """Shuffle the rows and split them into training and test sets.

    The split is a simple random (non-stratified) permutation. A local
    ``numpy.random.RandomState`` is used, so the global NumPy random state is
    not modified; for a given ``random_state`` the split is identical to the
    one produced by earlier versions (``np.random.seed`` + ``permutation``).

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError(f"X and y have inconsistent lengths: {len(X)} != {len(y)}")
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be in (0, 1), got {test_size!r}")

    n = len(X)
    indices = np.random.RandomState(random_state).permutation(n)
    test_n = int(n * test_size)

    test_idx = indices[:test_n]
    train_idx = indices[test_n:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Z-score scaler whose statistics come from the data passed to ``fit``.

    Fit it on the training set only and use :meth:`transform` for every other
    set (validation folds, test set, new data), so that no information from
    those sets leaks into the preprocessing.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
    scale_ : ndarray of shape (n_features,)
        Population standard deviation of each feature; zeros are replaced by 1
        so that constant features are left unscaled.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def _check_is_fitted(self):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler is not fitted yet; call fit(X) first.")

    def transform(self, X):
        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"X must have shape (n_samples, {self.mean_.shape[0]}), got {X.shape}"
            )
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        self._check_is_fitted()
        return np.asarray(X, dtype=float) * self.scale_ + self.mean_


def standardize_custom(X):
    """Standardise ``X`` with its own mean and standard deviation.

    Kept for backward compatibility. Do not use it on a test set: that scales
    the test set with its own statistics. Use :class:`StandardScaler` fitted on
    the training data instead.
    """
    return StandardScaler().fit_transform(X)


def minmax_scale_custom(X):
    """Scale every feature of ``X`` to the [0, 1] range using ``X``'s own min/max.

    Like :func:`standardize_custom`, this uses the statistics of the array it
    is given, so it must not be applied separately to a test set.
    """
    X = np.asarray(X, dtype=float)
    min_val = np.min(X, axis=0)
    max_val = np.max(X, axis=0)
    return (X - min_val) / (max_val - min_val + 1e-10)


def confusion_matrix(y_true, y_pred, labels=None):
    """Confusion matrix with true labels in rows and predicted labels in columns.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
    labels : array-like, optional
        Label order for rows and columns. Defaults to the sorted union of the
        labels present in ``y_true`` and ``y_pred``.

    Returns
    -------
    cm : ndarray of shape (n_labels, n_labels)
    labels : ndarray of shape (n_labels,)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {label: i for i, label in enumerate(labels.tolist())}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for true, pred in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        cm[index[true], index[pred]] += 1
    return cm, labels


def accuracy_per_class(y_true, y_pred, class_names):
    """Per-class accuracy (recall): share of each class's samples predicted correctly.

    Assumes the labels are the integers ``0 .. len(class_names) - 1``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    results = {}
    for i, name in enumerate(class_names):
        mask = y_true == i
        if np.sum(mask) > 0:
            results[str(name)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return results
