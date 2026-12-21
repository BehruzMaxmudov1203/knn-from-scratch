"""K-Nearest Neighbors classifier implemented with NumPy.

Distances between all query points and all training points are computed
with vectorised NumPy operations (matrix products and broadcasting), processed
in memory-bounded chunks of query rows. The ``k`` nearest neighbours of every
query are selected with :func:`numpy.argpartition`.
"""

import numpy as np

SUPPORTED_METRICS = ("euclidean", "manhattan", "minkowski", "cosine")
SUPPORTED_WEIGHTS = ("uniform", "distance")

# Small constant that keeps divisions finite (zero distances, zero vectors).
_EPS = 1e-10
# Upper bound on the size of temporary arrays created per chunk (bytes).
_CHUNK_BYTES = 64 * 1024 * 1024


class KNN:
    """K-Nearest Neighbors classifier.

    Parameters
    ----------
    k : int, default=5
        Number of neighbours used for voting.
    metric : {'euclidean', 'manhattan', 'minkowski', 'cosine'}, default='euclidean'
        Distance function. ``'cosine'`` uses ``1 - cos(x, y)``.
    weights : {'uniform', 'distance'}, default='uniform'
        ``'uniform'``: every neighbour has one vote.
        ``'distance'``: a neighbour's vote is weighted by ``1 / distance``.
    p : float, default=3
        Power of the Minkowski distance (only used when ``metric='minkowski'``).
        The default of 3 matches the behaviour of earlier versions of this class.

    Attributes
    ----------
    X_train : ndarray of shape (n_samples, n_features)
        Training samples stored by :meth:`fit`.
    y_train : ndarray of shape (n_samples,)
        Training labels stored by :meth:`fit`.
    classes_ : ndarray of shape (n_classes,)
        Sorted unique class labels seen during :meth:`fit`.
    n_features_in_ : int
        Number of features seen during :meth:`fit`.

    Notes
    -----
    Ties in the vote are resolved in favour of the smallest class label, which
    is the same rule scikit-learn's ``KNeighborsClassifier`` uses.
    """

    def __init__(self, k=5, metric="euclidean", weights="uniform", p=3):
        self.k = k
        self.metric = metric
        self.weights = weights
        self.p = p
        self.X_train = None
        self.y_train = None

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        """Store the training data (KNN is a lazy learner).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : KNN
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        # Training labels encoded as indices into ``classes_``.
        self._y_encoded = np.searchsorted(self.classes_, y)
        return self

    # ------------------------------------------------------------------ #
    # Distances and neighbours
    # ------------------------------------------------------------------ #
    def _validate_query(self, X):
        return np.asarray(X, dtype=float)

    def _pairwise_distances(self, X):
        """Distances between every row of ``X`` and every training sample.

        Returns an array of shape (n_queries, n_train).
        """
        T = self.X_train
        if self.metric == "euclidean":
            # ||x - t||^2 = ||x||^2 + ||t||^2 - 2 x.t ; clip tiny negatives
            # caused by floating-point cancellation.
            sq = (
                np.einsum("ij,ij->i", X, X)[:, None]
                + np.einsum("ij,ij->i", T, T)[None, :]
                - 2.0 * (X @ T.T)
            )
            return np.sqrt(np.maximum(sq, 0.0))
        if self.metric == "cosine":
            x_norm = np.linalg.norm(X, axis=1)
            t_norm = np.linalg.norm(T, axis=1)
            return 1.0 - (X @ T.T) / (np.outer(x_norm, t_norm) + _EPS)
        if self.metric == "manhattan":
            return np.abs(X[:, None, :] - T[None, :, :]).sum(axis=2)
        if self.metric == "minkowski":
            diff = np.abs(X[:, None, :] - T[None, :, :])
            return (diff**self.p).sum(axis=2) ** (1.0 / self.p)
        raise ValueError(f"Unknown metric {self.metric!r}")

    def _chunk_size(self):
        """Number of query rows processed at once, bounded by ``_CHUNK_BYTES``."""
        n_train, n_features = self.X_train.shape
        if self.metric in ("manhattan", "minkowski"):
            per_row = n_train * n_features * 8  # broadcast difference tensor
        else:
            per_row = n_train * 8 * 4  # a few (n_queries, n_train) temporaries
        return max(1, _CHUNK_BYTES // max(per_row, 1))

    def kneighbors(self, X):
        """Find the ``k`` nearest training samples of each query point.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        distances : ndarray of shape (n_queries, k)
            Distances to the neighbours, sorted in ascending order.
        indices : ndarray of shape (n_queries, k)
            Indices of the neighbours in the training set.
        """
        X = self._validate_query(X)
        n_queries = X.shape[0]
        k = self.k
        all_dist = np.empty((n_queries, k))
        all_idx = np.empty((n_queries, k), dtype=np.intp)
        step = self._chunk_size()
        for start in range(0, n_queries, step):
            stop = min(start + step, n_queries)
            d = self._pairwise_distances(X[start:stop])
            if k < d.shape[1]:
                idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            else:
                idx = np.broadcast_to(np.arange(d.shape[1]), d.shape).copy()
            dist = np.take_along_axis(d, idx, axis=1)
            # Order the k neighbours by distance, then by training index.
            order = np.lexsort((idx, dist), axis=1)
            all_idx[start:stop] = np.take_along_axis(idx, order, axis=1)
            all_dist[start:stop] = np.take_along_axis(dist, order, axis=1)
        return all_dist, all_idx

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _class_votes(self, X):
        """Per-class vote totals, shape (n_queries, n_classes)."""
        distances, indices = self.kneighbors(X)
        labels = self._y_encoded[indices]
        if self.weights == "uniform":
            vote_weights = np.ones_like(distances)
        else:
            vote_weights = 1.0 / (distances + _EPS)
        votes = np.zeros((labels.shape[0], len(self.classes_)))
        rows = np.repeat(np.arange(labels.shape[0]), labels.shape[1])
        np.add.at(votes, (rows, labels.ravel()), vote_weights.ravel())
        return votes

    def predict(self, X):
        """Predict class labels for the rows of ``X``.

        Returns
        -------
        y_pred : ndarray of shape (n_queries,)
        """
        votes = self._class_votes(X)
        # argmax returns the first maximum, i.e. the smallest class label.
        return self.classes_[np.argmax(votes, axis=1)]

    def predict_proba(self, X):
        """Class probabilities: normalised (weighted) neighbour votes.

        Columns follow the order of ``classes_``. With ``weights='uniform'``
        this is the fraction of the ``k`` neighbours in each class.
        """
        votes = self._class_votes(X)
        return votes / votes.sum(axis=1, keepdims=True)

    def score(self, X, y):
        """Mean accuracy of :meth:`predict` on ``(X, y)``."""
        y = np.asarray(y)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))

    def __repr__(self):
        return (
            f"KNN(k={self.k}, metric={self.metric!r}, "
            f"weights={self.weights!r}, p={self.p})"
        )

