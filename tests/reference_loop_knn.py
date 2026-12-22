"""Reference copy of the original (loop-based) KNN implementation.

This is the implementation that ``models/knn.py`` contained before it was
vectorised (only the comments were translated). It is kept for the test suite
so that the vectorised version can be checked against it prediction by
prediction. It is not used by the application.
"""

import numpy as np


class LoopKNN:
    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self

    def _distance(self, x1, x2):
        if self.metric == "euclidean":
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))
        elif self.metric == "minkowski":
            p = 3
            return np.sum(np.abs(x1 - x2) ** p) ** (1 / p)
        elif self.metric == "cosine":
            dot = np.dot(x1, x2)
            norm1 = np.linalg.norm(x1)
            norm2 = np.linalg.norm(x2)
            return 1 - dot / (norm1 * norm2 + 1e-10)
        else:
            raise ValueError(f"Metric '{self.metric}' not found")

    def _predict_one(self, x):
        distances = np.array([self._distance(x, x_train) for x_train in self.X_train])
        k_indices = np.argsort(distances)[: self.k]
        k_labels = self.y_train[k_indices]
        k_distances = distances[k_indices]

        if self.weights == "uniform":
            unique, counts = np.unique(k_labels, return_counts=True)
            return unique[np.argmax(counts)]
        elif self.weights == "distance":
            weights = 1 / (k_distances + 1e-10)
            unique = np.unique(k_labels)
            class_weights = []
            for cls in unique:
                mask = k_labels == cls
                class_weights.append(np.sum(weights[mask]))
            return unique[np.argmax(class_weights)]

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_one(x) for x in X])
