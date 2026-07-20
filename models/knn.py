import numpy as np


class KNN:
    def __init__(self, k=5, metric='euclidean', weights='uniform'):
        """
        K-Nearest Neighbors algoritmi

        Parameters:
        -----------
        k : int
            Qo'shnilar soni
        metric : str
            Masofa o'lchovi ('euclidean', 'manhattan', 'minkowski', 'cosine')
        weights : str
            Ovoz berish usuli ('uniform' yoki 'distance')
        """
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """Ma'lumotlarni saqlash"""
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self

    def _distance(self, x1, x2):
        """Masofani hisoblash"""
        if self.metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        elif self.metric == 'minkowski':
            p = 3
            return np.sum(np.abs(x1 - x2) ** p) ** (1 / p)
        elif self.metric == 'cosine':
            dot = np.dot(x1, x2)
            norm1 = np.linalg.norm(x1)
            norm2 = np.linalg.norm(x2)
            return 1 - dot / (norm1 * norm2 + 1e-10)
        else:
            raise ValueError(f"Metric '{self.metric}' topilmadi")

    def _predict_one(self, x):
        """Bitta nuqta uchun bashorat"""
        distances = np.array([self._distance(x, x_train) for x_train in self.X_train])
        k_indices = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_indices]
        k_distances = distances[k_indices]

        if self.weights == 'uniform':
            unique, counts = np.unique(k_labels, return_counts=True)
            return unique[np.argmax(counts)]
        elif self.weights == 'distance':
            weights = 1 / (k_distances + 1e-10)
            unique = np.unique(k_labels)
            class_weights = []
            for cls in unique:
                mask = (k_labels == cls)
                class_weights.append(np.sum(weights[mask]))
            return unique[np.argmax(class_weights)]

    def predict(self, X):
        """Ko'p nuqtalar uchun bashorat"""
        X = np.array(X)
        return np.array([self._predict_one(x) for x in X])

    def score(self, X, y):
        """Aniqlikni hisoblash"""
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

    def predict_proba(self, X):
        """Ehtimolliklarni hisoblash"""
        X = np.array(X)
        unique_classes = np.unique(self.y_train)
        probas = []
        for x in X:
            distances = np.array([self._distance(x, x_train) for x_train in self.X_train])
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]

            probs = []
            for cls in unique_classes:
                probs.append(np.mean(k_labels == cls))
            probas.append(probs)
        return np.array(probas)
