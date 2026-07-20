import numpy as np


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    """Train/test bo'lish (sklearn ishlatmaymiz)"""
    np.random.seed(random_state)
    n = len(X)
    indices = np.random.permutation(n)
    test_n = int(n * test_size)

    test_idx = indices[:test_n]
    train_idx = indices[test_n:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize_custom(X):
    """Normalizatsiya (StandardScaler)"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std == 0, 1, std)
    return (X - mean) / std


def minmax_scale_custom(X):
    """Min-Max skalalash"""
    min_val = np.min(X, axis=0)
    max_val = np.max(X, axis=0)
    return (X - min_val) / (max_val - min_val + 1e-10)


def confusion_matrix(y_true, y_pred):
    """Confusion matrix hisoblash"""
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(unique_classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for true, pred in zip(y_true, y_pred):
        cm[true][pred] += 1

    return cm, unique_classes


def accuracy_per_class(y_true, y_pred, class_names):
    """Har bir klass uchun aniqlik"""
    results = {}
    for i, name in enumerate(class_names):
        mask = (y_true == i)
        if np.sum(mask) > 0:
            acc = np.mean(y_pred[mask] == y_true[mask])
            results[name] = acc
    return results
