"""Model selection and evaluation for the KNN classifier.

Protocol
--------
* Hyperparameters are chosen with stratified k-fold cross-validation on the
  training set only (:func:`select_hyperparameters`). Inside every fold the
  scaler is fitted on the training part of the fold.
* The test set is used once, by :func:`train_and_evaluate`, to report the
  final accuracy of the selected configuration.
"""

import time
import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold

from models.knn import KNN
from utils.helpers import StandardScaler, accuracy_per_class, confusion_matrix


def train_and_evaluate(X_train, X_test, y_train, y_test, class_names, k=5,
                       metric='euclidean', weights='uniform'):
    """Fit a KNN on the training set and evaluate it once on the test set.

    The inputs are expected to be preprocessed already (for example scaled with
    a :class:`~utils.helpers.StandardScaler` fitted on ``X_train``).
    """
    knn = KNN(k=k, metric=metric, weights=weights)

    start_time = time.perf_counter()
    knn.fit(X_train, y_train)
    fit_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    y_pred = knn.predict(X_test)
    predict_time = time.perf_counter() - start_time

    accuracy = float(np.mean(y_pred == np.asarray(y_test)))
    cm, classes = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    per_class_acc = accuracy_per_class(y_test, y_pred, class_names)

    return {
        'model': knn,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'fit_time': fit_time,
        'predict_time': predict_time,
        'classes': classes,
    }


def make_cv_splits(y, n_splits=5, random_state=42):
    """Stratified, shuffled k-fold splits as a list of ``(train_idx, val_idx)``."""
    y = np.asarray(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(np.zeros((len(y), 1)), y))


def cross_validate_knn(X, y, k=5, metric='euclidean', weights='uniform', cv=5,
                       random_state=42, scale=True):
    """Cross-validated accuracy of one KNN configuration.

    Pass training data only. When ``scale`` is true a
    :class:`~utils.helpers.StandardScaler` is fitted on the training part of
    each fold and applied to its validation part.

    Parameters
    ----------
    cv : int or list of (train_idx, val_idx)
        Number of stratified folds, or precomputed splits (use the same splits
        for every candidate so that their scores are comparable).

    Returns
    -------
    scores : ndarray of shape (n_splits,)
        Validation accuracy of each fold.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    splits = make_cv_splits(y, cv, random_state) if isinstance(cv, int) else cv
    scores = []
    for train_idx, val_idx in splits:
        X_tr, X_val = X[train_idx], X[val_idx]
        if scale:
            scaler = StandardScaler().fit(X_tr)
            X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)
        model = KNN(k=k, metric=metric, weights=weights).fit(X_tr, y[train_idx])
        scores.append(model.score(X_val, y[val_idx]))
    return np.array(scores)


def select_hyperparameters(X_train, y_train, k_values=range(1, 21),
                           metrics=('euclidean', 'manhattan', 'minkowski', 'cosine'),
                           weights_options=('uniform', 'distance'), n_splits=5,
                           random_state=42, scale=True):
    """Grid search over ``k``, metric and weighting with stratified k-fold CV.

    Only ``X_train`` / ``y_train`` are used. Every candidate is evaluated on the
    same folds. The candidate with the highest mean CV accuracy is selected;
    ties are broken by grid order (metric, then weighting, then smaller ``k``).

    Returns
    -------
    dict with keys ``best_params``, ``best_cv_mean``, ``best_cv_std``,
    ``results`` (one entry per candidate) and ``cv`` (description of the folds).
    """
    splits = make_cv_splits(y_train, n_splits, random_state)
    results = []
    for metric in metrics:
        for weights in weights_options:
            for k in k_values:
                scores = cross_validate_knn(X_train, y_train, k=k, metric=metric,
                                            weights=weights, cv=splits, scale=scale)
                results.append({
                    'k': int(k),
                    'metric': metric,
                    'weights': weights,
                    'cv_scores': [float(s) for s in scores],
                    'cv_mean': float(scores.mean()),
                    'cv_std': float(scores.std()),
                })

    # Round before comparing so that equal fold scores summed in a different
    # order cannot win by floating-point noise; max() keeps the first maximum.
    best = max(results, key=lambda r: round(r['cv_mean'], 12))
    return {
        'best_params': {'k': best['k'], 'metric': best['metric'], 'weights': best['weights']},
        'best_cv_mean': best['cv_mean'],
        'best_cv_std': best['cv_std'],
        'results': results,
        'cv': {
            'method': 'StratifiedKFold',
            'n_splits': n_splits,
            'shuffle': True,
            'random_state': random_state,
            'scaler_fitted_on': 'training part of each fold' if scale else 'not scaled',
        },
    }


def k_curve(selection, X_train_scaled, y_train, metric, weights):
    """Accuracy as a function of ``k`` for one metric and weighting.

    Cross-validation means and standard deviations are taken from the
    ``selection`` result; training-set (resubstitution) accuracy is computed on
    the scaled training data. No test data is involved.
    """
    rows = [r for r in selection['results']
            if r['metric'] == metric and r['weights'] == weights]
    rows.sort(key=lambda r: r['k'])
    k_values = [r['k'] for r in rows]
    train_accs = [
        KNN(k=k, metric=metric, weights=weights).fit(X_train_scaled, y_train)
        .score(X_train_scaled, y_train)
        for k in k_values
    ]
    best = max(rows, key=lambda r: round(r['cv_mean'], 12))
    return {
        'k_values': k_values,
        'train_accs': train_accs,
        'cv_means': [r['cv_mean'] for r in rows],
        'cv_stds': [r['cv_std'] for r in rows],
        'best_k': best['k'],
        'best_cv_mean': best['cv_mean'],
    }


def metric_comparison(selection, k, weights):
    """Mean CV accuracy of every metric at a fixed ``k`` and weighting."""
    return {
        r['metric']: r['cv_mean']
        for r in selection['results']
        if r['k'] == k and r['weights'] == weights
    }


def majority_class_baseline(y_train, y_test=None, n_splits=5, random_state=42):
    """Accuracy of always predicting the most frequent training class."""
    y_train = np.asarray(y_train)
    scores = []
    for train_idx, val_idx in make_cv_splits(y_train, n_splits, random_state):
        values, counts = np.unique(y_train[train_idx], return_counts=True)
        scores.append(float(np.mean(y_train[val_idx] == values[np.argmax(counts)])))
    values, counts = np.unique(y_train, return_counts=True)
    majority = values[np.argmax(counts)]
    result = {
        'majority_class': majority.item() if hasattr(majority, 'item') else majority,
        'cv_mean': float(np.mean(scores)),
        'cv_std': float(np.std(scores)),
    }
    if y_test is not None:
        result['test_accuracy'] = float(np.mean(np.asarray(y_test) == majority))
    return result


# ---------------------------------------------------------------------- #
# Deprecated helpers (kept for backward compatibility)
# ---------------------------------------------------------------------- #
def compare_metrics(X_train, X_test, y_train, y_test,
                    metrics=('euclidean', 'manhattan', 'minkowski', 'cosine')):
    """Deprecated: accuracy of each metric (k=5) on a held-out set.

    Choosing a metric with this function tunes it on the evaluation set, which
    makes the reported accuracy optimistic. Use :func:`select_hyperparameters`.
    """
    warnings.warn(
        "compare_metrics() selects the metric on the evaluation set; "
        "use select_hyperparameters() on the training set instead.",
        DeprecationWarning, stacklevel=2,
    )
    results = {}
    for metric in metrics:
        knn = KNN(k=5, metric=metric).fit(X_train, y_train)
        results[metric] = knn.score(X_test, y_test)
    best_metric = max(results, key=results.get)
    return results, best_metric


def find_best_k(X_train, X_test, y_train, y_test, k_range=range(1, 21)):
    """Deprecated: picks ``k`` by accuracy on a held-out set.

    Use :func:`select_hyperparameters` and :func:`k_curve` instead.
    """
    warnings.warn(
        "find_best_k() selects k on the evaluation set; "
        "use select_hyperparameters() on the training set instead.",
        DeprecationWarning, stacklevel=2,
    )
    train_accs, test_accs = [], []
    for k in k_range:
        knn = KNN(k=k, metric='euclidean').fit(X_train, y_train)
        train_accs.append(knn.score(X_train, y_train))
        test_accs.append(knn.score(X_test, y_test))
    return {
        'k_values': list(k_range),
        'train_accs': train_accs,
        'test_accs': test_accs,
        'best_k': list(k_range)[int(np.argmax(test_accs))],
        'best_acc': max(test_accs),
    }
