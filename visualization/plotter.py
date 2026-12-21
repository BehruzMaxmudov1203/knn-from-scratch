"""Plotting functions for the KNN experiment.

Every function builds and returns a :class:`matplotlib.figure.Figure`. A file
is written only when ``save_path`` is given, and the parent directory must
already exist; importing this module has no side effects. Showing and closing
figures is left to the caller (see ``main.py``).
"""

import logging

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

_BAR_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFE66D']


def _save(fig, save_path, dpi):
    if save_path:
        fig.savefig(save_path, dpi=dpi)
        logger.info("Saved %s", save_path)
    return fig


def plot_elbow_method(k_results, title='Accuracy vs k', save_path=None, dpi=300):
    """Training and cross-validation accuracy as a function of ``k``.

    ``k_results`` needs ``k_values``, ``train_accs``, ``best_k`` and either
    ``cv_means`` (optionally with ``cv_stds``) or, for results produced by the
    deprecated ``find_best_k``, ``test_accs``.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    k_values = k_results['k_values']
    ax.plot(k_values, k_results['train_accs'], 'bo-', label='Training (resubstitution)',
            linewidth=2, markersize=8)
    if 'cv_means' in k_results:
        means = np.asarray(k_results['cv_means'])
        ax.plot(k_values, means, 'ro-', label='Cross-validation (mean)',
                linewidth=2, markersize=8)
        if 'cv_stds' in k_results:
            stds = np.asarray(k_results['cv_stds'])
            ax.fill_between(k_values, means - stds, means + stds, color='red', alpha=0.12,
                            label='Cross-validation (+/- 1 std)')
    else:
        ax.plot(k_values, k_results['test_accs'], 'ro-', label='Test',
                linewidth=2, markersize=8)

    ax.axvline(x=k_results['best_k'], color='green', linestyle='--', alpha=0.7,
               label=f"Selected k={k_results['best_k']}")
    ax.set_xlabel('k (number of neighbours)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_path, dpi)


def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', save_path=None, dpi=300):
    """Confusion matrix heatmap (rows: true class, columns: predicted class)."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(title, fontsize=14)
    fig.tight_layout()
    return _save(fig, save_path, dpi)


def plot_metrics_comparison(results, title='Accuracy by distance metric', save_path=None,
                            dpi=300, ylabel='Accuracy'):
    """Bar chart of one score per distance metric."""
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = list(results.keys())
    scores = list(results.values())

    bars = ax.bar(metrics, scores, color=_BAR_COLORS[:len(metrics)])
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis='y', alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=11)

    fig.tight_layout()
    return _save(fig, save_path, dpi)


def plot_feature_importance(X, y, feature_names=None, title='Feature Importance',
                            save_path=None, dpi=300):
    """Absolute Pearson correlation between each feature and the label.

    This is a simple univariate screen, not a property of the KNN model.
    """
    X = np.asarray(X, dtype=float)
    correlations = [abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(X.shape[1])]

    indices = np.argsort(correlations)[::-1]
    sorted_corr = [correlations[i] for i in indices]
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(X.shape[1])]
    sorted_names = [feature_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(X.shape[1]), sorted_corr, color='steelblue')
    ax.set_xticks(range(X.shape[1]))
    ax.set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=9)
    ax.set_xlabel('Feature', fontsize=12)
    ax.set_ylabel('|Correlation with label|', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_path, dpi)


def plot_data_distribution(y, class_names, title='Class distribution', save_path=None, dpi=300):
    """Number of samples per class."""
    _, counts = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(class_names, counts, color=_BAR_COLORS[:len(class_names)])
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Number of samples', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom', fontsize=11)

    fig.tight_layout()
    return _save(fig, save_path, dpi)


def plot_scatter_2d(X, y, class_names, title='2D scatter plot', feature1=0, feature2=1,
                    feature_names=None, save_path=None, dpi=300):
    """Scatter plot of two original features, coloured by class."""
    X = np.asarray(X)
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    markers = ['o', 's', '^', 'D', 'v']

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(np.unique(y)):
        mask = y == cls
        ax.scatter(X[mask, feature1], X[mask, feature2],
                   c=colors[i % len(colors)],
                   label=class_names[i] if i < len(class_names) else f'Class {cls}',
                   alpha=0.7, s=50, marker=markers[i % len(markers)])

    if feature_names is not None:
        ax.set_xlabel(feature_names[feature1], fontsize=12)
        ax.set_ylabel(feature_names[feature2], fontsize=12)
    else:
        ax.set_xlabel(f'Feature {feature1 + 1}', fontsize=12)
        ax.set_ylabel(f'Feature {feature2 + 1}', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_path, dpi)
